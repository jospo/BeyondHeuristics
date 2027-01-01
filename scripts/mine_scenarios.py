"""Run the scenario programs of a prompt list on ground truth or tracker output.

Example:
    python scripts/mine_scenarios.py --method model --checkpoint checkpoints/ours_seed2333.pt \
        --tracks data/tracks/le3de2e/val --sensor-root data/argoverse2/sensor --output outputs/ours
"""

import argparse
import contextlib
import io
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from beyond_heuristics.inference import PredicateScores, score_log
from beyond_heuristics.labels import label_parameters
from beyond_heuristics.labels.generate import label_log
from beyond_heuristics.labels.parameters import PARAMETERS_FILE
from beyond_heuristics.mining import (
    Detector, EventDetector, ProgramResult, RefAVDetector, RefAVExtentDetector, configure_refav,
    events_from_scores, mining_parameters, run_program,
)  # fmt: skip
from beyond_heuristics.model import load_checkpoint
from beyond_heuristics.parallel import run_parallel
from beyond_heuristics.scene import load_scene

BENCHMARK = Path(__file__).parents[1] / "benchmark"
METHODS = ("refav", "teacher", "model", "model-replace", "model-union")


@dataclass(frozen=True)
class Job:
    """One log with its prompts, handled by one worker process."""

    log_id: str
    prompts: list[str]
    options: argparse.Namespace


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--tracks", type=Path, required=True, help="<log>/sm_annotations.feather")
    parser.add_argument("--sensor-root", type=Path, required=True, help="Argoverse 2 sensor data")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="for the model methods")
    parser.add_argument("--pairs", type=Path, default=BENCHMARK / "log_prompt_pairs_val.json")
    parser.add_argument("--programs", type=Path, default=BENCHMARK / "programs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    if options.method.startswith("model") and options.checkpoint is None:
        parser.error(f"--method {options.method} needs --checkpoint")
    return options


def main() -> None:
    options = parse_arguments()
    pairs = json.loads(options.pairs.read_text())
    check_inputs(pairs, options)
    options.output.mkdir(parents=True, exist_ok=True)
    if options.method.startswith("model"):
        save_scores(list(pairs), options)
    delete_results(options.output)
    (options.output / PARAMETERS_FILE).write_text(json.dumps(run_parameters(options), indent=2))
    jobs = [(Job(log_id, prompts, options),) for log_id, prompts in pairs.items()]
    results = sum(run_parallel(run_log, jobs, options.workers, "Programs"), [])
    failed = [asdict(result) for result in results if result.error]
    (options.output / "failed_programs.json").write_text(json.dumps(failed, indent=2))
    print(f"{len(results)} programs, {len(failed)} failed and were saved as empty results")
    for result in failed:
        print(f"  {result['log_id'][:8]}  {result['description']}: {result['error']}")


def delete_results(output: Path) -> None:
    """Remove the results of an earlier run, so that a folder never mixes two runs."""
    shutil.rmtree(output / "results", ignore_errors=True)
    for name in ("failed_programs.json", "metrics.json"):
        (output / name).unlink(missing_ok=True)


def run_parameters(options: argparse.Namespace) -> dict:
    """Everything that decides the results, saved next to them."""
    run = {
        "method": options.method,
        "tracks": str(options.tracks),
        "programs": str(options.programs),
    }
    if options.method == "refav":
        return run
    if options.method == "teacher":
        return run | {"predicates": mining_parameters(label_parameters())}
    checkpoint = load_checkpoint(options.checkpoint)
    run["checkpoint"] = {"file": str(options.checkpoint), "fingerprint": checkpoint.fingerprint}
    return run | {
        "predicates": mining_parameters(checkpoint.label_parameters, checkpoint.thresholds)
    }


def check_inputs(pairs: dict[str, list[str]], options: argparse.Namespace) -> None:
    """Stop before the long run if a track file or a program is missing."""
    files = [options.tracks / log_id / "sm_annotations.feather" for log_id in pairs]
    prompts = {prompt for prompts in pairs.values() for prompt in prompts}
    files += [options.programs / f"{prompt}.txt" for prompt in sorted(prompts)]
    missing = [str(file) for file in files if not file.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} input files are missing, the first is {missing[0]}"
        )


def scores_path(log_id: str, options: argparse.Namespace) -> Path:
    return options.output / "scores" / f"{log_id}.npz"


def save_scores(log_ids: list[str], options: argparse.Namespace) -> None:
    """Run the model on every log whose scores are not saved yet."""
    checkpoint = load_checkpoint(options.checkpoint)
    (options.output / "scores").mkdir(parents=True, exist_ok=True)
    for log_id in tqdm(log_ids, desc="Model"):
        path = scores_path(log_id, options)
        if not path.exists():
            scene = load_scene(options.tracks, options.sensor_root / options.split, log_id)
            scores = score_log(checkpoint, scene, options.device, num_workers=options.workers)
            scores.save(path)


def run_log(job: Job) -> list[ProgramResult]:
    options = job.options
    torch.set_num_threads(1)
    configure_refav(options.sensor_root)
    detector = make_detector(job.log_id, options)
    results = []
    for prompt in job.prompts:
        program = (options.programs / f"{prompt}.txt").read_text()
        with contextlib.redirect_stdout(io.StringIO()):  # RefAV prints one line per result
            result = run_program(
                program, prompt, options.tracks / job.log_id, options.output / "results", detector
            )
        results.append(result)
    return results


def make_detector(log_id: str, options: argparse.Namespace) -> Detector:
    if options.method == "refav":
        return RefAVDetector()
    tracks = load_scene(options.tracks, options.sensor_root / options.split, log_id).tracks
    if options.method == "teacher":
        labels = label_log(options.tracks / log_id)
        return EventDetector(labels, tracks.timestamps_by_track(), refav_conventions=True)
    checkpoint = load_checkpoint(options.checkpoint)
    scores = PredicateScores.load(
        scores_path(log_id, options), checkpoint.fingerprint, tracks.fingerprint()
    )
    detector = EventDetector(
        events_from_scores(scores, checkpoint.thresholds), tracks.timestamps_by_track()
    )
    if options.method == "model":
        return detector
    return RefAVExtentDetector(detector, options.method.removeprefix("model-"))


if __name__ == "__main__":
    main()
