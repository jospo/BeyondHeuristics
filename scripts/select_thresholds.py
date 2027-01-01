"""Select the thresholds of a trained model on ground truth, as for the paper.

Turning and lane change use the thresholds with the best frame-level F1, from `evaluate_frames.py`.
Crossing and passing share the threshold with the best HOTA-Temporal, averaged over all log-prompt
pairs whose program asks for them. The checkpoint with the new thresholds is `<output>/model.pt`.

Example:
    python scripts/select_thresholds.py --checkpoint outputs/train_ours_seed2333/model.pt \
        --frames outputs/train_ours_seed2333/frames_gt --tracks data/tracks/ground_truth/val \
        --sensor-root data/argoverse2/sensor --labels data/benchmark_labels_val.pkl \
        --output outputs/train_ours_seed2333/selected
"""

import argparse
import contextlib
import io
import json
import pickle
from pathlib import Path

import torch

from beyond_heuristics.evaluation import center_ego_boxes, load_results, mean_pair_hota, score
from beyond_heuristics.inference import PredicateScores
from beyond_heuristics.mining import (
    EventDetector, configure_refav, events_from_scores, run_program,
)  # fmt: skip
from beyond_heuristics.model import load_checkpoint, save_checkpoint
from beyond_heuristics.parallel import run_parallel
from beyond_heuristics.predicates import Family
from beyond_heuristics.scene import load_scene

BENCHMARK = Path(__file__).parents[1] / "benchmark"
CANDIDATES = (0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True, help="output of evaluate_frames.py")
    parser.add_argument("--tracks", type=Path, required=True, help="ground-truth tracks")
    parser.add_argument("--sensor-root", type=Path, required=True, help="Argoverse 2 sensor data")
    parser.add_argument("--split", default="val")
    parser.add_argument("--labels", type=Path, required=True, help="benchmark labels")
    parser.add_argument("--pairs", type=Path, default=BENCHMARK / "log_prompt_pairs_val.json")
    parser.add_argument("--programs", type=Path, default=BENCHMARK / "programs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    options = parse_arguments()
    checkpoint = load_checkpoint(options.checkpoint)
    pairs = crossing_pairs(options)
    jobs = [(log_id, prompts, options) for log_id, prompts in pairs.items()]
    run_parallel(mine_log, jobs, options.workers, "Logs")
    jobs = [(value, pairs, options) for value in CANDIDATES]
    hota = dict(zip(CANDIDATES, run_parallel(evaluate_threshold, jobs, options.workers, "Scores")))

    best = max(hota, key=hota.get)
    thresholds = {**frame_thresholds(options), Family.CROSSING: best, Family.PASSING: best}
    save_checkpoint(
        options.output / "model.pt", checkpoint.model, thresholds, checkpoint.label_parameters
    )
    report = {
        "thresholds": {family.value: value for family, value in thresholds.items()},
        "mean_pair_hota_temporal": hota,
        "checkpoint_fingerprint": checkpoint.fingerprint,
    }
    (options.output / "selection.json").write_text(json.dumps(report, indent=2))
    for value, result in hota.items():
        print(f"{value:4.2f}  HOTA-Temporal {100 * result:5.2f}{'  best' if value == best else ''}")
    print("thresholds:", report["thresholds"])


def crossing_pairs(options: argparse.Namespace) -> dict[str, list[str]]:
    """The benchmark pairs whose program asks for crossing or passing."""
    pairs = {}
    for log_id, prompts in json.loads(options.pairs.read_text()).items():
        for prompt in prompts:
            if "being_crossed_by" in (options.programs / f"{prompt}.txt").read_text():
                pairs.setdefault(log_id, []).append(prompt)
    return pairs


def frame_thresholds(options: argparse.Namespace) -> dict[Family, float]:
    saved = json.loads((options.frames / "thresholds.json").read_text())
    return {family: saved[family.value] for family in (Family.TURNING, Family.LANE_CHANGE)}


def results_dir(value: float, options: argparse.Namespace) -> Path:
    return options.output / f"threshold_{value:.2f}"


def mine_log(log_id: str, prompts: list[str], options: argparse.Namespace) -> None:
    """Run the programs of one log with every candidate."""
    torch.set_num_threads(1)
    configure_refav(options.sensor_root)
    tracks = load_scene(options.tracks, options.sensor_root / options.split, log_id).tracks
    scores = PredicateScores.load(
        options.frames / "scores" / f"{log_id}.npz",
        load_checkpoint(options.checkpoint).fingerprint,
        tracks.fingerprint(),
    )
    for value in CANDIDATES:
        thresholds = {**frame_thresholds(options), Family.CROSSING: value, Family.PASSING: value}
        detector = EventDetector(
            events_from_scores(scores, thresholds), tracks.timestamps_by_track()
        )
        for prompt in prompts:
            program = (options.programs / f"{prompt}.txt").read_text()
            with contextlib.redirect_stdout(io.StringIO()):  # RefAV prints one line per result
                run_program(
                    program, prompt, options.tracks / log_id, results_dir(value, options), detector
                )


def evaluate_threshold(
    value: float, pairs: dict[str, list[str]], options: argparse.Namespace
) -> float:
    folder = results_dir(value, options)
    predictions = load_results(folder, pairs)
    with open(options.labels, "rb") as file:
        labels = pickle.load(file)
    labels = {key: labels[key] for key in predictions}
    center_ego_boxes(predictions, labels)
    with contextlib.redirect_stdout(io.StringIO()):
        score(predictions, labels, folder / "evaluation")
    return mean_pair_hota(folder / "evaluation")


if __name__ == "__main__":
    main()
