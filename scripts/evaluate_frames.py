"""Frame-level F1 per predicate family, on ground-truth tracks or tracker output.

Without `--thresholds` the best thresholds are selected on the given tracks and written to
`thresholds.json`. Select them on ground truth, then reuse the file for trackers:
    python scripts/evaluate_frames.py --checkpoint checkpoints/ours_seed2333.pt \
        --truth data/tracks/ground_truth/val --labels data/labels/val \
        --sensor-root data/argoverse2/sensor --output outputs/frames_gt
    python scripts/evaluate_frames.py ... --tracks data/tracks/le3de2e/val \
        --thresholds outputs/frames_gt/thresholds.json --output outputs/frames_le3de2e
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from tqdm import tqdm

from beyond_heuristics.data import LogWindows
from beyond_heuristics.evaluation import (
    count_frames, f1_at, scores_from_events, select_thresholds,
)  # fmt: skip
from beyond_heuristics.inference import PredicateScores, score_log
from beyond_heuristics.labels import EventTable, check_label_parameters
from beyond_heuristics.labels.generate import label_log
from beyond_heuristics.mining import configure_refav
from beyond_heuristics.model import load_checkpoint
from beyond_heuristics.predicates import Family
from beyond_heuristics.scene import Scene, load_scene


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", choices=("model", "teacher"), default="model")
    parser.add_argument("--checkpoint", type=Path, help="for the model")
    parser.add_argument("--truth", type=Path, required=True, help="ground-truth tracks")
    parser.add_argument("--labels", type=Path, required=True, help="from generate_labels.py")
    parser.add_argument("--tracks", type=Path, help="tracks to evaluate; default: ground truth")
    parser.add_argument("--sensor-root", type=Path, required=True, help="Argoverse 2 sensor data")
    parser.add_argument("--split", default="val")
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    if options.method == "model" and options.checkpoint is None:
        parser.error("--method model needs --checkpoint")
    return options


def main() -> None:
    options = parse_arguments()
    check_label_parameters(options.labels)
    (options.output / "scores").mkdir(parents=True, exist_ok=True)
    predict = make_predictor(options)
    sensor_dir = options.sensor_root / options.split
    label_files = sorted(options.labels.glob("*.parquet"))
    if not label_files:
        raise FileNotFoundError(f"no labels in {options.labels}")

    total = None
    for file in tqdm(label_files, desc="Logs"):
        truth = load_scene(options.truth, sensor_dir, file.stem)
        scene = truth
        if options.tracks:
            scene = load_scene(options.tracks, sensor_dir, file.stem)
        counts = count_frames(truth.tracks, EventTable.load(file), scene.tracks, predict(scene))
        total = {f: counts[f] + (total[f] if total else 0) for f in counts}

    if options.thresholds:
        saved = json.loads(options.thresholds.read_text())
        thresholds = {Family(name): value for name, value in saved.items()}
    else:
        thresholds = select_thresholds(total)
    f1 = f1_at(total, thresholds)
    write_json(options.output / "thresholds.json", thresholds)
    write_json(options.output / "f1.json", f1)
    for family, value in f1.items():
        print(f"{family.value:12s} F1 {value:.3f} at threshold {thresholds[family]}")
    print(f"{'mean':12s} F1 {sum(f1.values()) / len(f1):.3f}")


def make_predictor(options: argparse.Namespace) -> Callable[[Scene], PredicateScores]:
    if options.method == "teacher":
        configure_refav(options.sensor_root)
        tracks_dir = options.tracks or options.truth

        def detect(scene: Scene) -> PredicateScores:
            events = label_log(tracks_dir / scene.log_id)
            return scores_from_events(events, scene.tracks, LogWindows(scene).steps.tolist())

        return detect

    checkpoint = load_checkpoint(options.checkpoint)

    def predict(scene: Scene) -> PredicateScores:
        path = options.output / "scores" / f"{scene.log_id}.npz"
        if path.exists():
            fingerprint = scene.tracks.fingerprint()
            return PredicateScores.load(path, checkpoint.fingerprint, fingerprint)
        scores = score_log(checkpoint, scene, options.device, num_workers=options.workers)
        scores.save(path)
        return scores

    return predict


def write_json(path: Path, values: dict[Family, float]) -> None:
    path.write_text(json.dumps({family.value: value for family, value in values.items()}, indent=2))


if __name__ == "__main__":
    main()
