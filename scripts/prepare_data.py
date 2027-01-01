"""Convert downloaded files to the layout of this repository, with the functions of RefAV.

Ground-truth tracks, and the benchmark labels for a list of prompts:
    python scripts/prepare_data.py ground-truth \
        --annotations data/downloads/scenario_mining_val_annotations.feather \
        --pairs benchmark/log_prompt_pairs_val.json --labels data/benchmark_labels_val.pkl \
        --sensor-root data/argoverse2/sensor --output data/tracks/ground_truth/val

Tracker output in the format of the Argoverse 2 tracking challenge (city frame, one pickle):
    python scripts/prepare_data.py tracker --predictions data/downloads/Le3DE2E_val.pkl \
        --sensor-root data/argoverse2/sensor --output data/tracks/le3de2e/val

Without `--score-thresholds`, RefAV keeps the 100 best tracks per class and log; the paper uses this
for Le3DE2E. For the two AB3DMOT trackers it uses the thresholds in `benchmark/tracker_thresholds`.
"""

import argparse
import contextlib
import io
import json
import pickle
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import refAV.dataset_conversion as conversion
from tqdm import tqdm

from beyond_heuristics.mining import configure_refav
from beyond_heuristics.parallel import run_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    truth = commands.add_parser("ground-truth", help="tracks and labels of the benchmark")
    truth.add_argument("--annotations", type=Path, required=True)
    truth.add_argument("--pairs", type=Path, help="prompts per log to write labels for")
    truth.add_argument("--labels", type=Path, help="output file with the labels of --pairs")
    tracker = commands.add_parser("tracker", help="output of a 3D tracker")
    tracker.add_argument("--predictions", type=Path, required=True)
    tracker.add_argument("--score-thresholds", type=Path, help="JSON: class name to lowest score")
    for command in (truth, tracker):
        command.add_argument("--sensor-root", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="folder named as its split")
        command.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()

    if "Le3DE2" in str(options.output):
        # RefAV would raise all boxes by half their height, but the public file has box centres.
        parser.error('the output path must not contain "Le3DE2"; use for example "le3de2e"')
    if options.command == "tracker":
        convert_tracker(options)
        return
    if (options.pairs is None) != (options.labels is None):
        parser.error("--pairs and --labels belong together")
    annotations = pd.read_feather(options.annotations)
    write_tracks(annotations, options.output)
    if options.pairs:
        write_labels(annotations, options)


def write_tracks(annotations: pd.DataFrame, output: Path) -> None:
    """The file repeats all boxes of a log for each prompt; keep them once."""
    for log_id, rows in tqdm(annotations.groupby("log_id"), desc="Tracks"):
        rows = rows[rows["prompt"] == rows["prompt"].iloc[0]]
        (output / log_id).mkdir(parents=True, exist_ok=True)
        rows = rows.drop(columns=["log_id", "prompt", "mining_category"]).reset_index(drop=True)
        rows.to_feather(output / log_id / "sm_annotations.feather")


def write_labels(annotations: pd.DataFrame, options: argparse.Namespace) -> None:
    groups = dict(list(annotations.groupby(["log_id", "prompt"])))
    pairs = json.loads(options.pairs.read_text())
    keys = [(log_id, prompt) for log_id, prompts in pairs.items() for prompt in prompts]
    with tempfile.TemporaryDirectory() as folder:
        jobs = [partial(convert_labels, key, groups[key], Path(folder), options) for key in keys]
        run_jobs(jobs, options.workers, "Labels")
        labels = {}
        for log_id, prompt in keys:
            labels.update(pickle.loads((Path(folder) / log_id / f"{prompt}.pkl").read_bytes()))
    options.labels.write_bytes(pickle.dumps(labels))


def convert_labels(
    key: tuple[str, str], rows: pd.DataFrame, folder: Path, options: argparse.Namespace
) -> None:
    configure_conversion(options)
    (folder / key[0]).mkdir(exist_ok=True)
    conversion.convert_log_prompt_df(*key, rows, folder)


def convert_tracker(options: argparse.Namespace) -> None:
    with open(options.predictions, "rb") as file:
        predictions = pickle.load(file)
    options.output.mkdir(parents=True, exist_ok=True)
    jobs = [partial(convert_log, log_id, f, options) for log_id, f in predictions.items()]
    run_jobs(jobs, options.workers, "Logs")


def convert_log(log_id: str, frames: list[dict], options: argparse.Namespace) -> None:
    configure_conversion(options)
    if options.score_thresholds:
        thresholds = json.loads(options.score_thresholds.read_text())
        frames = [keep_confident_boxes(frame, thresholds) for frame in frames]
    limit_tracks = options.score_thresholds is None
    conversion.process_sequences(
        log_id, frames, options.sensor_root, options.output, filter=limit_tracks
    )


def keep_confident_boxes(frame: dict, thresholds: dict[str, float]) -> dict:
    """Remove boxes below the threshold of their class, and classes without a threshold."""
    lowest = np.array([thresholds.get(name, np.inf) for name in frame["name"]])
    keep = np.asarray(frame["score"]) >= lowest
    boxes = ("translation_m", "size", "yaw", "name", "track_id", "score")
    return {"timestamp_ns": frame["timestamp_ns"]} | {k: np.asarray(frame[k])[keep] for k in boxes}


def configure_conversion(options: argparse.Namespace) -> None:
    configure_refav(options.sensor_root)
    conversion.AV2_DATA_DIR = options.sensor_root
    conversion.SM_DATA_DIR = options.output.parent


def run_jobs(jobs: list[Callable[[], None]], workers: int, name: str) -> None:
    run_parallel(run_quietly, [(job,) for job in jobs], workers, name)


def run_quietly(job: Callable[[], None]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):  # RefAV prints one line per file
        job()


if __name__ == "__main__":
    main()
