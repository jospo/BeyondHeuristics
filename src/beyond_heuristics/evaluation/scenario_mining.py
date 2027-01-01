"""Score mining results with the official Argoverse 2 scorer."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from av2.evaluation.scenario_mining.eval import evaluate

METRICS = ("HOTA-Temporal", "HOTA-Track", "Timestamp F1", "Log F1")
MAX_RANGE_M = 50
EGO_SIZE_M = (4.877, 2.0, 1.473)
EGO_CENTER_M = 1.422  # distance from the pose origin (rear axle) to the centre of the ego box


def load_results(folder: Path, pairs: dict[str, list[str]], suffix: str = "_predictions") -> dict:
    """Read one file per log and prompt; a missing file is an error."""
    results = {}
    for log_id, prompts in pairs.items():
        for prompt in prompts:
            with open(Path(folder) / log_id / f"{prompt}{suffix}.pkl", "rb") as file:
                results.update(pickle.load(file))
    return results


def center_ego_boxes(predictions: dict, labels: dict) -> None:
    """Move ego boxes from the pose origin to their centre, where the labels have them.

    Tracker outputs contain the ego vehicle at the origin of its pose. Without the correction every
    ego match loses similarity. Predictions that already use the centre stay unchanged.
    """
    offsets = []
    for key, frames in predictions.items():
        centers = {f["timestamp_ns"]: f["translation_m"][_is_ego(f), :2] for f in labels[key]}
        for frame in frames:
            box = frame["translation_m"][_is_ego(frame), :2]
            center = centers.get(frame["timestamp_ns"], ())
            if len(box) and len(center):
                offsets.append(np.linalg.norm(box[0] - center[0]))
    if not offsets or np.median(offsets) < EGO_CENTER_M / 2:
        return
    for frames in predictions.values():
        for frame in frames:
            ego = _is_ego(frame)
            yaw = frame["yaw"][ego].astype(np.float64)
            shift = EGO_CENTER_M * np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
            frame["translation_m"][ego, :2] += shift


def score(predictions: dict, labels: dict, output_dir: Path) -> dict[str, float]:
    """The four metrics of the benchmark, between 0 and 1.

    The scorer selects one confidence cut-off for all predictions with the labels. The
    last two metrics are F1 scores in av2 0.3.5.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    values = evaluate(
        predictions, labels, objective_metric="HOTA", max_range_m=MAX_RANGE_M,
        dataset_dir=None, out=str(output_dir),
    )  # fmt: skip
    return dict(zip(METRICS, map(float, values), strict=True))


def mean_pair_hota(output_dir: Path) -> float:
    """HOTA-Temporal averaged over log-prompt pairs, from the files that `score` has written."""
    table = pd.read_csv(Path(output_dir) / "partial_tracks/TRACKER/REFERRED_OBJECT_detailed.csv")
    return float(table.loc[table["seq"] != "COMBINED", "HOTA___AUC"].mean())


def _is_ego(frame: dict) -> np.ndarray:
    return np.abs(frame["size"] - np.array(EGO_SIZE_M)).max(axis=1, initial=0) < 1e-3
