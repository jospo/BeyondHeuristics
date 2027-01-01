"""Read tracks and map of one Argoverse 2 log."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .categories import EGO_CATEGORY
from .geometry import rotation_from_quaternion, yaw_from_quaternion
from .road_map import RoadMap, load_road_map
from .tracks import NO_FRAME, STEP_S, Tracks

ANNOTATIONS_FILE = "sm_annotations.feather"
POSES_FILE = "city_SE3_egovehicle.feather"
_QUATERNION = ["qw", "qx", "qy", "qz"]
_TRANSLATION = ["tx_m", "ty_m", "tz_m"]


@dataclass(frozen=True)
class Scene:
    log_id: str
    tracks: Tracks
    road_map: RoadMap


def load_scene(tracks_dir: Path, sensor_dir: Path, log_id: str) -> Scene:
    """Load one log.

    Args:
        tracks_dir: folder with ``<log_id>/sm_annotations.feather``, ground truth or tracker output,
            boxes in the ego frame of their timestamp.
        sensor_dir: Argoverse 2 sensor split with the ego poses and the map of the log.
        log_id: name of the log.
    """
    log_dir = Path(sensor_dir) / log_id
    boxes = pd.read_feather(Path(tracks_dir) / log_id / ANNOTATIONS_FILE)
    poses = pd.read_feather(log_dir / POSES_FILE)
    tracks = build_tracks(boxes, poses)
    if has_missing_frames(tracks):
        warnings.warn(f"{log_id}: frames are missing, so later steps are not 0.1 s apart")
    return Scene(log_id, tracks, load_road_map(log_dir))


def build_tracks(boxes: pd.DataFrame, poses: pd.DataFrame) -> Tracks:
    """Transform boxes from the ego frame to the city frame and arrange them by agent and step."""
    timestamps = np.intersect1d(boxes["timestamp_ns"], poses["timestamp_ns"])
    if len(timestamps) == 0:
        raise ValueError("boxes and ego poses have no common timestamp")
    boxes = boxes[boxes["timestamp_ns"].isin(timestamps)]
    frame = np.searchsorted(timestamps, boxes["timestamp_ns"])
    position, heading = _to_city_frame(boxes, frame, _poses_at(poses, timestamps))

    names = boxes["track_uuid"].astype(str).to_numpy()
    ids, agent = np.unique(names, return_inverse=True)
    if len(np.unique(agent * len(timestamps) + frame)) < len(boxes):
        raise ValueError("a track has more than one box at the same timestamp")

    order = np.lexsort((frame, agent))
    agent, frame = agent[order], frame[order]
    position, heading = position[order], heading[order]
    velocity = _velocities(agent, position, timestamps[frame])
    category = boxes["category"].to_numpy()[order][np.searchsorted(agent, np.arange(len(ids)))]

    stride = _steps_per_frame(timestamps)
    num_steps = stride * (len(timestamps) - 1) + 1
    step = frame * stride

    def on_grid(values: np.ndarray, dtype=np.float64) -> np.ndarray:
        grid = np.zeros((len(ids), num_steps) + values.shape[1:], dtype=dtype)
        grid[agent, step] = values
        return grid

    step_timestamps = np.full(num_steps, NO_FRAME, dtype=np.int64)
    step_timestamps[::stride] = timestamps
    ego = np.flatnonzero(category == EGO_CATEGORY)
    if len(ego) != 1:
        raise ValueError(f"expected one {EGO_CATEGORY} track, found {len(ego)}")
    return Tracks(
        ids=tuple(ids.tolist()),
        categories=tuple(category.tolist()),
        ego_index=int(ego[0]),
        timestamps_ns=step_timestamps,
        observed=on_grid(np.ones(len(step), dtype=bool), dtype=bool),
        position=on_grid(position),
        velocity=on_grid(velocity),
        heading=on_grid(heading),
    )


def has_missing_frames(tracks: Tracks) -> bool:
    """Whether two neighbouring frames are further apart than the others."""
    gaps = np.diff(tracks.timestamps_ns[tracks.timestamps_ns != NO_FRAME])
    return len(gaps) > 0 and bool(gaps.max() > 1.5 * np.quantile(gaps, 0.5, method="lower"))


def _poses_at(poses: pd.DataFrame, timestamps: np.ndarray) -> pd.DataFrame:
    return (
        poses.drop_duplicates("timestamp_ns", keep="last").set_index("timestamp_ns").loc[timestamps]
    )


def _to_city_frame(
    boxes: pd.DataFrame, frame: np.ndarray, poses: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """City positions ``(N, 2)`` and headings ``(N,)`` of boxes; poses are in single precision."""
    ego_rotation = rotation_from_quaternion(poses[_QUATERNION].to_numpy()).astype(np.float32)
    ego_translation = poses[_TRANSLATION].to_numpy(dtype=np.float32)
    local = boxes[_TRANSLATION].to_numpy(dtype=np.float32)
    position = (ego_rotation[frame] @ local[..., None])[..., 0] + ego_translation[frame]
    ego_yaw = yaw_from_quaternion(poses[_QUATERNION].to_numpy())
    heading = yaw_from_quaternion(boxes[_QUATERNION].to_numpy()) + ego_yaw[frame]
    return position[:, :2].astype(np.float64), heading


def _velocities(agent: np.ndarray, position: np.ndarray, timestamp_ns: np.ndarray) -> np.ndarray:
    """Difference to the previous box of the same track; zero for the first box."""
    velocity = np.zeros_like(position)
    seconds = np.diff(timestamp_ns) / 1e9
    same_track = np.diff(agent) == 0
    difference = np.diff(position, axis=0)
    velocity[1:][same_track] = difference[same_track] / seconds[same_track, None]
    return velocity


def _steps_per_frame(timestamps: np.ndarray) -> int:
    """1 for a 10 Hz input, 5 for a 2 Hz input."""
    if len(timestamps) < 2:
        return 1
    return max(1, round(float(np.median(np.diff(timestamps))) / (STEP_S * 1e9)))
