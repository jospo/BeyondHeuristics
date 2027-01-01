"""Label rule for crossing and passing: the actor passes an edge of the reference agent's path."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from av2.structures.cuboid import Cuboid
from refAV.utils import get_cuboid_from_uuid, get_nth_pos_deriv
from scipy.ndimage import median_filter

from ..predicates import PAIR_PREDICATES, Predicate
from .parameters import LABEL_RULES

MAX_REACH_M = max(LABEL_RULES[p.family].reach_m for p in PAIR_PREDICATES)
MEDIAN_FRAMES = 7  # RefAV smooths positions with this filter
TOLERANCE_M = 1e-3
_AXES = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}


@dataclass(frozen=True)
class RelativeMotion:
    """Motion of an actor in the frame of the reference agent."""

    position: np.ndarray  # (T, 2)
    velocity: np.ndarray  # (T, 2)
    timestamps_ns: np.ndarray  # (T,)


@dataclass(frozen=True)
class TrackPath:
    """Pose of one track in the city frame at each of its timestamps."""

    timestamps_ns: np.ndarray  # (T,) in the order of the input file
    position: np.ndarray  # (T, 3)
    rotation: np.ndarray  # (T, 3, 3) from the box frame to the city frame

    @property
    def is_sorted(self) -> bool:
        return bool((np.diff(self.timestamps_ns) > 0).all())


def relative_motions(
    reference: str, frame: TrackPath, paths: dict[str, TrackPath], log_dir: Path
) -> dict[str, RelativeMotion]:
    """Motion of all actors that may cross or pass the reference agent.

    `frame` is the coordinate frame of the reference agent as RefAV defines it, see
    `generate.reference_frame`.
    """
    box = get_cuboid_from_uuid(reference, log_dir)
    motions = {}
    for actor, path in paths.items():
        if actor == reference or not _may_cross(path, frame, box):
            continue
        position, times = get_nth_pos_deriv(actor, 0, log_dir, coordinate_frame=reference)
        velocity, _ = get_nth_pos_deriv(actor, 1, log_dir, coordinate_frame=reference)
        times = np.asarray(times, dtype=np.int64)
        motions[actor] = RelativeMotion(position[:, :2], velocity[:, :2], times)
    return motions


def _may_cross(actor: TrackPath, reference: TrackPath, box: Cuboid) -> bool:
    """Fast check whether the actor crosses any edge of the box within reach.

    It repeats the position part of the label rule for all four directions and avoids computing the
    exact motion for most pairs. It needs tracks that are sorted by time; for others it returns true.
    """
    if not (actor.is_sorted and reference.is_sorted):
        return True
    times, rows, reference_rows = np.intersect1d(
        actor.timestamps_ns, reference.timestamps_ns, return_indices=True
    )
    if len(times) < 2:
        return False
    position = actor.position[rows]
    size = min(MEDIAN_FRAMES, len(position))
    position = median_filter(position, size=(size, 1), mode="nearest")
    offset = position - reference.position[reference_rows]
    x, y, _ = np.einsum("tij,ti->jt", reference.rotation[reference_rows], offset)
    half_length, half_width = box.length_m / 2, box.width_m / 2
    for ahead, side in ((x, y), (-x, y), (y, x), (-y, x)):
        in_reach = (ahead >= half_length - TOLERANCE_M) & (
            ahead <= half_length + MAX_REACH_M + TOLERANCE_M
        )
        low, high = np.minimum(side[:-1], side[1:]), np.maximum(side[:-1], side[1:])
        for edge in (-half_width, half_width):
            crosses = (low < edge + TOLERANCE_M) & (high > edge - TOLERANCE_M)
            if (crosses & in_reach[1:]).any():
                return True
    return False


def label_crossing(
    reference: str, motions: dict[str, RelativeMotion], predicate: Predicate, log_dir: Path
) -> dict[str, set[int]]:
    """Timestamps at which each actor crosses or passes, at most 1 s before and after the edge."""
    box = get_cuboid_from_uuid(reference, log_dir)
    half_length, half_width = box.length_m / 2, box.width_m / 2
    rule = LABEL_RULES[predicate.family]
    max_extent_ns = int(rule.max_extent_s * 1e9)
    events = {}
    for actor, motion in motions.items():
        times = motion.timestamps_ns
        ahead, side = _turn_frame(motion.position, predicate.refav_direction)
        _, side_speed = _turn_frame(motion.velocity, predicate.refav_direction)

        crosses = np.zeros(len(times), dtype=bool)
        for edge in (-half_width, half_width):
            before, after = side[:-1], side[1:]
            crosses[1:] |= (before < edge) & (edge < after) | (after < edge) & (edge < before)
        crosses &= np.abs(side_speed) > rule.min_side_speed_m_s
        crosses &= (ahead >= half_length) & (ahead <= half_length + rule.reach_m)

        found: set[int] = set()
        for frame in np.flatnonzero(crosses):
            sign = np.sign(side[frame] - side[frame - 1])
            belongs = (sign * side < rule.max_side_distance_m) & (
                sign * side_speed > rule.min_side_speed_m_s
            )
            belongs &= ahead >= half_length - rule.reach_margin_m
            belongs &= ahead <= half_length + rule.reach_m
            belongs &= np.abs(times - times[frame]) <= max_extent_ns
            first, last = frame, frame
            while first > 0 and belongs[first - 1]:
                first -= 1
            while last < len(times) and belongs[last]:
                last += 1
            found.update(times[first:last].tolist())
        if found:
            events[actor] = found
    return events


def _turn_frame(vectors: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Components along `direction` and to its left."""
    cos, sin = _AXES[direction]
    x, y = vectors.T
    return cos * x + sin * y, cos * y - sin * x
