"""Label rule for lane changes: the assigned lane switches to a neighbour of the previous lane."""

from pathlib import Path

import numpy as np
from av2.map.lane_segment import LaneSegment
from refAV.utils import get_nth_pos_deriv, get_pos_within_lane

from ..predicates import Family
from .parameters import LABEL_RULES

RULE = LABEL_RULES[Family.LANE_CHANGE]
MAX_EXTENT_NS = int(RULE.max_extent_s * 1e9)


def label_lane_change(
    track: str, log_dir: Path, lanes: dict[int, LaneSegment | None]
) -> dict[str, set[int]]:
    """Timestamps of lane changes to the left and right, at most 2 s before and after the switch.

    Args:
        lanes: lane segment of the track at every timestamp.
    """
    position, times = get_nth_pos_deriv(track, 0, log_dir)
    velocity, _ = get_nth_pos_deriv(track, 1, log_dir)
    changes = {"left": set(), "right": set()}
    offsets: dict[int, float | None] = {}

    def offset(frame: int) -> float | None:
        """Lateral position in the lane, increasing to the right."""
        if frame not in offsets:
            offsets[frame] = get_pos_within_lane(position[frame], lanes[times[frame]])[1]
        return offsets[frame]

    def drifts(frame: int, sign: int) -> bool:
        before, after = offset(frame - 1), offset(frame)
        return bool(before and after and (after - before) * sign > 0)

    for switch in range(1, len(times)):
        before, after = lanes[times[switch - 1]], lanes[times[switch]]
        if not before or not after or abs(velocity[switch, 1]) < RULE.min_speed_m_s:
            continue
        if before.right_neighbor_id == after.id:
            side, sign, boundary = "right", 1, before.right_lane_boundary
        elif before.left_neighbor_id == after.id:
            side, sign, boundary = "left", -1, before.left_lane_boundary
        else:
            continue
        if not _moves_along(boundary.xyz[:, :2], position[switch, :2], velocity[switch, :2]):
            continue
        frame = switch - 1
        while frame > 0 and times[switch] - times[frame] <= MAX_EXTENT_NS:
            if frame != switch - 1 and not drifts(frame + 1, sign):
                break
            changes[side].add(int(times[frame]))
            frame -= 1
        frame = switch
        while frame < len(times) and times[frame] - times[switch] <= MAX_EXTENT_NS:
            if frame != switch and not drifts(frame, sign):
                break
            changes[side].add(int(times[frame]))
            frame += 1
    return changes


def _moves_along(boundary: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> bool:
    """The velocity is within 60 degrees of the boundary at its nearest point."""
    nearest = np.argmin(np.linalg.norm(boundary - position, axis=1))
    direction = boundary[min(len(boundary) - 1, nearest + 1)] - boundary[max(0, nearest - 1)]
    direction = direction / np.linalg.norm(direction + 1e-8)
    cosine = np.dot(direction, velocity / np.linalg.norm(velocity))
    return bool(abs(cosine) >= RULE.min_cos_to_boundary)
