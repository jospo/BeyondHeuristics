"""Label rule for turns: a sustained yaw rate confirmed by the driven path."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from refAV.atomic_functions import near_intersection
from refAV.utils import get_nth_pos_deriv, get_nth_yaw_deriv, unwrap_func

from ..predicates import Family
from .parameters import LABEL_RULES

RULE = LABEL_RULES[Family.TURNING]
LEFT, RIGHT = 1, -1


def label_turning(track: str, log_dir: Path) -> dict[str, set[int]]:
    """Timestamps of left and right turns."""
    turns = {"left": set(), "right": set()}
    rate, times = get_nth_yaw_deriv(track, 1, log_dir, coordinate_frame="self", in_degrees=True)
    position, position_times = get_nth_pos_deriv(track, 0, log_dir)
    if len(times) < 2:
        return turns
    times = np.asarray(times, dtype=np.int64)
    row_at = {int(time): row for row, time in enumerate(position_times)}
    path = position[[row_at[int(time)] for time in times], :2]
    near = set(unwrap_func(near_intersection)(track, log_dir))

    turning = {LEFT: np.zeros(len(times), dtype=bool), RIGHT: np.zeros(len(times), dtype=bool)}
    for first, last in _runs_of_constant_sign(rate):
        sign = _turn_direction(rate, times, first, last, near)
        if sign:
            turning[sign][first : last + 1] = True

    max_gap = 2 * int(np.median(np.diff(times)))
    for side, sign in (("left", LEFT), ("right", RIGHT)):
        frames = np.flatnonzero(turning[sign])
        gaps = np.flatnonzero(np.diff(times[frames]) > max_gap) + 1
        for run in np.split(frames, gaps):
            if _path_bends(path[run], sign):
                turns[side].update(times[run].tolist())
    return turns


def _runs_of_constant_sign(rate: np.ndarray) -> Iterator[tuple[int, int]]:
    """First and last frame of every run; the last frame already has the next sign."""
    start, end, final = 0, 0, len(rate) - 1
    while start < final:
        if rate[start] * rate[end] > 0 and end < final:
            end += 1
        else:
            yield start, end
            start, end = end, end + 1


def _turn_direction(
    rate: np.ndarray, times: np.ndarray, first: int, last: int, near_intersection: set[int]
) -> int:
    """LEFT, RIGHT, or 0 if the run is no turn."""
    seconds = float(times[1] - times[0]) / 1e9
    change = np.sum(rate[first : last + 1] * seconds)
    sign = LEFT if change > 0 else RIGHT
    if abs(change) > RULE.min_heading_change_deg:
        return sign
    at_start, at_end = first == 0, last == len(rate) - 1
    cut_off = (at_start and rate[first] * sign > RULE.min_yaw_rate_deg_s) or (
        at_end and rate[last] * sign > RULE.min_yaw_rate_deg_s
    )
    at_intersection = (at_start and times[0] in near_intersection) or (
        at_end and times[-1] in near_intersection
    )
    fast = np.mean(rate[first : last + 1]) * sign > RULE.min_yaw_rate_deg_s
    is_partial_turn = (
        cut_off and at_intersection and fast and abs(change) > RULE.min_partial_heading_change_deg
    )
    return sign if is_partial_turn else 0


def _path_bends(path: np.ndarray, sign: int) -> bool:
    """The path is long enough and bends to the same side as the heading."""
    steps = RULE.path_direction_steps
    if len(path) <= steps:
        return False
    if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < RULE.min_path_m:
        return False
    start = path[steps] - path[0]
    end = path[-1] - path[-1 - steps]
    if min(np.linalg.norm(start), np.linalg.norm(end)) < 1e-6:
        return False
    bend = np.rad2deg(np.arctan2(end[1], end[0])) - np.rad2deg(np.arctan2(start[1], start[0]))
    bend = (bend + 180.0) % 360.0 - 180.0
    return bool(abs(bend) >= RULE.min_path_bend_deg and bend * sign > 0)
