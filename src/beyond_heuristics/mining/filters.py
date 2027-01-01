"""Checks that remove detected events. Events are nested as in RefAV: ``{track: timestamps}`` or
``{track: {related track: timestamps}}``."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import refAV.atomic_functions as refav
from refAV.utils import get_cuboid_from_uuid, get_nth_pos_deriv

from .events import restrict, split_runs
from .rules import Surface

ROAD_USERS = ("VEHICLE", "BICYCLE", "BICYCLIST", "MOTORCYCLIST")
CROSSING_TOLERANCE_NS = 1_000_000_000
REACH_MARGIN_M = 1.0


def keep_road_users(events: dict, log_dir: Path, surface: Surface) -> dict:
    """Keep tracks that are vehicles or cyclists, while they are on the given surface."""
    if not events:
        return {}
    road_users: dict[str, set[int]] = {}
    for category in ROAD_USERS:
        for track, timestamps in refav.get_objects_of_category(log_dir, category).items():
            road_users.setdefault(track, set()).update(timestamps)
    on_surface = getattr(refav, surface.value)(events, log_dir)
    kept = {t: restrict(e, road_users[t]) for t, e in on_surface.items() if t in road_users}
    return {track: event for track, event in kept.items() if event}


@dataclass(frozen=True)
class CrossingQuery:
    """The arguments of RefAV's ``being_crossed_by`` that the model does not know."""

    direction: Literal["forward", "backward", "left", "right"]
    in_direction: Literal["clockwise", "counterclockwise", "either"]
    forward_thresh: float


def matching_runs(
    track: str, actor: str, timestamps: list[int], query: CrossingQuery, log_dir: Path
) -> list[int]:
    """Runs in which `actor` moves in the queried direction and crosses within reach of `track`.

    RefAV's frame points from the track towards `query.direction`; the actor crosses along y.
    """
    position, times = get_nth_pos_deriv(
        actor, 0, log_dir, coordinate_frame=track, direction=query.direction
    )
    times = np.asarray(times, dtype=np.int64)
    ahead, sideways = position[:, 0], position[:, 1]
    runs = [
        run
        for run in split_runs(timestamps)
        if _moves_in_direction(sideways[np.isin(times, run)], query.in_direction)
    ]
    if len(times) >= 2:
        box = get_cuboid_from_uuid(track, log_dir)
        half_length, half_width = box.length_m / 2, box.width_m / 2
        crossing = _crosses_an_edge(sideways, half_width)
        crossing &= ahead[1:] >= half_length - REACH_MARGIN_M
        crossing &= ahead[1:] <= half_length + query.forward_thresh
        crossing_times = times[1:][crossing]
        runs = [run for run in runs if _is_near(run, crossing_times)]
    return [timestamp for run in runs for timestamp in run]


def _moves_in_direction(sideways: np.ndarray, in_direction: str) -> bool:
    change = sideways[-1] - sideways[0] if len(sideways) > 1 else 0.0
    if in_direction == "clockwise":
        return change <= 0
    if in_direction == "counterclockwise":
        return change >= 0
    return True


def _crosses_an_edge(sideways: np.ndarray, half_width: float) -> np.ndarray:
    """For every step after the first: did the actor pass the left or right edge of the track?"""
    before, after = sideways[:-1], sideways[1:]
    crossed = np.zeros(len(before), dtype=bool)
    for edge in (-half_width, half_width):
        crossed |= ((before < edge) & (edge < after)) | ((after < edge) & (edge < before))
    return crossed


def _is_near(run: list[int], crossing_times: np.ndarray) -> bool:
    after_start = crossing_times >= run[0] - CROSSING_TOLERANCE_NS
    return bool(np.any(after_start & (crossing_times <= run[-1] + CROSSING_TOLERANCE_NS)))
