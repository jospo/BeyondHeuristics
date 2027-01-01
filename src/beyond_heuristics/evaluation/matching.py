"""Assign tracker boxes to ground-truth boxes."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..scene import Tracks

MAX_DISTANCE_M = 2.0


def match_tracks(truth: Tracks, tracks: Tracks) -> dict[int, dict[int, int]]:
    """One-to-one assignment at every common timestamp, by the distance between box centres.

    The ego vehicle is only matched with the ego vehicle.

    Returns:
        For every timestamp, the index of the ground-truth track of each assigned track.
    """
    step_of = {int(time): step for step, time in enumerate(tracks.timestamps_ns) if time >= 0}
    matches = {}
    for truth_step, time in enumerate(truth.timestamps_ns.tolist()):
        if time not in step_of:
            continue
        step = step_of[time]
        truth_agents = truth.visible_at(truth_step)
        agents = tracks.visible_at(step)
        offset = truth.position[truth_agents, truth_step][:, None] - tracks.position[agents, step]
        distance = np.linalg.norm(offset, axis=-1)
        truth_is_ego = truth_agents == truth.ego_index
        is_ego = agents == tracks.ego_index
        allowed = (distance <= MAX_DISTANCE_M) & ~truth_is_ego[:, None] & ~is_ego
        allowed |= truth_is_ego[:, None] & is_ego
        rows, columns = linear_sum_assignment(np.where(allowed, distance, 1e6))
        matches[time] = {
            int(agents[column]): int(truth_agents[row])
            for row, column in zip(rows, columns)
            if allowed[row, column]
        }
    return matches
