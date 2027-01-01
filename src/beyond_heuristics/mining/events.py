"""Events are lists of timestamps in nanoseconds. RefAV nests them by track and related track."""

from collections.abc import Callable, Iterable

import numpy as np

MAX_GAP_NS = 750_000_000


def split_runs(timestamps: Iterable[int]) -> list[list[int]]:
    """Group timestamps into runs without gaps above 0.75 s."""
    runs: list[list[int]] = []
    for timestamp in sorted(set(timestamps)):
        if runs and timestamp - runs[-1][-1] <= MAX_GAP_NS:
            runs[-1].append(timestamp)
        else:
            runs.append([timestamp])
    return runs


def extend(
    timestamps: Iterable[int], track_timestamps: np.ndarray, before_s: float, after_s: float
) -> list[int]:
    """Extend every run along the track and fill it at the frame rate of the track.

    Without an extension the timestamps stay as they are.
    """
    extended = set(timestamps)
    if before_s == after_s == 0:
        return sorted(extended)
    for run in split_runs(extended):
        first = np.searchsorted(track_timestamps, run[0] - round(before_s * 1e9), "left")
        last = np.searchsorted(track_timestamps, run[-1] + round(after_s * 1e9), "right")
        extended.update(track_timestamps[first:last].tolist())
    return sorted(extended)


def restrict(node: dict | list, timestamps: set[int]) -> dict | list:
    """Keep the given timestamps in every leaf and drop empty branches."""
    if isinstance(node, dict):
        children = {key: restrict(child, timestamps) for key, child in node.items()}
        return {key: child for key, child in children.items() if child}
    return sorted(timestamps.intersection(node))


def map_leaves(node: dict | list, function: Callable[[list], list]) -> dict | list:
    if isinstance(node, dict):
        return {key: map_leaves(child, function) for key, child in node.items()}
    return function(node)
