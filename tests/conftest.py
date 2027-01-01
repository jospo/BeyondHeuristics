"""Small made-up scenes, so that the tests need no dataset."""

import numpy as np
import pytest

from beyond_heuristics.scene import RoadMap, Scene, Tracks

NUM_STEPS = 151


def straight_lane(y: float, width: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Centerline and boundary samples of a lane along the x axis."""
    x = np.linspace(-100, 100, 20)
    centerline = np.stack([x, np.full(20, y)], axis=-1)
    x = np.linspace(-100, 100, 50)
    sides = [np.stack([x, np.full(50, y + side * width / 2)], axis=-1) for side in (1, -1)]
    return centerline, np.concatenate(sides)


def make_road_map(lane_offsets: tuple[float, ...] = (0.0, 4.0)) -> RoadMap:
    lanes = [straight_lane(y) for y in lane_offsets]
    return RoadMap(
        centerlines=np.stack([line for line, _ in lanes]),
        widths=np.full(len(lanes), 4.0),
        types=np.zeros(len(lanes), dtype=int),
        lane_boundaries=np.stack([boundary for _, boundary in lanes]),
    )


def make_tracks(
    positions: np.ndarray, headings: np.ndarray, observed: np.ndarray | None = None
) -> Tracks:
    """Tracks named a, b, c, ... from positions ``(A, T, 2)``; the last agent is the ego vehicle."""
    count, num_steps = headings.shape
    observed = np.ones((count, num_steps), dtype=bool) if observed is None else observed
    velocity = np.gradient(positions, 0.1, axis=1)
    return Tracks(
        ids=tuple(chr(ord("a") + i) for i in range(count)),
        categories=("REGULAR_VEHICLE",) * (count - 1) + ("EGO_VEHICLE",),
        ego_index=count - 1,
        timestamps_ns=np.arange(num_steps, dtype=np.int64) * 100_000_000 + 1,
        observed=observed,
        position=positions * observed[..., None],
        velocity=velocity * observed[..., None],
        heading=headings * observed,
    )


@pytest.fixture
def scene() -> Scene:
    """Three vehicles driving along two lanes; ``b`` changes to the left lane."""
    seconds = np.arange(NUM_STEPS) * 0.1
    positions = np.zeros((3, NUM_STEPS, 2))
    for agent, (start, speed) in enumerate([(-40, 8), (-10, 6), (0, 5)]):
        positions[agent, :, 0] = start + speed * seconds
    positions[1, :, 1] = 4 / (1 + np.exp(-(seconds - 7)))
    return Scene("log", make_tracks(positions, np.zeros((3, NUM_STEPS))), make_road_map())
