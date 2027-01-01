"""Model input: the agents and lanes around one agent at one step."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..scene import RoadMap, Scene, Tracks
from ..scene.categories import agent_type
from ..scene.geometry import wrap_angle
from .lane_features import lane_features
from .noise import TrackerNoise

PAST_SLOTS = 13
FUTURE_SLOTS = 6
NUM_SLOTS = PAST_SLOTS + 1 + FUTURE_SLOTS
CURRENT_SLOT = PAST_SLOTS
STEPS_PER_SLOT = 5
SLOT_S = 0.5
RADIUS_M = 150.0
PIVOT_SLOT = NUM_SLOTS - 1  # end of the window


@dataclass(frozen=True)
class Window:
    """``A`` agents over ``T`` slots and ``L`` lines, in the frame of the anchor agent.

    The anchor is the first agent. Unobserved slots and points outside the window are zero.
    """

    agent_index: Tensor  # (A,) index in the tracks of the scene
    agent_types: Tensor  # (A,) AgentType
    positions: Tensor  # (A, T, 2)
    headings: Tensor  # (A, T)
    speed_change: Tensor  # (A, T)
    lane_features: Tensor  # (A, T, 8)
    padding: Tensor  # (A, T) true where unobserved
    line_points: Tensor  # (L, 20, 2)
    line_point_padding: Tensor  # (L, 20) true outside the window
    line_centers: Tensor  # (L, 2)
    line_headings: Tensor  # (L,)
    line_types: Tensor  # (L,) LineType


def build_window(
    scene: Scene,
    step: int,
    anchor: int,
    noise: TrackerNoise | None = None,
    rng: np.random.Generator | None = None,
    pivot_slot: int = PIVOT_SLOT,
) -> Window:
    """Window around agent `anchor` at `step`, with optional tracker noise."""
    tracks = scene.tracks
    if not tracks.observed[anchor, step]:
        raise ValueError(f"anchor {tracks.ids[anchor]} is not observed at step {step}")
    origin = torch.from_numpy(tracks.position[anchor, step]).float()
    rotation = _rotation(torch.tensor(tracks.heading[anchor, step], dtype=torch.float32))

    agents = _select_agents(tracks, step, anchor)
    positions, headings, speeds, padding = _histories(
        tracks, agents, step, anchor, origin, rotation
    )
    if noise is not None:
        if rng is None:
            raise ValueError("noise needs a random generator")
        positions, headings, padding = noise.apply(
            positions, headings, speeds, padding, CURRENT_SLOT, rng
        )
        speeds = _speeds_from_positions(positions, padding)

    lines, widths = _lines_near(scene.road_map, origin, rotation)
    types = [agent_type(tracks.categories[a]) for a in agents]
    return Window(
        agent_index=torch.from_numpy(agents),
        agent_types=torch.tensor(types),
        positions=positions,
        headings=headings,
        speed_change=_change(speeds, padding),
        lane_features=lane_features(
            positions,
            padding,
            lines["line_points"],
            lines["line_point_padding"],
            widths,
            pivot_slot,
        ),
        padding=padding,
        **lines,
    )


def _rotation(angle: Tensor) -> Tensor:
    """Matrix that rotates row vectors by ``-angle``."""
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])])


def _select_agents(tracks: Tracks, step: int, anchor: int) -> np.ndarray:
    """The anchor, then all other agents visible within the radius."""
    visible = tracks.visible_at(step)
    offset = tracks.position[visible, step].astype(np.float32)
    offset -= tracks.position[anchor, step].astype(np.float32)
    near = visible[np.linalg.norm(offset, axis=1) <= RADIUS_M]
    return np.concatenate([[anchor], near[near != anchor]])


def _histories(
    tracks: Tracks, agents: np.ndarray, step: int, anchor: int, origin: Tensor, rotation: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Positions, headings, speeds and padding of the agents, one value per slot."""
    steps = step + (np.arange(NUM_SLOTS) - CURRENT_SLOT) * STEPS_PER_SLOT
    inside = (steps >= 0) & (steps < tracks.num_steps)
    steps = np.where(inside, steps, 0)

    def at_slots(values: np.ndarray) -> Tensor:
        return torch.from_numpy(values[agents][:, steps]).float()

    padding = torch.from_numpy(~(tracks.observed[agents][:, steps] & inside))
    positions = torch.matmul(at_slots(tracks.position) - origin, rotation)
    anchor_heading = torch.tensor(tracks.heading[anchor, step], dtype=torch.float32)
    headings = wrap_angle(at_slots(tracks.heading) - anchor_heading)
    speeds = torch.linalg.vector_norm(at_slots(tracks.velocity), dim=-1)
    return (
        positions.masked_fill(padding[..., None], 0.0),
        headings.masked_fill(padding, 0.0),
        speeds.masked_fill(padding, 0.0),
        padding,
    )


def _speeds_from_positions(positions: Tensor, padding: Tensor) -> Tensor:
    """Speed from the previous slot; the first slot of a visible run uses the next one."""
    gap = padding[:, 1:] | padding[:, :-1]
    step = ((positions[:, 1:] - positions[:, :-1]) / SLOT_S).masked_fill(gap[..., None], 0.0)
    velocity = torch.zeros_like(positions)
    velocity[:, 1:] = step
    starts = ~padding
    starts[:, 1:] &= padding[:, :-1]
    use_next = starts[:, :-1] & ~padding[:, 1:]
    velocity[:, :-1] = torch.where(use_next[..., None], step, velocity[:, :-1])
    return torch.linalg.norm(velocity, dim=-1)


def _change(values: Tensor, padding: Tensor) -> Tensor:
    """Difference to the previous slot, zero next to unobserved slots."""
    change = torch.zeros_like(values)
    gap = padding[:, 1:] | padding[:, :-1]
    change[:, 1:] = (values[:, 1:] - values[:, :-1]).masked_fill(gap, 0.0)
    return change


def _lines_near(
    road_map: RoadMap, origin: Tensor, rotation: Tensor
) -> tuple[dict[str, Tensor], Tensor]:
    """Lines with at least one point inside the window, and their widths."""
    near = road_map.near(origin.numpy(), RADIUS_M)
    points = torch.from_numpy(road_map.centerlines[near]).float()
    points = torch.matmul(points - origin, rotation)
    outside = (points.abs() > RADIUS_M).any(dim=-1)
    kept = ~outside.all(dim=-1)
    points, outside = points[kept], outside[kept]
    middle = points.shape[1] // 2
    first, second = points[:, middle - 1], points[:, middle]
    lines = dict(
        line_points=points.masked_fill(outside[..., None], 0.0),
        line_point_padding=outside,
        line_centers=points[:, middle - 1 : middle + 1].mean(dim=1),
        line_headings=torch.atan2(second[:, 1] - first[:, 1], second[:, 0] - first[:, 0]),
        line_types=torch.from_numpy(road_map.types[near])[kept],
    )
    return lines, torch.from_numpy(road_map.widths[near]).float()[kept]
