"""Training targets of a window."""

from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

from ..labels.event_table import ON_ROAD, EventTable
from ..predicates import AGENT_PREDICATE_NAMES, PAIR_PREDICATE_NAMES
from ..scene import Tracks
from ..scene.categories import AgentType
from .window import CURRENT_SLOT, Window

MAX_PAIR_DISTANCE_M = 60.0


@dataclass(frozen=True)
class Targets:
    """Labels at the current step; entries that are not valid do not count in the loss.

    Turning and lane changes are only defined for vehicles and cyclists on the road, crossing and
    passing for pairs within `MAX_PAIR_DISTANCE_M`.
    """

    agent: Tensor  # (A, 4) bool, in the order of AGENT_PREDICATES
    pair: Tensor  # (A, A, 4) bool, actor, reference, in the order of PAIR_PREDICATES
    agent_valid: Tensor  # (A,)
    pair_valid: Tensor  # (A, A)

    def to(self, device: torch.device | str) -> "Targets":
        return Targets(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def build_targets(window: Window, tracks: Tracks, step: int, labels: EventTable) -> Targets:
    time = int(tracks.timestamps_ns[step])
    row_of = {tracks.ids[index]: row for row, index in enumerate(window.agent_index.tolist())}
    count = len(row_of)

    def agents_with(predicate: str) -> Tensor:
        table = labels.agents.get(predicate, {})
        return torch.tensor([time in table.get(track, ()) for track in row_of])

    agent = torch.stack([agents_with(name) for name in AGENT_PREDICATE_NAMES], dim=-1)
    pair = torch.zeros(count, count, len(PAIR_PREDICATE_NAMES), dtype=torch.bool)
    for index, name in enumerate(PAIR_PREDICATE_NAMES):
        for (actor, reference), times in labels.pairs.get(name, {}).items():
            if actor in row_of and reference in row_of and time in times:
                pair[row_of[actor], row_of[reference], index] = True

    visible = ~window.padding[:, CURRENT_SLOT]
    road_user = torch.isin(window.agent_types, torch.tensor([AgentType.VEHICLE, AgentType.CYCLIST]))
    centers = window.positions[:, CURRENT_SLOT]
    near = torch.cdist(centers, centers) <= MAX_PAIR_DISTANCE_M
    return Targets(
        agent=agent,
        pair=pair,
        agent_valid=visible & road_user & agents_with(ON_ROAD),
        pair_valid=visible[:, None] & visible & near & ~torch.eye(count, dtype=torch.bool),
    )


def collate_targets(targets: list[Targets]) -> Targets:
    """Pad to the largest number of agents; added entries are not valid."""
    size = max(len(target.agent) for target in targets)

    def pad(name: str) -> Tensor:
        rows = []
        for target in targets:
            values = getattr(target, name)
            shape = [size, size] if name.startswith("pair") else [size]
            row = values.new_zeros(shape + list(values.shape[len(shape) :]))
            row[tuple(slice(values.shape[axis]) for axis in range(len(shape)))] = values
            rows.append(row)
        return torch.stack(rows)

    return Targets(**{field.name: pad(field.name) for field in fields(Targets)})


def observed_steps(tracks: Tracks) -> np.ndarray:
    """Steps with at least one observed agent."""
    return np.flatnonzero(tracks.observed.any(axis=0))
