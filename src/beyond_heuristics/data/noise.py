"""Tracker-like noise on the agent histories, used for training."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..scene.geometry import wrap_angle

MIN_FLIP_SPEED = 0.3  # headings of parked agents are not flipped


@dataclass(frozen=True)
class TrackerNoise:
    """Independent noise per agent and slot, applied in the order of the fields."""

    position_std: float  # metres
    heading_std_deg: float
    flip_prob: float  # heading turned by 180 degrees
    dropout_prob: float  # slot becomes unobserved; never the current one

    def apply(
        self,
        positions: Tensor,
        headings: Tensor,
        speeds: Tensor,
        padding: Tensor,
        current_slot: int,
        rng: np.random.Generator,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return noisy copies of positions ``(A, T, 2)``, headings and padding ``(A, T)``."""
        positions, headings, padding = positions.clone(), headings.clone(), padding.clone()
        slots = [torch.nonzero(~row).flatten() for row in padding]

        for agent, seen in enumerate(slots):
            noise = rng.normal(0.0, self.position_std, (len(seen), 2))
            positions[agent, seen] += torch.from_numpy(noise.astype(np.float32))
        for agent, seen in enumerate(slots):
            noise = rng.normal(0.0, np.deg2rad(self.heading_std_deg), len(seen))
            noise = torch.from_numpy(noise.astype(np.float32))
            headings[agent, seen] = wrap_angle(headings[agent, seen] + noise)
        for agent, seen in enumerate(slots):
            if speeds[agent, seen].mean() < MIN_FLIP_SPEED:
                continue
            flipped = seen[torch.from_numpy(rng.random(len(seen)) < self.flip_prob)]
            headings[agent, flipped] = wrap_angle(headings[agent, flipped] + np.pi)
        for agent, seen in enumerate(slots):
            dropped = seen[torch.from_numpy(rng.random(len(seen)) < self.dropout_prob)]
            padding[agent, dropped[dropped != current_slot]] = True

        return (
            positions.masked_fill(padding[..., None], 0.0),
            headings.masked_fill(padding, 0.0),
            padding,
        )
