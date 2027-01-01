"""Pad windows with different numbers of agents and lines to one batch."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .window import Window

_PADDING_FIELDS = ("padding", "line_point_padding")


@dataclass(frozen=True)
class WindowBatch:
    """The fields of `Window` with a leading batch dimension, plus masks of the filled-up rows."""

    agent_types: Tensor  # (B, A)
    positions: Tensor  # (B, A, T, 2)
    headings: Tensor  # (B, A, T)
    speed_change: Tensor  # (B, A, T)
    lane_features: Tensor  # (B, A, T, 8)
    padding: Tensor  # (B, A, T)
    line_points: Tensor  # (B, L, 20, 2)
    line_point_padding: Tensor  # (B, L, 20)
    line_centers: Tensor  # (B, L, 2)
    line_headings: Tensor  # (B, L)
    line_types: Tensor  # (B, L)
    agent_padding: Tensor  # (B, A) true for rows without an agent
    line_padding: Tensor  # (B, L) true for rows without a line

    def to(self, device: torch.device | str) -> "WindowBatch":
        return WindowBatch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def collate_windows(windows: list[Window]) -> WindowBatch:
    batch = {}
    for field in fields(Window):
        if field.name == "agent_index":
            continue
        rows = [getattr(window, field.name) for window in windows]
        fill = field.name in _PADDING_FIELDS
        batch[field.name] = pad_sequence(rows, batch_first=True, padding_value=fill)
    return WindowBatch(
        **batch,
        agent_padding=_row_padding([len(w.positions) for w in windows]),
        line_padding=_row_padding([len(w.line_points) for w in windows]),
    )


def _row_padding(lengths: list[int]) -> Tensor:
    return torch.arange(max(lengths)) >= torch.tensor(lengths)[:, None]
