"""Position of every agent relative to its lanes."""

import torch
from torch import Tensor

NUM_LANE_FEATURES = 8
MIN_LANE_WIDTH = 0.1
RATE_DT = 0.1  # scale of the offset rate; must match the checkpoints


def lane_features(
    positions: Tensor,
    padding: Tensor,
    line_points: Tensor,
    line_point_padding: Tensor,
    line_widths: Tensor,
    pivot_slot: int,
) -> Tensor:
    """Lateral position relative to two lines, for ``A`` agents over ``T`` slots.

    The first four features refer to the pivot line, which is the line nearest at `pivot_slot`,
    held fixed over the window. The last four refer to the line nearest at each slot. The four
    features are the offset in half lane widths, its rate, and the distances to the left and the
    right lane boundary.

    Args:
        positions: ``(A, T, 2)``.
        padding: ``(A, T)``, true where the agent is not observed.
        line_points: ``(L, P, 2)`` centerlines in the same frame.
        line_point_padding: ``(L, P)``, true for points outside the window.
        line_widths: ``(L,)`` metres.
        pivot_slot: slot that selects the pivot line.

    Returns:
        ``(A, T, 8)``, zero for unobserved slots.
    """
    if len(line_points) == 0:
        return positions.new_zeros(*positions.shape[:2], NUM_LANE_FEATURES)
    nearest, offset = _nearest_line(positions, line_points, line_point_padding)
    pivot = nearest[:, pivot_slot]
    pivot_offset = _offset_to_line(positions, line_points[pivot])
    pivot_width = line_widths[pivot, None].expand_as(pivot_offset)
    return torch.cat(
        [
            _boundary_features(pivot_offset, pivot_width, padding),
            _boundary_features(offset, line_widths[nearest], padding),
        ],
        dim=-1,
    )


def _project(points: Tensor, lines: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Project points ``(..., 1, 2)`` onto the segments of `lines` ``(..., P, 2)``.

    Returns the vector from the projection to the point, its squared length, and the segments.
    """
    start = lines[..., :-1, :]
    segment = lines[..., 1:, :] - start
    length_sq = (segment**2).sum(-1).clamp(min=1e-6)
    along = (((points - start) * segment).sum(-1) / length_sq).clamp(0.0, 1.0)
    difference = points - (start + along[..., None] * segment)
    return difference, (difference**2).sum(-1), segment


def _signed_offset(difference: Tensor, segment: Tensor) -> Tensor:
    """Offset to the side of the driving direction; positive to the left."""
    direction = segment / torch.norm(segment, dim=-1, keepdim=True).clamp(min=1e-6)
    return direction[..., 0] * difference[..., 1] - direction[..., 1] * difference[..., 0]


def _nearest_line(positions: Tensor, lines: Tensor, point_padding: Tensor) -> tuple[Tensor, Tensor]:
    """Index of the nearest line and signed offset to it, both ``(A, T)``."""
    difference, distance_sq, segment = _project(positions[:, :, None, None], lines)
    outside = point_padding[:, :-1] | point_padding[:, 1:]
    distance_sq = distance_sq.masked_fill(outside, float("inf"))
    best = distance_sq.flatten(2).argmin(-1)
    line, part = best // segment.shape[1], best % segment.shape[1]
    difference = difference.flatten(2, 3).gather(2, best[..., None, None].expand(-1, -1, 1, 2))
    return line, _signed_offset(difference[:, :, 0], segment[line, part])


def _offset_to_line(positions: Tensor, lines: Tensor) -> Tensor:
    """Signed offset ``(A, T)`` of every agent to its own line ``(A, P, 2)``.

    Points outside the window are at the origin and count as points of the line, as the
    checkpoints expect.
    """
    difference, distance_sq, segment = _project(positions[:, :, None], lines[:, None])
    best = distance_sq.argmin(-1)[..., None, None].expand(-1, -1, 1, 2)
    segment = segment.expand(-1, positions.shape[1], -1, -1)
    return _signed_offset(difference.gather(2, best)[:, :, 0], segment.gather(2, best)[:, :, 0])


def _boundary_features(offset: Tensor, width: Tensor, padding: Tensor) -> Tensor:
    offset = offset.masked_fill(padding, 0.0)
    half_width = 0.5 * width.clamp(min=MIN_LANE_WIDTH)
    rate = torch.zeros_like(offset)
    rate[:, 1:] = (offset[:, 1:] - offset[:, :-1]) / RATE_DT
    rate[:, 1:].masked_fill_(padding[:, 1:] | padding[:, :-1], 0.0)
    features = [offset / (half_width + 1e-6), rate, half_width - offset, half_width + offset]
    return torch.stack(features, dim=-1).masked_fill(padding[..., None], 0.0)
