"""Transformer blocks: over the slots of one agent, and between agents and lines."""

import torch
from timm.layers import DropPath
from torch import Tensor, nn


class SelfAttentionBlock(nn.Module):
    """Pre-norm transformer block with stochastic depth."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor, padding: Tensor) -> Tensor:
        """x: ``(N, T, D)``; padding: ``(N, T)``, true for slots to ignore."""
        h = self.norm1(x)
        x = x + self.drop_path(self.attention(h, h, h, key_padding_mask=padding)[0])
        return x + self.drop_path(self.mlp(self.norm2(x)))


class RelativeAttentionBlock(nn.Module):
    """Attention whose keys and values depend on the pose of the key seen from the query."""

    GEOMETRY_DIM = 5

    def __init__(self, dim: int, heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm_query = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.geometry_key = nn.Sequential(
            nn.Linear(self.GEOMETRY_DIM, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.geometry_value = nn.Sequential(
            nn.Linear(self.GEOMETRY_DIM, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
        )

    def forward(
        self, x: Tensor, context: Tensor, pose: Tensor, context_pose: Tensor,
        padding: Tensor, context_padding: Tensor,
    ) -> Tensor:  # fmt: skip
        """x: ``(B, N, D)``, context: ``(B, K, D)``, poses: ``(B, N or K, 3)`` as x, y, heading."""
        b, n, dim = x.shape
        k = context.shape[1]
        split = (self.heads, dim // self.heads)
        geometry = relative_geometry(pose, context_pose)
        context = self.norm_context(context)

        query = self.query(self.norm_query(x)).view(b, n, 1, *split)
        key = self.key(context).view(b, 1, k, *split)
        key = key + self.geometry_key(geometry).view(b, n, k, *split)
        value = self.value(context).view(b, 1, k, *split)
        value = value + self.geometry_value(geometry).view(b, n, k, *split)

        weights = (query * key).sum(-1) * split[1] ** -0.5
        weights = weights.masked_fill(context_padding[:, None, :, None], float("-inf")).softmax(2)
        attended = (weights[..., None] * value).sum(2).reshape(b, n, dim)

        x = x + self.output(attended.masked_fill(padding[..., None], 0.0))
        x = x + self.mlp(self.norm_mlp(x))
        return x.masked_fill(padding[..., None], 0.0)


def relative_geometry(pose: Tensor, context_pose: Tensor) -> Tensor:
    """Offset, distance, direction and heading of every context element, ``(B, N, K, 5)``."""
    offset = context_pose[:, None, :, :2] - pose[:, :, None, :2]
    cos, sin = pose[..., 2].cos()[..., None], pose[..., 2].sin()[..., None]
    forward = cos * offset[..., 0] + sin * offset[..., 1]
    left = -sin * offset[..., 0] + cos * offset[..., 1]
    distance = torch.sqrt(forward * forward + left * left + 1e-8)
    turn = context_pose[:, None, :, 2] - pose[:, :, None, 2]
    turn = (turn + torch.pi) % (2 * torch.pi) - torch.pi
    return torch.stack([forward, left, distance, torch.atan2(left, forward), turn], dim=-1)
