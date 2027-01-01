"""Scene encoder: one vector per agent from its history, the lanes and the other agents."""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..data.batch import WindowBatch
from ..data.lane_features import NUM_LANE_FEATURES
from ..data.window import CURRENT_SLOT
from ..scene.categories import AgentType
from ..scene.road_map import LineType
from .attention import RelativeAttentionBlock, SelfAttentionBlock

SLOT_FEATURES = 5 + NUM_LANE_FEATURES  # 2D step, speed change, lane features, observed, slot


class LineEncoder(nn.Module):
    """PointNet-style encoder of a polyline."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.points = nn.Sequential(
            nn.Conv1d(3, 128, 1), nn.BatchNorm1d(128), nn.ReLU(), nn.Conv1d(128, 256, 1)
        )
        self.line = nn.Sequential(
            nn.Conv1d(512, 256, 1), nn.BatchNorm1d(256), nn.ReLU(), nn.Conv1d(256, dim, 1)
        )

    def forward(self, points: Tensor, padding: Tensor) -> Tensor:
        """points: ``(N, P, 2)`` relative to the line center; padding: ``(N, P)``."""
        points = points.masked_fill(padding[..., None], 0.0)
        points = torch.cat([points, (~padding)[..., None].float()], dim=-1)
        features = self.points(points.transpose(1, 2))
        summary = features.amax(2, keepdim=True).expand_as(features)
        return self.line(torch.cat([summary, features], dim=1)).amax(2)


class SceneEncoder(nn.Module):
    def __init__(
        self, dim: int, heads: int, mlp_ratio: int, history_layers: int, scene_layers: int,
        drop_path: float,
    ) -> None:  # fmt: skip
        super().__init__()
        self.slot_input = nn.Linear(SLOT_FEATURES, dim)
        rates = torch.linspace(0, drop_path, history_layers).tolist()
        self.history = nn.ModuleList(
            SelfAttentionBlock(dim, heads, mlp_ratio, rate) for rate in rates
        )
        self.history_norm = nn.LayerNorm(dim)
        self.agent_type = nn.Parameter(torch.randn(len(AgentType), dim) * 0.02)
        self.agent_bias = nn.Parameter(torch.zeros(dim))
        self.line_encoder = LineEncoder(dim)
        self.line_type = nn.Parameter(torch.randn(len(LineType), dim) * 0.02)
        self.line_attention = RelativeAttentionBlock(dim, heads, mlp_ratio)
        self.agent_attention = nn.ModuleList(
            RelativeAttentionBlock(dim, heads, mlp_ratio) for _ in range(scene_layers)
        )
        self.agent_norm = nn.LayerNorm(dim)
        self.apply(_init_linear)

    def forward(self, batch: WindowBatch) -> Tensor:
        """Agent vectors ``(B, A, D)``."""
        agents = self._encode_agents(batch)
        lines, line_pose = self._encode_lines(batch)
        center, heading = batch.positions[:, :, CURRENT_SLOT], batch.headings[:, :, CURRENT_SLOT]
        agent_pose = torch.cat([center, heading[..., None]], dim=-1)
        context_pose = torch.cat([agent_pose, line_pose], dim=1)
        context_padding = torch.cat([batch.agent_padding, batch.line_padding], dim=1)
        for block in self.agent_attention:
            context = torch.cat([agents, lines], dim=1)
            inputs = (
                agents, context, agent_pose, context_pose, batch.agent_padding, context_padding
            )  # fmt: skip
            # Crowded scenes need too much memory for 24 GB cards if all activations are kept.
            if torch.is_grad_enabled():
                agents = checkpoint(block, *inputs, use_reentrant=False)
            else:
                agents = block(*inputs)
        return self.agent_norm(agents)

    def _encode_agents(self, batch: WindowBatch) -> Tensor:
        present = ~batch.agent_padding
        padding = batch.padding[present]
        x = self.slot_input(_slot_features(batch)[present])
        for block in self.history:
            x = block(x, padding)
        x = self.history_norm(x.masked_fill(padding[..., None], float("-inf")).amax(1))
        agents = x.new_zeros(*present.shape, x.shape[-1])
        agents[present] = x
        return agents + self.agent_type[batch.agent_types] + self.agent_bias

    def _encode_lines(self, batch: WindowBatch) -> tuple[Tensor, Tensor]:
        points = batch.line_points - batch.line_centers[:, :, None]
        lines = self.line_encoder(points.flatten(0, 1), batch.line_point_padding.flatten(0, 1))
        lines = lines.unflatten(0, points.shape[:2]) + self.line_type[batch.line_types]
        pose = torch.cat([batch.line_centers, batch.line_headings[..., None]], dim=-1)
        padding = batch.line_padding
        return self.line_attention(lines, lines, pose, pose, padding, padding), pose


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


def _slot_features(batch: WindowBatch) -> Tensor:
    """Features per agent and slot, ``(B, A, T, 13)``, in the frame of each agent's current pose."""
    heading = batch.headings[:, :, CURRENT_SLOT]
    cos, sin = heading.cos()[..., None], heading.sin()[..., None]
    x, y = (batch.positions - batch.positions[:, :, CURRENT_SLOT, None]).unbind(-1)
    local = torch.stack([x * cos + y * sin, -x * sin + y * cos], dim=-1)

    step = torch.zeros_like(local)
    gap = batch.padding[:, :, 1:] | batch.padding[:, :, :-1]
    step[:, :, 1:] = (local[:, :, 1:] - local[:, :, :-1]).masked_fill(gap[..., None], 0.0)
    slot = torch.arange(local.shape[2], device=local.device).expand(local.shape[:3])
    return torch.cat(
        [
            step,
            batch.speed_change[..., None],
            batch.lane_features,
            (~batch.padding)[..., None].float(),
            slot[..., None].float(),
        ],
        dim=-1,
    )
