"""The complete model: scene encoder and one head per predicate."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..data.batch import WindowBatch
from ..predicates import AGENT_PREDICATE_NAMES, PAIR_PREDICATE_NAMES
from .encoder import SceneEncoder
from .heads import PredicateHead


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 128
    heads: int = 8
    mlp_ratio: int = 4
    history_layers: int = 4
    scene_layers: int = 3
    drop_path: float = 0.2


@dataclass(frozen=True)
class PredicateLogits:
    """Last dimension in the order of `AGENT_PREDICATES` and `PAIR_PREDICATES`."""

    agent: Tensor  # (B, A, 4)
    pair: Tensor  # (B, A, A, 4), second dimension: actor, third: reference agent


class PredicateModel(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.encoder = SceneEncoder(
            config.dim, config.heads, config.mlp_ratio, config.history_layers,
            config.scene_layers, config.drop_path,
        )  # fmt: skip
        dim = config.dim
        self.agent_heads = nn.ModuleDict(
            {name: PredicateHead(dim, dim) for name in AGENT_PREDICATE_NAMES}
        )
        self.pair_heads = nn.ModuleDict(
            {name: PredicateHead(4 * dim, dim) for name in PAIR_PREDICATE_NAMES}
        )

    def forward(self, batch: WindowBatch) -> PredicateLogits:
        agents = self.encoder(batch)
        count = agents.shape[1]
        actor = agents[:, :, None].expand(-1, -1, count, -1)
        reference = agents[:, None].expand(-1, count, -1, -1)
        pairs = torch.cat([actor, reference, actor - reference, actor * reference], dim=-1)
        return PredicateLogits(
            agent=torch.stack([head(agents) for head in self.agent_heads.values()], dim=-1),
            pair=torch.stack([head(pairs) for head in self.pair_heads.values()], dim=-1),
        )
