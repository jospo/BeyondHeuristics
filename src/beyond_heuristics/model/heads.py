"""Classification head of one predicate."""

import torch
from torch import Tensor, nn

ADAPTER_RANK = 32


class PredicateHead(nn.Module):
    """Projection, low-rank residual adapter and classifier. Returns one logit per input vector."""

    def __init__(self, input_dim: int, dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ADAPTER_RANK, bias=False),
            nn.GELU(),
            nn.Linear(ADAPTER_RANK, dim, bias=False),
        )
        nn.init.zeros_(self.adapter[-1].weight)  # the adapter starts without effect
        self.adapter_gate = nn.Parameter(torch.tensor(0.1))
        self.classifier = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.projection(x)
        return self.classifier(x + self.adapter_gate * self.adapter(x)).squeeze(-1)
