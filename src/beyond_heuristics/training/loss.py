"""Training loss."""

import torch
import torch.nn.functional as F
from torch import Tensor

from ..data import Targets
from ..model import PredicateLogits

POSITIVE_WEIGHT = 1.5
NEGATIVE_WEIGHT = 10.0
PREDICATE_WEIGHT = 2.0


def class_balanced_bce(logits: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    """Cross-entropy with separate means over positives and negatives.

    Events are rare; one common mean would be dominated by the negatives.
    """
    loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    positive, negative = valid & targets, valid & ~targets
    return POSITIVE_WEIGHT * _masked_mean(loss, positive) + NEGATIVE_WEIGHT * _masked_mean(
        loss, negative
    )


def predicate_loss(logits: PredicateLogits, targets: Targets) -> Tensor:
    """Sum over the eight predicates."""
    losses = [
        class_balanced_bce(values[..., index], labels[..., index], valid)
        for values, labels, valid in (
            (logits.agent, targets.agent, targets.agent_valid),
            (logits.pair, targets.pair, targets.pair_valid),
        )
        for index in range(values.shape[-1])
    ]
    return PREDICATE_WEIGHT * torch.stack(losses).sum()


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)
