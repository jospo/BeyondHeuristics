"""Lightning module for training."""

import pytorch_lightning as lightning
import torch
from torch import Tensor

from ..data import Targets, WindowBatch
from ..model import PredicateModel
from ..predicates import AGENT_PREDICATE_NAMES, PAIR_PREDICATE_NAMES
from .loss import predicate_loss

MIN_LEARNING_RATE = 1e-6
NO_WEIGHT_DECAY = ("agent_type", "line_type")

Batch = tuple[WindowBatch, Targets]


class PredicateTraining(lightning.LightningModule):
    def __init__(
        self, model: PredicateModel, epochs: int, learning_rate: float, weight_decay: float
    ) -> None:
        super().__init__()
        self.model = model
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scores: list[tuple[Tensor, ...]] = []

    def transfer_batch_to_device(
        self, batch: Batch, device: torch.device, dataloader_idx: int
    ) -> Batch:
        return tuple(part.to(device) for part in batch)

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        windows, targets = batch
        loss = predicate_loss(self.model(windows), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is {loss.item()} in step {self.global_step}")
        self.log("train/loss", loss, prog_bar=True, batch_size=len(windows.positions))
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        windows, targets = batch
        logits = self.model(windows)
        loss = predicate_loss(logits, targets)
        self.log("val/loss", loss, prog_bar=True, batch_size=len(windows.positions))
        self.scores.append(
            (
                logits.agent[targets.agent_valid].cpu(),
                targets.agent[targets.agent_valid].cpu(),
                logits.pair[targets.pair_valid].cpu(),
                targets.pair[targets.pair_valid].cpu(),
            )  # fmt: skip
        )

    def on_validation_epoch_end(self) -> None:
        agent_scores, agents, pair_scores, pairs = map(torch.cat, zip(*self.scores))
        self.scores.clear()
        for names, scores, labels in (
            (AGENT_PREDICATE_NAMES, agent_scores, agents),
            (PAIR_PREDICATE_NAMES, pair_scores, pairs),
        ):
            for index, name in enumerate(names):
                value = average_precision(scores[:, index], labels[:, index])
                self.log(f"val/average_precision/{name}", value)

    def configure_optimizers(self) -> dict:
        decayed, others = [], []
        for name, parameter in self.model.named_parameters():
            decays = parameter.ndim > 1 and not name.endswith(NO_WEIGHT_DECAY)
            (decayed if decays else others).append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": decayed, "weight_decay": self.weight_decay},
                {"params": others, "weight_decay": 0.0},
            ],
            lr=self.learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=MIN_LEARNING_RATE
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def average_precision(scores: Tensor, labels: Tensor) -> float:
    """Area under the precision-recall curve; NaN without positives."""
    if not labels.any():
        return float("nan")
    hits = labels[scores.argsort(descending=True)].double()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())
