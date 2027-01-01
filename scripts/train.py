"""Train a model.

Example:
    python scripts/train.py --config-name ours seed=2333

An interrupted run continues from its last checkpoint, which is saved every two epochs. The new
checkpoint `model.pt` contains the default thresholds below; `select_thresholds.py` replaces them by
those of this model.
"""

from pathlib import Path

import hydra
import pytorch_lightning as lightning
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from beyond_heuristics.data import (
    TrackerNoise, TrainingWindows, ValidationWindows, collate_samples,
)  # fmt: skip
from beyond_heuristics.labels import check_label_parameters, label_parameters
from beyond_heuristics.model import PredicateModel, save_checkpoint
from beyond_heuristics.predicates import Family
from beyond_heuristics.training import PredicateTraining, load_emp_weights

GRADIENT_CLIP_NORM = 3.0
VALIDATION_INTERVAL_EPOCHS = 2
DEFAULT_THRESHOLDS = {
    Family.TURNING: 0.75,
    Family.LANE_CHANGE: 0.75,
    Family.CROSSING: 0.7,
    Family.PASSING: 0.7,
}


@hydra.main(version_base=None, config_path="../configs", config_name="ours")
def main(config: DictConfig) -> None:
    output = Path(config.output)
    resume = output / "last_epoch.ckpt"
    check_config(config, output / "config.yaml", resuming=resume.exists())
    lightning.seed_everything(config.seed + finished_epochs(resume))
    for split in ("train", "val"):
        check_label_parameters(Path(config.labels_dir) / split)
    model = PredicateModel()
    load_emp_weights(model, Path(config.emp_checkpoint))
    training = PredicateTraining(model, config.epochs, config.learning_rate, config.weight_decay)
    trainer = lightning.Trainer(
        max_epochs=config.epochs,
        accelerator="auto",
        devices=1,
        gradient_clip_val=GRADIENT_CLIP_NORM,
        check_val_every_n_epoch=VALIDATION_INTERVAL_EPOCHS,
        logger=TensorBoardLogger(output, name="", version="logs"),
        callbacks=[ModelCheckpoint(output, filename="last_epoch", enable_version_counter=False)],
    )
    train_loader, validation_loader = make_loaders(config)
    trainer.fit(
        training, train_loader, validation_loader, ckpt_path=resume if resume.exists() else None
    )
    save_checkpoint(output / "model.pt", model, DEFAULT_THRESHOLDS, label_parameters())


def check_config(config: DictConfig, file: Path, resuming: bool) -> None:
    """Save the settings of a new run; a run continues only with the settings it started with."""
    settings = OmegaConf.to_container(config, resolve=True)
    settings.pop("workers")
    if resuming:
        if not file.exists() or OmegaConf.to_container(OmegaConf.load(file)) != settings:
            raise ValueError(f"{file.parent} has a run with other settings; choose a new output")
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(settings, file)


def finished_epochs(checkpoint: Path) -> int:
    """Added to the seed, so that a continued run does not draw the same windows again."""
    if not checkpoint.exists():
        return 0
    return torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] + 1


def make_loaders(config: DictConfig) -> tuple[DataLoader, DataLoader]:
    def folders(split: str) -> list[Path]:
        roots = (config.tracks_dir, config.sensor_root, config.labels_dir)
        return [Path(root) / split for root in roots]

    noise = TrackerNoise(**config.noise) if config.noise else None
    windows = TrainingWindows(*folders("train"), config.samples_per_epoch, noise)
    validation = ValidationWindows(*folders("val"), config.validation_logs)
    shared = dict(
        batch_size=config.batch_size, num_workers=config.workers, collate_fn=collate_samples,
        pin_memory=False, persistent_workers=config.workers > 0,
    )  # fmt: skip
    return DataLoader(windows, drop_last=True, **shared), DataLoader(validation, **shared)


if __name__ == "__main__":
    main()
