"""Checkpoint files: weights together with everything needed to use them."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from ..data import window
from ..predicates import AGENT_PREDICATE_NAMES, PAIR_PREDICATE_NAMES, Family
from .predicate_model import ModelConfig, PredicateModel

FORMAT_VERSION = 2


@dataclass(frozen=True)
class Checkpoint:
    model: PredicateModel
    thresholds: dict[Family, float]  # scenario mining
    label_parameters: dict[str, dict]  # settings of the labels it was trained with
    fingerprint: str  # hash of the weights


def save_checkpoint(
    path: Path,
    model: PredicateModel,
    thresholds: dict[Family, float],
    label_parameters: dict[str, dict],
) -> None:
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "model_config": asdict(model.config),
            "input_layout": _input_layout(),
            "thresholds": {Family(family).value: float(t) for family, t in thresholds.items()},
            "label_parameters": label_parameters,
            "weights": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        },
        path,
    )


def load_checkpoint(path: Path) -> Checkpoint:
    """Load a checkpoint; raises an error if it does not fit this version of the code."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: not a checkpoint of format {FORMAT_VERSION}")
    if data["input_layout"] != _input_layout():
        raise ValueError(
            f"{path}: trained with input {data['input_layout']}, not {_input_layout()}"
        )
    model = PredicateModel(ModelConfig(**data["model_config"]))
    model.load_state_dict(data["weights"])
    thresholds = {Family(name): value for name, value in data["thresholds"].items()}
    if set(thresholds) != set(Family):
        raise ValueError(f"{path}: thresholds missing for {set(Family) - set(thresholds)}")
    return Checkpoint(
        model.eval(), thresholds, data["label_parameters"], _fingerprint(data["weights"])
    )


def _input_layout() -> dict:
    return {
        "past_slots": window.PAST_SLOTS,
        "future_slots": window.FUTURE_SLOTS,
        "steps_per_slot": window.STEPS_PER_SLOT,
        "radius_m": window.RADIUS_M,
        "pivot_slot": window.PIVOT_SLOT,
        "agent_predicates": list(AGENT_PREDICATE_NAMES),
        "pair_predicates": list(PAIR_PREDICATE_NAMES),
    }


def _fingerprint(weights: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode())
        digest.update(weights[name].numpy().tobytes())
    return digest.hexdigest()
