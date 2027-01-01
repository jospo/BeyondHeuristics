"""Start weights from the public EMP-M checkpoint (Prutsch et al., IROS 2024)."""

from pathlib import Path

import torch

from ..model import PredicateModel

# our module: EMP module
_MODULES = {
    "slot_input.bias": "h_proj.bias",
    "agent_type": "actor_type_embed",
    "line_encoder.points": "lane_embed.first_conv",
    "line_encoder.line": "lane_embed.second_conv",
}
_BLOCK_MODULES = {
    "norm1": "norm1",
    "attention": "attn",
    "norm2": "norm2",
    "mlp.0": "mlp.fc1",
    "mlp.2": "mlp.fc2",
}


def load_emp_weights(model: PredicateModel, path: Path) -> None:
    """Copy the agent-history and lane encoder; everything else keeps its random start values.

    Raises an error if a tensor is missing or has another shape.
    """
    emp = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    modules = dict(_MODULES)
    for index in range(len(model.encoder.history)):
        for ours, theirs in _BLOCK_MODULES.items():
            modules[f"history.{index}.{ours}"] = f"h_embed.{index}.{theirs}"

    encoder = model.encoder.state_dict()
    for ours, theirs in modules.items():
        names = [name for name in encoder if name == ours or name.startswith(f"{ours}.")]
        if not names:
            raise KeyError(f"the model has no tensor {ours}")
        for name in names:
            source = f"net.{theirs}{name[len(ours) :]}"
            if emp[source].shape != encoder[name].shape:
                raise ValueError(f"{source}: {emp[source].shape} does not fit {name}")
            encoder[name] = emp[source]
    model.encoder.load_state_dict(encoder)
