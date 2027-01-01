import dataclasses

import numpy as np
import pytest
import torch

from beyond_heuristics.data import build_window, collate_windows
from beyond_heuristics.inference import PredicateScores, score_log
from beyond_heuristics.labels import label_parameters
from beyond_heuristics.model import (
    Checkpoint, ModelConfig, PredicateModel, load_checkpoint, save_checkpoint,
)  # fmt: skip
from beyond_heuristics.predicates import Family

SMALL = ModelConfig(dim=16, heads=2, history_layers=1, scene_layers=1)
THRESHOLDS = {family: 0.5 for family in Family}


@pytest.fixture
def model() -> PredicateModel:
    torch.manual_seed(0)
    return PredicateModel(SMALL).eval()


@torch.no_grad()
def test_padding_does_not_change_the_scores(scene, model):
    window = build_window(scene, 70, 1)
    alone = model(collate_windows([window]))
    larger = dataclasses.replace(
        window, **{
            name: torch.cat([getattr(window, name)] * 2)
            for name in ("agent_index", "agent_types", "positions", "headings", "speed_change",
                         "lane_features", "padding", "line_points", "line_point_padding",
                         "line_centers", "line_headings", "line_types")
        },
    )  # fmt: skip
    padded = model(collate_windows([window, larger]))
    torch.testing.assert_close(padded.agent[:1, :3], alone.agent, atol=1e-5, rtol=0)
    torch.testing.assert_close(padded.pair[:1, :3, :3], alone.pair, atol=1e-5, rtol=0)


@torch.no_grad()
def test_order_of_agents_does_not_change_the_scores(scene, model):
    window, order = build_window(scene, 70, 1), torch.tensor([2, 0, 1])
    names = ("agent_index", "agent_types", "positions", "headings", "speed_change",
             "lane_features", "padding")  # fmt: skip
    shuffled = dataclasses.replace(window, **{n: getattr(window, n)[order] for n in names})
    expected, logits = model(collate_windows([window])), model(collate_windows([shuffled]))
    torch.testing.assert_close(logits.agent, expected.agent[:, order], atol=1e-5, rtol=0)
    torch.testing.assert_close(logits.pair, expected.pair[:, order][:, :, order], atol=1e-5, rtol=0)


@torch.no_grad()
def test_adapters_of_a_new_model_have_no_effect(model):
    x = torch.randn(3, SMALL.dim)
    for head in model.agent_heads.values():
        torch.testing.assert_close(head.adapter(x), torch.zeros(3, SMALL.dim))


def test_checkpoint_round_trip(tmp_path, model):
    save_checkpoint(tmp_path / "model.pt", model, THRESHOLDS, label_parameters())
    loaded = load_checkpoint(tmp_path / "model.pt")
    assert loaded.thresholds == THRESHOLDS
    assert loaded.label_parameters == label_parameters()
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name], tensor)


def test_checkpoint_with_missing_weight_or_other_input_is_rejected(tmp_path, model):
    save_checkpoint(tmp_path / "model.pt", model, THRESHOLDS, label_parameters())
    data = torch.load(tmp_path / "model.pt", weights_only=True)
    weights = dict(list(data["weights"].items())[1:])
    torch.save(data | {"weights": weights}, tmp_path / "missing.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(tmp_path / "missing.pt")
    layout = data["input_layout"] | {"future_slots": 0}
    torch.save(data | {"input_layout": layout}, tmp_path / "layout.pt")
    with pytest.raises(ValueError, match="trained with input"):
        load_checkpoint(tmp_path / "layout.pt")


def test_scores_of_a_log_can_be_saved_and_loaded(tmp_path, scene, model):
    checkpoint = Checkpoint(model, THRESHOLDS, {}, "model")
    scores = score_log(checkpoint, scene, batch_size=8)
    assert [s.step for s in scores.steps] == list(range(0, 151, 5))
    assert scores.steps[0].pair_scores.shape == (3, 3, 4)
    scores.save(tmp_path / "scores.npz")
    loaded = PredicateScores.load(tmp_path / "scores.npz", "model", scene.tracks.fingerprint())
    for expected, actual in zip(scores.steps, loaded.steps, strict=True):
        np.testing.assert_array_equal(actual.agents, expected.agents)
        np.testing.assert_array_equal(actual.agent_scores, expected.agent_scores)
        np.testing.assert_array_equal(actual.pair_scores, expected.pair_scores)
    with pytest.raises(ValueError, match="model_fingerprint"):
        PredicateScores.load(tmp_path / "scores.npz", "other", scene.tracks.fingerprint())
