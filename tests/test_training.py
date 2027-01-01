import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from beyond_heuristics.data import build_targets, build_window, collate_samples
from beyond_heuristics.data.sampling import draw_event
from beyond_heuristics.labels import ON_ROAD, EventTable
from beyond_heuristics.model import PredicateLogits, PredicateModel
from beyond_heuristics.training import class_balanced_bce, load_emp_weights, predicate_loss
from beyond_heuristics.training.module import average_precision


@pytest.fixture
def sample(scene):
    tracks, step = scene.tracks, 50
    window = build_window(scene, step, tracks.ego_index)
    time = int(tracks.timestamps_ns[step])
    first, second = (tracks.ids[i] for i in window.agent_index[:2].tolist())
    labels = EventTable(
        {ON_ROAD: {first: {time}}, "turning_left": {first: {time}, second: {time}}},
        {"passing_right": {(second, first): {time}}},
    )
    return window, build_targets(window, tracks, step, labels)


def test_targets_follow_the_window_order(sample):
    _, targets = sample
    assert targets.agent[0].tolist() == [True, False, False, False]
    assert targets.pair[1, 0].tolist() == [False, False, False, True]
    assert targets.pair.sum() == 1


def test_only_agents_on_the_road_and_real_pairs_are_valid(sample):
    _, targets = sample
    assert targets.agent_valid.tolist() == [True] + [False] * (len(targets.agent_valid) - 1)
    assert not targets.pair_valid.diagonal().any()


def test_added_rows_of_a_batch_are_not_valid(sample):
    window, targets = sample
    _, batch = collate_samples([sample, sample])
    assert batch.agent.shape == (2, *targets.agent.shape)
    assert batch.agent_valid.sum() == 2 * targets.agent_valid.sum()


def test_loss_does_not_depend_on_the_number_of_negatives():
    few = class_balanced_bce(
        torch.tensor([2.0, -1.0]), torch.tensor([True, False]), torch.ones(2, dtype=torch.bool)
    )
    many = class_balanced_bce(
        torch.tensor([2.0] + [-1.0] * 50), torch.tensor([True] + [False] * 50),
        torch.ones(51, dtype=torch.bool),
    )  # fmt: skip
    assert few == pytest.approx(many.item())


def test_loss_ignores_invalid_entries(sample):
    _, targets = sample
    _, batch = collate_samples([sample])
    count = len(targets.agent)
    logits = PredicateLogits(torch.zeros(1, count, 4), torch.zeros(1, count, count, 4))
    before = predicate_loss(logits, batch)
    logits.agent[0, 1:] = 100.0
    assert predicate_loss(logits, batch) == before


def test_events_are_drawn_by_weight():
    labels = EventTable({"lane_change_left": {"a": {1}}, "turning_left": {"b": {2}}}, {})
    rng = np.random.default_rng(0)
    draws = [draw_event(labels, rng)[0] for _ in range(2000)]
    assert draws.count("a") / len(draws) == pytest.approx(0.8, abs=0.03)
    assert draw_event(EventTable(), rng) is None


def test_average_precision():
    labels = torch.tensor([True, False, True])
    assert average_precision(torch.tensor([0.9, 0.5, 0.7]), labels) == 1.0
    assert average_precision(torch.tensor([0.9, 0.8, 0.7]), labels) == pytest.approx(5 / 6)


def test_missing_start_weights_are_an_error(tmp_path: Path):
    torch.save({"state_dict": {}}, tmp_path / "emp.ckpt")
    with pytest.raises(KeyError):
        load_emp_weights(PredicateModel(), tmp_path / "emp.ckpt")


def test_training_does_not_need_refav():
    code = "import sys, beyond_heuristics.training as t; assert 'refAV' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
