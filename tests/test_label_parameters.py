"""Labels with other settings must never be used by accident."""

import dataclasses
import json

import pytest

from beyond_heuristics.labels import (
    EventTable, check_label_parameters, label_parameters, parameters, save_label_parameters,
)  # fmt: skip
from beyond_heuristics.predicates import Family


def test_parameters_are_saved_once_and_accepted_again(tmp_path):
    save_label_parameters(tmp_path)
    save_label_parameters(tmp_path)
    check_label_parameters(tmp_path)
    assert json.loads((tmp_path / "parameters.json").read_text()) == label_parameters()


def test_labels_with_another_reach_are_rejected(tmp_path, monkeypatch):
    save_label_parameters(tmp_path)
    rule = dataclasses.replace(parameters.LABEL_RULES[Family.CROSSING], reach_m=15.0)
    monkeypatch.setitem(parameters.LABEL_RULES, Family.CROSSING, rule)
    for use in (check_label_parameters, save_label_parameters):
        with pytest.raises(ValueError, match="crossing_front, crossing_behind;"):
            use(tmp_path)


def test_labels_without_parameters_are_rejected(tmp_path):
    EventTable().save(tmp_path / "log.parquet")
    for use in (check_label_parameters, save_label_parameters):
        with pytest.raises(FileNotFoundError, match="is missing"):
            use(tmp_path)
