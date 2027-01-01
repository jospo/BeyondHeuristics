import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from mine_scenarios import delete_results  # noqa: E402
from train import check_config  # noqa: E402


def test_training_continues_only_with_the_same_settings(tmp_path):
    file = tmp_path / "run" / "config.yaml"
    config = OmegaConf.create({"seed": 1, "learning_rate": 0.1, "workers": 8})
    check_config(config, file, resuming=False)
    check_config(OmegaConf.merge(config, {"workers": 2}), file, resuming=True)
    with pytest.raises(ValueError, match="other settings"):
        check_config(OmegaConf.merge(config, {"learning_rate": 0.2}), file, resuming=True)


def test_mining_removes_results_but_keeps_scores(tmp_path):
    for name in ("results/log/prompt.pkl", "scores/log.npz", "metrics.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    delete_results(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["scores"]
