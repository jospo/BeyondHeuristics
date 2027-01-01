"""Scores of all predicates for one log."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..files import write_complete


@dataclass(frozen=True)
class StepScores:
    """Scores at one step for the ``n`` agents of its window."""

    step: int
    agents: np.ndarray  # (n,) index into PredicateScores.ids
    agent_scores: np.ndarray  # (n, 4) in the order of AGENT_PREDICATES
    pair_scores: np.ndarray  # (n, n, 4) actor, reference, in the order of PAIR_PREDICATES


@dataclass(frozen=True)
class PredicateScores:
    log_id: str
    ids: tuple[str, ...]
    timestamps_ns: np.ndarray  # (T,) timestamp of every step
    steps: list[StepScores]
    model_fingerprint: str
    tracks_fingerprint: str

    def save(self, path: Path) -> None:
        """Write a compressed ``.npz`` file; pair scores are stored for visible agents only."""
        with write_complete(path) as file:
            np.savez_compressed(
                file,
                log_id=self.log_id,
                ids=np.array(self.ids),
                timestamps_ns=self.timestamps_ns,
                step=np.array([s.step for s in self.steps]),
                count=np.array([len(s.agents) for s in self.steps]),
                agents=np.concatenate([s.agents for s in self.steps]),
                agent_scores=np.concatenate([s.agent_scores for s in self.steps]),
                pair_scores=np.concatenate([s.pair_scores.reshape(-1, 4) for s in self.steps]),
                model_fingerprint=self.model_fingerprint,
                tracks_fingerprint=self.tracks_fingerprint,
            )

    @classmethod
    def load(cls, path: Path, model_fingerprint: str, tracks_fingerprint: str) -> "PredicateScores":
        """Read scores; raises an error if they belong to another checkpoint or other tracks."""
        with np.load(path) as file:
            data = {name: file[name] for name in file.files}
        for name, expected in (
            ("model_fingerprint", model_fingerprint),
            ("tracks_fingerprint", tracks_fingerprint),
        ):
            if str(data[name]) != expected:
                raise ValueError(f"{path}: {name} does not match, delete the file to recompute it")
        count = data["count"]
        agent_ends, pair_ends = np.cumsum(count)[:-1], np.cumsum(count**2)[:-1]
        steps = [
            StepScores(int(step), agents, agent_scores, pairs.reshape(len(agents), len(agents), 4))
            for step, agents, agent_scores, pairs in zip(
                data["step"],
                np.split(data["agents"], agent_ends),
                np.split(data["agent_scores"], agent_ends),
                np.split(data["pair_scores"], pair_ends),
            )
        ]
        return cls(
            str(data["log_id"]), tuple(data["ids"].tolist()), data["timestamps_ns"], steps,
            model_fingerprint, tracks_fingerprint,
        )  # fmt: skip
