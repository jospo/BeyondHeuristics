"""Agent tracks of one log on a regular 10 Hz step grid."""

import hashlib
from dataclasses import dataclass

import numpy as np

STEP_S = 0.1
NO_FRAME = -1


@dataclass(frozen=True)
class Tracks:
    """``A`` agents, sorted by id, over ``T`` steps. Positions are in the city frame.

    Steps count frames of 0.1 s. A 2 Hz input fills the steps 0, 5, 10, ...; steps without a
    frame have the timestamp ``NO_FRAME``. Values are zero wherever ``observed`` is false.
    """

    ids: tuple[str, ...]
    categories: tuple[str, ...]
    ego_index: int
    timestamps_ns: np.ndarray  # (T,) int64
    observed: np.ndarray  # (A, T) bool
    position: np.ndarray  # (A, T, 2) metres
    velocity: np.ndarray  # (A, T, 2) metres per second
    heading: np.ndarray  # (A, T) radians

    @property
    def num_steps(self) -> int:
        return len(self.timestamps_ns)

    def visible_at(self, step: int) -> np.ndarray:
        """Indices of the agents observed at a step."""
        return np.flatnonzero(self.observed[:, step])

    def timestamps_by_track(self) -> dict[str, np.ndarray]:
        """Timestamps at which each track is observed."""
        return {name: self.timestamps_ns[seen] for name, seen in zip(self.ids, self.observed)}

    def fingerprint(self) -> str:
        """Hash of the content, used to recognise results computed from other tracks."""
        digest = hashlib.sha256("|".join(self.ids + self.categories).encode())
        for array in (self.timestamps_ns, self.observed, self.position, self.heading):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()
