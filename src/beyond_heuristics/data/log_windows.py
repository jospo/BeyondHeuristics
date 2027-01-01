"""All windows of one log, for inference."""

import numpy as np
from torch.utils.data import Dataset

from ..scene import Scene, Tracks
from .window import STEPS_PER_SLOT, Window, build_window


class LogWindows(Dataset):
    """One window every 0.5 s.

    A window contains all agents within its radius, so one window per step is enough. It is
    anchored at the first track (tracks are sorted by id) while that track is visible, and at the
    ego vehicle otherwise.
    """

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        frames = np.flatnonzero(scene.tracks.observed.any(axis=0))
        self.steps = frames[frames % STEPS_PER_SLOT == 0]

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, index: int) -> Window:
        step = int(self.steps[index])
        return build_window(self.scene, step, default_anchor(self.scene.tracks, step))


def default_anchor(tracks: Tracks, step: int) -> int:
    """The first track if it is visible, otherwise the ego vehicle."""
    return 0 if tracks.observed[0, step] else tracks.ego_index
