"""Random training windows, most of them centred on an event."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..labels.event_table import EventTable
from ..predicates import AGENT_PREDICATES, PAIR_PREDICATES, Family
from ..scene import load_scene
from .batch import WindowBatch, collate_windows
from .log_windows import LogWindows, default_anchor
from .noise import TrackerNoise
from .targets import Targets, build_targets, collate_targets, observed_steps
from .window import Window, build_window

EVENT_PROBABILITY = 0.8
FAMILY_WEIGHTS = {
    Family.TURNING: 0.25,
    Family.LANE_CHANGE: 1.0,
    Family.CROSSING: 0.25,
    Family.PASSING: 0.25,
}

Sample = tuple[Window, Targets]


class TrainingWindows(Dataset):
    """`length` random windows from the logs of a label folder.

    A log is drawn first. With `EVENT_PROBABILITY`, the window is centred on an agent during one of
    its events, otherwise on a random step.
    """

    def __init__(
        self, tracks_dir: Path, sensor_dir: Path, labels_dir: Path, length: int,
        noise: TrackerNoise | None = None,
    ) -> None:  # fmt: skip
        self.tracks_dir, self.sensor_dir = Path(tracks_dir), Path(sensor_dir)
        self.label_files = sorted(Path(labels_dir).glob("*.parquet"))
        if not self.label_files:
            raise FileNotFoundError(f"no labels in {labels_dir}")
        self.length = length
        self.noise = noise

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        rng = np.random.default_rng(torch.randint(2**63 - 1, (1,)).item())
        file = self.label_files[rng.integers(len(self.label_files))]
        labels = EventTable.load(file)
        scene = load_scene(self.tracks_dir, self.sensor_dir, file.stem)
        tracks = scene.tracks

        event = draw_event(labels, rng) if rng.random() < EVENT_PROBABILITY else None
        if event is not None:
            track, time = event
            step = int(np.flatnonzero(tracks.timestamps_ns == time)[0])
            anchor = tracks.ids.index(track)
        else:
            step = int(rng.choice(observed_steps(tracks)))
            anchor = default_anchor(tracks, step)
        window = build_window(scene, step, anchor, self.noise, rng)
        return window, build_targets(window, tracks, step, labels)


class ValidationWindows(Dataset):
    """One window without noise every 0.5 s of the first `num_logs` logs."""

    def __init__(self, tracks_dir: Path, sensor_dir: Path, labels_dir: Path, num_logs: int) -> None:
        files = sorted(Path(labels_dir).glob("*.parquet"))[:num_logs]
        if not files:
            raise FileNotFoundError(f"no labels in {labels_dir}")
        self.labels = [EventTable.load(file) for file in files]
        self.logs = [LogWindows(load_scene(tracks_dir, sensor_dir, file.stem)) for file in files]
        self.items = [
            (log, i) for log, windows in enumerate(self.logs) for i in range(len(windows))
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Sample:
        log, item = self.items[index]
        windows, window = self.logs[log], self.logs[log][item]
        step = int(windows.steps[item])
        return window, build_targets(window, windows.scene.tracks, step, self.labels[log])


def collate_samples(samples: list[Sample]) -> tuple[WindowBatch, Targets]:
    windows, targets = zip(*samples)
    return collate_windows(list(windows)), collate_targets(list(targets))


def draw_event(labels: EventTable, rng: np.random.Generator) -> tuple[str, int] | None:
    """An agent and a timestamp during one of its events; for pairs, the agent is the actor.

    Predicates are drawn by family weight, then events by their length. None without any event.
    """
    choices = []
    for predicate in AGENT_PREDICATES:
        events = labels.agents.get(predicate.name, {})
        choices.append((predicate, [(track, times) for track, times in events.items()]))
    for predicate in PAIR_PREDICATES:
        events = labels.pairs.get(predicate.name, {})
        choices.append((predicate, [(actor, times) for (actor, _), times in events.items()]))
    choices = [(predicate, events) for predicate, events in choices if events]
    if not choices:
        return None
    weights = np.array([FAMILY_WEIGHTS[predicate.family] for predicate, _ in choices])
    _, events = choices[rng.choice(len(choices), p=weights / weights.sum())]
    lengths = np.array([len(times) for _, times in events], dtype=float)
    track, times = events[rng.choice(len(events), p=lengths / lengths.sum())]
    return track, int(rng.choice(sorted(times)))
