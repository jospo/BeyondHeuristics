"""Events of one log: who does what, to whom, and when."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..files import write_complete

ON_ROAD = "on_road"


@dataclass(frozen=True)
class EventTable:
    """Timestamps in nanoseconds, by predicate name.

    ``agents[predicate][track]`` and ``pairs[predicate][(actor, reference)]``. Label tables also
    contain ``agents["on_road"]``, the timestamps at which a track is on a lane.
    """

    agents: dict[str, dict[str, set[int]]] = field(default_factory=dict)
    pairs: dict[str, dict[tuple[str, str], set[int]]] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        columns = ["predicate", "track", "reference", "timestamps_ns"]
        with write_complete(path) as file:
            pd.DataFrame(self._rows(), columns=columns).to_parquet(file, index=False)

    @classmethod
    def load(cls, path: Path) -> "EventTable":
        table = cls()
        for predicate, track, reference, times in pd.read_parquet(path).itertuples(index=False):
            if pd.isna(reference):
                table.agents.setdefault(predicate, {})[track] = set(times.tolist())
            else:
                table.pairs.setdefault(predicate, {})[track, reference] = set(times.tolist())
        return table

    def _rows(self) -> Iterator[tuple[str, str, str | None, list[int]]]:
        for predicate, events in self.agents.items():
            for track, times in events.items():
                yield predicate, track, None, sorted(times)
        for predicate, events in self.pairs.items():
            for (actor, reference), times in events.items():
                yield predicate, actor, reference, sorted(times)
