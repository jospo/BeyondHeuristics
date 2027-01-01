"""The mining methods. All answer the same three questions with the signatures of RefAV."""

from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import refAV.atomic_functions as refav
from refAV.utils import get_scenario_timestamps, to_scenario_dict

from ..inference import PredicateScores
from ..labels import EventTable
from ..predicates import AGENT_PREDICATES, PAIR_PREDICATES, Family, Predicate
from .events import extend, map_leaves, restrict, split_runs
from .filters import CrossingQuery, keep_road_users, matching_runs
from .rules import RULES


class Detector(Protocol):
    """Returns ``{track: timestamps}`` or ``{track: {related track: timestamps}}``."""

    def turning(
        self, track_candidates: dict, log_dir: Path, direction: str | None = None
    ) -> dict: ...

    def changing_lanes(
        self, track_candidates: dict, log_dir: Path, direction: str | None = None
    ) -> dict: ...

    def being_crossed_by(
        self,
        track_candidates: dict,
        related_candidates: dict,
        log_dir: Path,
        direction: Literal["forward", "backward", "left", "right"] = "forward",
        in_direction: Literal["clockwise", "counterclockwise", "either"] = "either",
        forward_thresh: float = 10,
        lateral_thresh: float = 5,
    ) -> dict: ...


class RefAVDetector:
    """The heuristics of RefAV; turns and lane changes only of road users on the road."""

    being_crossed_by = staticmethod(refav.being_crossed_by)

    def turning(self, track_candidates: dict, log_dir: Path, direction: str | None = None) -> dict:
        events = refav.turning(track_candidates, log_dir, direction=direction)
        return keep_road_users(events, log_dir, RULES[Family.TURNING].surface)

    def changing_lanes(
        self, track_candidates: dict, log_dir: Path, direction: str | None = None
    ) -> dict:
        events = refav.changing_lanes(track_candidates, log_dir, direction=direction)
        return keep_road_users(events, log_dir, RULES[Family.LANE_CHANGE].surface)


class EventDetector:
    """Answers from an event table: the events of our model, or our labels ("teacher").

    Events are restricted to the candidates, checked against the arguments of the call, limited to
    road users on the right surface and finally extended (see `rules`).

    With `refav_conventions` the result is built like those of RefAV: tracks keep the order of the
    candidates, and a crossed track keeps the related objects it already had. Without it, left comes
    before right and only the crossing actors are related. The order decides which object RefAV
    calls the nearest when boxes overlap. The teacher uses these conventions, the model does not.
    """

    def __init__(
        self,
        events: EventTable,
        track_timestamps: dict[str, np.ndarray],
        refav_conventions: bool = False,
    ) -> None:
        self.events = events
        self.track_timestamps = track_timestamps
        self.refav_conventions = refav_conventions

    def turning(self, track_candidates: dict, log_dir: Path, direction: str | None = None) -> dict:
        return self._agent_events(Family.TURNING, track_candidates, log_dir, direction)

    def changing_lanes(
        self, track_candidates: dict, log_dir: Path, direction: str | None = None
    ) -> dict:
        return self._agent_events(Family.LANE_CHANGE, track_candidates, log_dir, direction)

    def being_crossed_by(
        self,
        track_candidates: dict,
        related_candidates: dict,
        log_dir: Path,
        direction: Literal["forward", "backward", "left", "right"] = "forward",
        in_direction: Literal["clockwise", "counterclockwise", "either"] = "either",
        forward_thresh: float = 10,
        lateral_thresh: float = 5,
    ) -> dict:
        """`lateral_thresh` has no effect: the labels define when a crossing starts and ends."""
        (predicate,) = [p for p in PAIR_PREDICATES if p.refav_direction == direction]
        tracks = _visible_timestamps(track_candidates, log_dir)
        actors = _visible_timestamps(related_candidates, log_dir)
        query = CrossingQuery(direction, in_direction, float(forward_thresh))
        related: dict[str, dict[str, set[int]]] = {}
        for (actor, track), timestamps in self.events.pairs[predicate.name].items():
            if track in tracks and actor in actors:
                timestamps = timestamps & tracks[track] & actors[actor]
                if timestamps:
                    related.setdefault(track, {})[actor] = timestamps
        if self.refav_conventions:
            related = {
                track: _attached_objects(track_candidates, track, related[track]) | related[track]
                for track in tracks
                if track in related
            }
        found: dict[str, dict[str, list[int]]] = {}
        for track, timestamps_by_actor in related.items():
            for actor, timestamps in timestamps_by_actor.items():
                kept = matching_runs(track, actor, sorted(timestamps), query, log_dir)
                if kept:
                    found.setdefault(track, {})[actor] = kept
        return self._finish(found, predicate.family, log_dir)

    def _agent_events(
        self, family: Family, track_candidates: dict, log_dir: Path, direction: str | None
    ) -> dict:
        candidates = to_scenario_dict(track_candidates, log_dir)
        timestamps: dict[str, set[int]] = {}
        for predicate in _matching_predicates(family, direction):
            events = self.events.agents[predicate.name]
            for track, candidate in candidates.items():
                visible = events.get(track, set()).intersection(get_scenario_timestamps(candidate))
                if visible:
                    timestamps[track] = timestamps.get(track, set()) | visible
        order = [t for t in candidates if t in timestamps] if self.refav_conventions else timestamps
        found = {track: restrict(candidates[track], timestamps[track]) for track in order}
        return self._finish(found, family, log_dir)

    def _finish(self, events: dict, family: Family, log_dir: Path) -> dict:
        rule = RULES[family]
        kept = keep_road_users(events, log_dir, rule.surface)
        return {
            track: map_leaves(
                event,
                lambda times, track=track: extend(
                    times, self.track_timestamps[track], rule.before_s, rule.after_s
                ),
            )
            for track, event in kept.items()
        }


class RefAVExtentDetector:
    """Events of another detector with the start and end of the overlapping RefAV events.

    ``replace`` takes the RefAV events instead of the overlapping ones, ``union`` adds them. Events
    that RefAV does not find stay unchanged.
    """

    def __init__(self, detector: Detector, mode: Literal["replace", "union"]) -> None:
        if mode not in ("replace", "union"):
            raise ValueError(f"unknown mode {mode!r}")
        self.detector = detector
        self.refav = RefAVDetector()
        self.mode = mode

    def turning(self, *args, **kwargs) -> dict:
        return self._combine("turning", args, kwargs)

    def changing_lanes(self, *args, **kwargs) -> dict:
        return self._combine("changing_lanes", args, kwargs)

    def being_crossed_by(self, *args, **kwargs) -> dict:
        return self._combine("being_crossed_by", args, kwargs)

    def _combine(self, function: str, args: tuple, kwargs: dict) -> dict:
        events = getattr(self.detector, function)(*args, **kwargs)
        reference = getattr(self.refav, function)(*args, **kwargs)
        combined = {}
        for track, event in events.items():
            other = reference.get(track, {})
            if not isinstance(event, dict):
                combined[track] = self._combine_times(
                    event, [] if isinstance(other, dict) else other
                )
                continue
            other = other if isinstance(other, dict) else {}
            combined[track] = {
                related: self._combine_times(
                    times, other.get(related) or _reversed(reference, related, track)
                )
                for related, times in event.items()
            }
        return combined

    def _combine_times(self, times: list[int], reference: list[int]) -> list[int]:
        overlapping = [run for run in split_runs(reference) if not set(times).isdisjoint(run)]
        if not overlapping:
            return times
        combined = {timestamp for run in overlapping for timestamp in run}
        return sorted(combined | set(times) if self.mode == "union" else combined)


def events_from_scores(scores: PredicateScores, thresholds: dict[Family, float]) -> EventTable:
    """Apply the threshold of every predicate family."""
    agents = {predicate.name: {} for predicate in AGENT_PREDICATES}
    pairs = {predicate.name: {} for predicate in PAIR_PREDICATES}
    for step in scores.steps:
        timestamp = int(scores.timestamps_ns[step.step])
        tracks = [scores.ids[index] for index in step.agents]
        for index, predicate in enumerate(AGENT_PREDICATES):
            hits = np.flatnonzero(step.agent_scores[:, index] >= thresholds[predicate.family])
            for agent in hits:
                agents[predicate.name].setdefault(tracks[agent], set()).add(timestamp)
        for index, predicate in enumerate(PAIR_PREDICATES):
            hits = np.argwhere(step.pair_scores[..., index] >= thresholds[predicate.family])
            for actor, reference in hits:
                pair = tracks[actor], tracks[reference]
                pairs[predicate.name].setdefault(pair, set()).add(timestamp)
    return EventTable(agents, pairs)


def _matching_predicates(family: Family, direction: str | None) -> list[Predicate]:
    return [
        predicate
        for predicate in AGENT_PREDICATES
        if predicate.family == family and direction in (None, predicate.refav_direction)
    ]


def _visible_timestamps(candidates: dict, log_dir: Path) -> dict[str, set[int]]:
    return {
        track: set(get_scenario_timestamps(event))
        for track, event in to_scenario_dict(candidates, log_dir).items()
    }


def _attached_objects(candidates: dict, track: str, actors: dict[str, set[int]]) -> dict:
    """The objects already related to a candidate, while one of the actors crosses it."""
    candidate = candidates[track] if isinstance(candidates, dict) else None
    if not isinstance(candidate, dict):
        return {}
    timestamps = set().union(*actors.values())
    attached = {
        related: timestamps.intersection(get_scenario_timestamps(event))
        for related, event in candidate.items()
    }
    return {related: times for related, times in attached.items() if times}


def _reversed(events: dict, track: str, related: str) -> list[int]:
    event = events.get(track)
    return event.get(related, []) if isinstance(event, dict) else []
