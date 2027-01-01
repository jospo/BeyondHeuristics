"""Frame-level F1 of the four predicate families against our labels, every 0.5 s.

Evaluated are vehicles and cyclists on the road that the tracker found. For crossing and passing
the actor must be on the road, and both agents must be vehicles or cyclists that were found.
Trailers, wheeled devices and wheeled riders are not evaluated.
"""

import numpy as np

from ..inference import PredicateScores, StepScores
from ..labels import ON_ROAD, EventTable
from ..predicates import (
    AGENT_PREDICATE_NAMES, AGENT_PREDICATES, PAIR_PREDICATE_NAMES, PAIR_PREDICATES, Family,
)  # fmt: skip
from ..scene import Tracks
from ..scene.categories import AgentType, agent_type
from .matching import match_tracks

AGENT_FAMILIES = (Family.TURNING, Family.LANE_CHANGE)
PAIR_FAMILIES = (Family.CROSSING, Family.PASSING)
THRESHOLDS = {family: np.arange(0.05, 1.0, 0.025).round(3) for family in AGENT_FAMILIES} | {
    family: np.arange(0.5, 1.0, 0.01).round(3) for family in PAIR_FAMILIES
}
NOT_EVALUATED = ("VEHICULAR_TRAILER", "WHEELED_DEVICE", "WHEELED_RIDER")
NOT_SCORED = -1.0
Counts = dict[Family, np.ndarray]  # (thresholds, 3): hits, false alarms, misses


def count_frames(
    truth: Tracks, labels: EventTable, tracks: Tracks, scores: PredicateScores
) -> Counts:
    """Count right and wrong decisions of one log for all thresholds of `THRESHOLDS`.

    Args:
        truth, labels: ground-truth tracks and their labels.
        tracks, scores: tracks to evaluate, for example of a tracker, and their scores.
    """
    counts = {family: np.zeros((len(t), 3), dtype=np.int64) for family, t in THRESHOLDS.items()}
    matches = match_tracks(truth, tracks)
    is_road_agent = np.isin(
        [agent_type(category) for category in truth.categories],
        [AgentType.VEHICLE, AgentType.CYCLIST],
    ) & ~np.isin(truth.categories, NOT_EVALUATED)
    size = len(truth.ids)
    for step in scores.steps:
        time = int(scores.timestamps_ns[step.step])
        if time not in matches:
            continue
        found = np.zeros(size, dtype=bool)
        found[list(matches[time].values())] = True
        reference = found & is_road_agent
        actor = reference & _agents_with_event(truth, labels, (ON_ROAD,), time)
        pairs = actor[:, None] & reference & ~np.eye(size, dtype=bool)

        truth_agent = np.array([matches[time].get(int(agent), -1) for agent in step.agents])
        rows = np.flatnonzero(truth_agent >= 0)
        columns = truth_agent[rows]
        for family in AGENT_FAMILIES:
            names, indices = _members(family)
            score = np.full(size, NOT_SCORED)
            score[columns] = step.agent_scores[rows][:, indices].max(axis=-1)
            positive = _agents_with_event(truth, labels, names, time)
            counts[family] += _count(score[actor], positive[actor], THRESHOLDS[family])
        for family in PAIR_FAMILIES:
            names, indices = _members(family)
            score = np.full((size, size), NOT_SCORED)
            family_scores = step.pair_scores[np.ix_(rows, rows, indices)].max(axis=-1)
            score[np.ix_(columns, columns)] = family_scores
            positive = _pairs_with_event(truth, labels, names, time)
            counts[family] += _count(score[pairs], positive[pairs], THRESHOLDS[family])
    return counts


def scores_from_events(events: EventTable, tracks: Tracks, steps: list[int]) -> PredicateScores:
    """Turn detected events, for example of the teacher, into scores of 0 and 1."""
    results = []
    for step in steps:
        time, agents = int(tracks.timestamps_ns[step]), tracks.visible_at(step)
        agent_scores = [
            _agents_with_event(tracks, events, (name,), time)[agents]
            for name in AGENT_PREDICATE_NAMES
        ]
        pair_scores = [
            _pairs_with_event(tracks, events, (name,), time)[np.ix_(agents, agents)]
            for name in PAIR_PREDICATE_NAMES
        ]
        results.append(
            StepScores(
                step,
                agents,
                np.stack(agent_scores, axis=-1).astype(np.float32),
                np.stack(pair_scores, axis=-1).astype(np.float32),
            )  # fmt: skip
        )
    return PredicateScores(
        "", tracks.ids, tracks.timestamps_ns, results, "events", tracks.fingerprint()
    )


def f1_scores(counts: np.ndarray) -> np.ndarray:
    hits, false_alarms, misses = np.moveaxis(counts, -1, 0)
    return 2 * hits / np.maximum(2 * hits + false_alarms + misses, 1)


def select_thresholds(counts: Counts) -> dict[Family, float]:
    """The threshold with the best F1 per family; use scores on ground-truth tracks."""
    return {
        family: float(THRESHOLDS[family][f1_scores(values).argmax()])
        for family, values in counts.items()
    }


def f1_at(counts: Counts, thresholds: dict[Family, float]) -> dict[Family, float]:
    """F1 per family at the given thresholds."""
    result = {}
    for family, values in counts.items():
        index = int(np.abs(THRESHOLDS[family] - thresholds[family]).argmin())
        if abs(THRESHOLDS[family][index] - thresholds[family]) > 1e-6:
            raise ValueError(f"{family.value}: {thresholds[family]} is not an evaluated threshold")
        result[family] = float(f1_scores(values)[index])
    return result


def _members(family: Family) -> tuple[tuple[str, ...], list[int]]:
    """Names and score columns of the two predicates of a family."""
    predicates = AGENT_PREDICATES if family in AGENT_FAMILIES else PAIR_PREDICATES
    members = [(p.name, index) for index, p in enumerate(predicates) if p.family == family]
    names, indices = zip(*members)
    return names, list(indices)


def _agents_with_event(
    tracks: Tracks, events: EventTable, names: tuple[str, ...], time: int
) -> np.ndarray:
    tables = [events.agents.get(name, {}) for name in names]
    return np.array([any(time in table.get(i, ()) for table in tables) for i in tracks.ids])


def _pairs_with_event(
    tracks: Tracks, events: EventTable, names: tuple[str, ...], time: int
) -> np.ndarray:
    index = {name: position for position, name in enumerate(tracks.ids)}
    result = np.zeros((len(index), len(index)), dtype=bool)
    for name in names:
        for (actor, reference), times in events.pairs.get(name, {}).items():
            if time in times:
                result[index[actor], index[reference]] = True
    return result


def _count(scores: np.ndarray, positive: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    detected = scores[:, None] >= thresholds
    hits = (detected & positive[:, None]).sum(axis=0)
    false_alarms = (detected & ~positive[:, None]).sum(axis=0)
    return np.stack([hits, false_alarms, positive.sum() - hits], axis=-1)
