"""Tests without RefAV data: events, thresholds and extents."""

import json

import numpy as np
import pytest

pytest.importorskip("refAV")

from beyond_heuristics.inference import PredicateScores, StepScores
from beyond_heuristics.labels import EventTable, label_parameters
from beyond_heuristics.mining import (
    EventDetector,
    RefAVExtentDetector,
    detectors,
    events_from_scores,
    mining_parameters,
)
from beyond_heuristics.mining.events import extend, restrict, split_runs
from beyond_heuristics.mining.filters import _crosses_an_edge, _moves_in_direction
from beyond_heuristics.mining.programs import DetectorError, run_program
from beyond_heuristics.predicates import Family

HALF_S = 500_000_000
TRACK = np.arange(0, 21) * HALF_S  # 10 seconds at 2 Hz


def test_split_runs_at_gaps():
    assert split_runs([3 * HALF_S, 0, HALF_S, 0]) == [[0, HALF_S], [3 * HALF_S]]
    assert split_runs([]) == []


def test_extension_stays_on_the_track():
    assert extend([4 * HALF_S], TRACK, 1.0, 0.0) == [2 * HALF_S, 3 * HALF_S, 4 * HALF_S]
    assert extend([0], TRACK, 2.0, 0.5) == [0, HALF_S]
    assert extend([20 * HALF_S], TRACK, 0.0, 5.0) == [20 * HALF_S]


def test_no_extension_keeps_the_timestamps():
    ten_hertz = np.arange(0, 100) * 100_000_000
    assert extend([HALF_S, 0], ten_hertz, 0.0, 0.0) == [0, HALF_S]


def test_restrict_drops_empty_branches():
    events = {"a": {"b": [1, 2], "c": [3]}, "d": [2, 5]}
    assert restrict(events, {2}) == {"a": {"b": [2]}, "d": [2]}


def test_thresholds_select_actor_and_reference():
    pair_scores = np.zeros((2, 2, 4))
    pair_scores[0, 1, 0] = 0.7  # track y crosses in front of track z
    agent_scores = np.array([[0.6, 0, 0, 0], [0.5, 0, 0, 0.9]])
    step = StepScores(5, np.array([1, 2]), agent_scores, pair_scores)
    timestamps = np.arange(6, dtype=np.int64) * 10
    scores = PredicateScores("log", ("x", "y", "z"), timestamps, [step], "", "")
    thresholds = {f: 0.7 for f in Family} | {Family.TURNING: 0.55}
    events = events_from_scores(scores, thresholds)
    assert events.agents["turning_left"] == {"y": {50}}
    assert events.agents["lane_change_right"] == {"z": {50}}
    assert events.pairs["crossing_front"] == {("y", "z"): {50}}


def test_crossing_geometry():
    assert _crosses_an_edge(np.array([-3.0, -0.5, 0.0, 2.0]), 1.0).tolist() == [True, False, True]
    assert _moves_in_direction(np.array([1.0, -1.0]), "clockwise")
    assert not _moves_in_direction(np.array([1.0, -1.0]), "counterclockwise")
    assert _moves_in_direction(np.array([1.0, -1.0]), "either")


class FixedDetector:
    def __init__(self, events: dict) -> None:
        self.events = events

    def turning(self, *args, **kwargs) -> dict:
        return self.events


@pytest.mark.parametrize(
    ("mode", "expected"), [("replace", [0, HALF_S]), ("union", [0, HALF_S, 2 * HALF_S])]
)
def test_refav_extent(mode, expected):
    detector = RefAVExtentDetector(FixedDetector({"a": [HALF_S, 2 * HALF_S], "b": [0]}), mode)
    detector.refav = FixedDetector({"a": [0, HALF_S, 9 * HALF_S], "b": [9 * HALF_S]})
    assert detector.turning() == {"a": expected, "b": [0]}


@pytest.fixture
def without_filters(monkeypatch):
    monkeypatch.setattr(detectors, "keep_road_users", lambda events, *_: events)
    monkeypatch.setattr(detectors, "matching_runs", lambda track, actor, times, *_: times)
    monkeypatch.setattr(detectors, "to_scenario_dict", lambda candidates, _: candidates)


def _event_table() -> EventTable:
    table = EventTable()
    table.agents["turning_right"] = {"a": {0}, "b": {0}}
    table.agents["turning_left"] = {"c": {0}, "b": {HALF_S}}
    table.pairs["passing_left"] = {("x", "a"): {4 * HALF_S}}
    return table


@pytest.mark.parametrize(("refav", "order"), [(True, ["a", "b", "c"]), (False, ["b", "c", "a"])])
def test_order_of_turning_tracks(without_filters, tmp_path, refav, order):
    tracks = {track: TRACK for track in "abcx"}
    detector = EventDetector(_event_table(), tracks, refav_conventions=refav)
    turning = detector.turning({track: [0, HALF_S] for track in "abc"}, tmp_path)
    assert list(turning) == order
    assert turning == {"a": [0], "b": [0, HALF_S], "c": [0]}


@pytest.mark.parametrize(("refav", "related"), [(True, {"p", "x"}), (False, {"x"})])
def test_objects_attached_to_a_crossed_track(without_filters, tmp_path, refav, related):
    detector = EventDetector(_event_table(), {"a": TRACK}, refav_conventions=refav)
    times = [4 * HALF_S, 5 * HALF_S]
    crossed = detector.being_crossed_by(
        {"a": {"p": times, "q": times[1:]}}, {"x": times}, tmp_path, direction="left"
    )
    assert set(crossed["a"]) == related


def test_attached_objects_can_be_nested(without_filters, tmp_path):
    detector = EventDetector(_event_table(), {"a": TRACK}, refav_conventions=True)
    times = [4 * HALF_S, 5 * HALF_S]
    crossed = detector.being_crossed_by(
        {"a": {"p": {"q": {"r": times}}}}, {"x": times}, tmp_path, direction="left"
    )
    until_crossing = [step * HALF_S for step in range(5)]  # extended 4 s backwards
    assert crossed == {"a": {"p": until_crossing, "x": until_crossing}}


def test_error_in_our_code_stops_the_run(tmp_path):
    class Broken:
        def turning(self, track_candidates, log_dir, direction=None):
            raise KeyError("bug")

        changing_lanes = being_crossed_by = turning

    with pytest.raises(DetectorError):
        run_program("turning({}, log_dir)", "prompt", tmp_path, tmp_path, Broken())


@pytest.mark.parametrize(
    "call", ["turning({}, log_dir, foo=1)", "being_crossed_by({}, {}, log_dir, direction='front')"]
)
def test_wrong_call_is_an_error_of_the_program(call, tmp_path, monkeypatch):
    monkeypatch.setattr("beyond_heuristics.mining.programs.create_mining_pkl", lambda *_: None)
    detector = EventDetector(EventTable(), {})
    assert run_program(call, "prompt", tmp_path, tmp_path, detector).error


def test_mining_parameters_describe_every_predicate():
    parameters = mining_parameters(label_parameters(), dict.fromkeys(Family, 0.6))
    assert len(parameters) == 8
    front = parameters["crossing_front"]
    assert front["label"]["refav_function"] == "being_crossed_by"
    assert (front["label"]["direction"], front["label"]["reach_m"]) == ("forward", 10.0)
    assert (front["mining"]["threshold"], front["mining"]["before_s"]) == (0.6, 4.0)
    json.dumps(parameters)
