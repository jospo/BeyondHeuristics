import numpy as np
import pytest

from beyond_heuristics.inference import PredicateScores, StepScores
from beyond_heuristics.labels import ON_ROAD, EventTable
from beyond_heuristics.predicates import Family
from beyond_heuristics.scene import Tracks

pytest.importorskip("av2.evaluation.scenario_mining")

from beyond_heuristics.evaluation import (
    center_ego_boxes, count_frames, f1_at, match_tracks, scores_from_events, select_thresholds,
)  # fmt: skip

TIME = 100


def make_tracks(ids, categories, x):
    count = len(ids)
    position = np.stack([np.array(x, dtype=float), np.zeros(count)], axis=-1)[:, None]
    return Tracks(
        ids, categories, ids.index("ego"), np.array([TIME]), np.ones((count, 1), dtype=bool),
        position, np.zeros((count, 1, 2)), np.zeros((count, 1)),
    )  # fmt: skip


@pytest.fixture
def truth():
    categories = ("REGULAR_VEHICLE", "REGULAR_VEHICLE", "EGO_VEHICLE", "PEDESTRIAN")
    return make_tracks(("a", "b", "ego", "p"), categories, [10, 20, 0, 30])


@pytest.fixture
def labels():
    on_road = {name: {TIME} for name in ("a", "b", "ego", "p")}
    return EventTable(
        {ON_ROAD: on_road, "turning_left": {"a": {TIME}, "p": {TIME}}},
        {"passing_left": {("a", "b"): {TIME}, ("p", "b"): {TIME}}},
    )


def test_matching_is_one_to_one_and_keeps_the_ego_vehicle_apart(truth):
    categories = ("REGULAR_VEHICLE", "EGO_VEHICLE", "REGULAR_VEHICLE", "REGULAR_VEHICLE")
    tracks = make_tracks(("t1", "ego", "t2", "t3"), categories, [10.5, 1, 11, 0.5])
    assert match_tracks(truth, tracks) == {TIME: {0: 0, 1: 2}}


def test_perfect_events_have_f1_of_one_and_pedestrians_are_ignored(truth, labels):
    scores = scores_from_events(labels, truth, [0])
    counts = count_frames(truth, labels, truth, scores)
    assert counts[Family.TURNING][0].tolist() == [1, 0, 0]
    assert counts[Family.PASSING][0].tolist() == [1, 0, 0]
    assert f1_at(counts, select_thresholds(counts))[Family.TURNING] == 1.0


def test_agents_the_tracker_missed_are_not_counted(truth, labels):
    tracks = make_tracks(("ego", "t"), ("EGO_VEHICLE", "REGULAR_VEHICLE"), [0, 20])
    counts = count_frames(truth, labels, tracks, scores_from_events(EventTable(), tracks, [0]))
    assert counts[Family.TURNING][0].tolist() == [0, 0, 0]


def test_trailers_are_not_evaluated(labels):
    categories = ("VEHICULAR_TRAILER", "REGULAR_VEHICLE", "EGO_VEHICLE", "PEDESTRIAN")
    truth = make_tracks(("a", "b", "ego", "p"), categories, [10, 20, 0, 30])
    counts = count_frames(truth, labels, truth, scores_from_events(labels, truth, [0]))
    assert counts[Family.TURNING][0].tolist() == [0, 0, 0]
    assert counts[Family.PASSING][0].tolist() == [0, 0, 0]


def test_wrong_scores_give_false_alarms_and_misses(truth, labels):
    agent_scores = np.zeros((4, 4))
    agent_scores[1, 1] = 0.9  # b turns right, but a has the label
    step = StepScores(0, np.arange(4), agent_scores, np.zeros((4, 4, 4)))
    scores = PredicateScores("", truth.ids, truth.timestamps_ns, [step], "", "")
    counts = count_frames(truth, labels, truth, scores)
    assert counts[Family.TURNING][0].tolist() == [0, 1, 1]
    assert counts[Family.TURNING][-1].tolist() == [0, 0, 1]


def test_unknown_threshold_is_an_error(truth, labels):
    counts = count_frames(truth, labels, truth, scores_from_events(labels, truth, [0]))
    with pytest.raises(ValueError, match="not an evaluated threshold"):
        f1_at(counts, dict.fromkeys(Family, 0.333))


def test_ego_boxes_move_to_their_center_once():
    def frame(x):
        return [{
            "timestamp_ns": TIME, "translation_m": np.array([[x, 0.0, 0.0], [5.0, 0.0, 0.0]]),
            "size": np.array([[4.877, 2.0, 1.473], [4.0, 2.0, 1.5]]), "yaw": np.zeros(2),
        }]  # fmt: skip

    predictions, labels = {"key": frame(0.0)}, {"key": frame(1.422)}
    for _ in range(2):
        center_ego_boxes(predictions, labels)
        np.testing.assert_allclose(predictions["key"][0]["translation_m"][:, 0], [1.422, 5.0])
