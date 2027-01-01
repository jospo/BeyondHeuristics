"""Label rules on made-up logs in the Argoverse 2 file format."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("refAV")

from beyond_heuristics.labels import EventTable
from beyond_heuristics.labels.crossing import RelativeMotion, TrackPath, _may_cross, label_crossing
from beyond_heuristics.labels.generate import label_log
from beyond_heuristics.labels.turning import _path_bends, _runs_of_constant_sign, label_turning
from beyond_heuristics.predicates import PAIR_PREDICATES

HALF_S = 500_000_000
TIMES = np.arange(1, 25) * HALF_S


def write_log(folder, x, y, yaw, ego_box_x=0.0):
    """One vehicle in the frame of an ego vehicle that stands at the origin."""
    frame = pd.DataFrame(
        dict(timestamp_ns=TIMES, track_uuid="car", category="REGULAR_VEHICLE",
             length_m=4.0, width_m=2.0, height_m=1.5, qw=np.cos(yaw / 2), qx=0.0, qy=0.0,
             qz=np.sin(yaw / 2), tx_m=x, ty_m=y, tz_m=0.0, num_interior_pts=1)
    )  # fmt: skip
    ego = frame.assign(
        track_uuid="ego", category="EGO_VEHICLE", tx_m=ego_box_x, ty_m=0.0, qw=1.0, qz=0.0
    )
    pd.concat([frame, ego], ignore_index=True).to_feather(folder / "sm_annotations.feather")
    pose = dict(timestamp_ns=TIMES, qw=1.0, qx=0.0, qy=0.0, qz=0.0, tx_m=0.0, ty_m=0.0, tz_m=0.0)
    pd.DataFrame(pose).to_feather(folder / "city_SE3_egovehicle.feather")
    return folder


@pytest.fixture(autouse=True)
def no_intersections(monkeypatch):
    monkeypatch.setattr("beyond_heuristics.labels.turning.near_intersection", _nowhere)


def _nowhere(track, log_dir):
    return []


_nowhere.__wrapped__ = _nowhere


@pytest.mark.parametrize(("sign", "side"), [(1, "left"), (-1, "right")])
def test_quarter_circle_is_one_turn(tmp_path, sign, side):
    yaw = sign * np.clip(np.arange(24) - 8, 0, 8) / 8 * np.pi / 2
    x, y = np.cumsum(3 * np.cos(yaw)), np.cumsum(3 * np.sin(yaw))
    turns = label_turning("car", write_log(tmp_path, x, y, yaw))
    other = "right" if side == "left" else "left"
    assert turns[side] and not turns[other]
    assert min(turns[side]) >= TIMES[6] and max(turns[side]) <= TIMES[18]


def test_parked_car_with_rotating_box_is_no_turn(tmp_path):
    yaw = np.linspace(0, np.pi, 24)
    turns = label_turning("car", write_log(tmp_path, np.full(24, 5.0), np.zeros(24), yaw))
    assert turns == {"left": set(), "right": set()}


def test_path_bend_has_a_side():
    path = np.array([[0, 0], [2, 0], [4, 0], [5, 1], [5, 3], [5, 5]], dtype=float)
    assert _path_bends(path, 1) and not _path_bends(path, -1)
    assert not _path_bends(path[:2], 1)


def test_runs_of_constant_sign():
    assert list(_runs_of_constant_sign(np.array([1.0, 2, -1, -2, 3]))) == [(0, 2), (2, 4)]


def test_pedestrian_crosses_in_front(monkeypatch):
    class Box:
        length_m, width_m = 4.0, 2.0

    monkeypatch.setattr("beyond_heuristics.labels.crossing.get_cuboid_from_uuid", lambda *_: Box)
    side = np.arange(-12, 12) * 0.75
    motion = RelativeMotion(
        np.stack([np.full(24, 6.0), side], axis=-1), np.tile([0.0, 1.5], (24, 1)), TIMES
    )
    events = {p.name: label_crossing("car", {"ped": motion}, p, None) for p in PAIR_PREDICATES}
    assert events.pop("crossing_front")["ped"]
    assert not any(events.values())


def test_far_actor_changes_sides_when_the_heading_flips():
    class Box:
        length_m, width_m = 4.0, 2.0

    count = len(TIMES)
    far = np.tile([50.0, 5.0, 0.0], (count, 1))
    still = np.tile(np.eye(3), (count, 1, 1))
    flipping = still * np.where(np.arange(count) % 2, -1.0, 1.0)[:, None, None]
    actor = TrackPath(TIMES, far, still)
    assert not _may_cross(actor, TrackPath(TIMES, np.zeros((count, 3)), still), Box)
    assert _may_cross(actor, TrackPath(TIMES, np.zeros((count, 3)), flipping), Box)


def test_unsorted_tracks_are_never_skipped():
    class Box:
        length_m, width_m = 4.0, 2.0

    count = len(TIMES)
    far = np.tile([50.0, 5.0, 0.0], (count, 1))
    still = np.tile(np.eye(3), (count, 1, 1))
    reference = TrackPath(TIMES, np.zeros((count, 3)), still)
    assert not _may_cross(TrackPath(TIMES, far, still), reference, Box)
    assert _may_cross(TrackPath(TIMES[::-1], far, still), reference, Box)


def test_events_around_the_ego_vehicle_refer_to_its_pose(tmp_path, monkeypatch):
    """The car reaches the reference edge measured from the rear axle, but not from the box center."""
    monkeypatch.setattr("beyond_heuristics.labels.generate.get_scenario_lanes", lambda *_: {})
    monkeypatch.setattr(
        "beyond_heuristics.labels.generate.label_lane_change",
        lambda *_: {"left": set(), "right": set()},
    )
    x = np.minimum(-12 + np.arange(24) * 0.75, -0.4)
    log = write_log(tmp_path, x, np.full(24, 3.0), np.zeros(24), ego_box_x=1.422)
    assert ("car", "ego") in label_log(log).pairs["passing_left"]


def test_event_table_round_trip(tmp_path):
    table = EventTable(
        {"turning_left": {"a": {1, 2}}, "on_road": {"a": {1}}},
        {"crossing_front": {("a", "b"): {3}}},
    )
    table.save(tmp_path / "log.parquet")
    assert EventTable.load(tmp_path / "log.parquet") == table


def test_interrupted_writing_leaves_no_label_file(tmp_path):
    table = EventTable({"turning_left": {"a": {1}, "b": {"not a timestamp"}}}, {})
    with pytest.raises(Exception):
        table.save(tmp_path / "log.parquet")
    assert not list(tmp_path.glob("*.parquet"))
