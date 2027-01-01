import dataclasses

import numpy as np
import pytest
import torch

from beyond_heuristics.data import LogWindows, TrackerNoise, build_window, collate_windows
from beyond_heuristics.data.window import CURRENT_SLOT, NUM_SLOTS
from beyond_heuristics.scene import Scene

from .conftest import make_road_map


def hide(scene: Scene, agent: int, steps: slice) -> Scene:
    observed = scene.tracks.observed.copy()
    observed[agent, steps] = False
    return dataclasses.replace(scene, tracks=dataclasses.replace(scene.tracks, observed=observed))


def test_window_is_centred_on_the_anchor(scene):
    window = build_window(scene, step=70, anchor=1)
    assert window.agent_index.tolist() == [1, 0, 2]
    assert window.positions.shape == (3, NUM_SLOTS, 2)
    torch.testing.assert_close(window.positions[0, CURRENT_SLOT], torch.zeros(2))
    assert not window.padding.any()


def test_window_does_not_depend_on_the_city_frame(scene):
    """Moving and rotating the whole scene leaves the model input unchanged."""
    angle, shift = 0.7, np.array([30.0, -20.0])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    tracks, road = scene.tracks, scene.road_map
    moved = Scene(
        "log",
        dataclasses.replace(
            tracks, position=tracks.position @ rotation + shift,
            velocity=tracks.velocity @ rotation, heading=tracks.heading + angle,
        ),
        dataclasses.replace(
            road, centerlines=road.centerlines @ rotation + shift,
            lane_boundaries=road.lane_boundaries @ rotation + shift,
        ),
    )  # fmt: skip
    expected, window = build_window(scene, 70, 1), build_window(moved, 70, 1)
    for name in ("positions", "headings", "speed_change"):
        torch.testing.assert_close(
            getattr(window, name), getattr(expected, name), atol=1e-3, rtol=0
        )


def test_slots_outside_the_log_or_track_are_padded(scene):
    window = build_window(hide(scene, 0, slice(80, None)), step=5, anchor=2)
    row = window.agent_index.tolist().index(0)
    assert window.padding[0].tolist() == [True] * (CURRENT_SLOT - 1) + [False] * 8
    assert not window.positions[window.padding].any()
    late = build_window(hide(scene, 0, slice(80, None)), step=75, anchor=2)
    assert late.padding[row].tolist() == [False] * (CURRENT_SLOT + 1) + [True] * 6


def test_agents_that_are_not_visible_are_left_out(scene):
    assert 0 not in build_window(hide(scene, 0, slice(70, 71)), step=70, anchor=2).agent_index
    with pytest.raises(ValueError, match="not observed"):
        build_window(hide(scene, 0, slice(70, 71)), step=70, anchor=0)


def test_lane_change_moves_the_vehicle_across_its_pivot_lane(scene):
    """``b`` ends in the left lane (y = 4 m), which is the pivot lane at the end of the window."""
    window = build_window(scene, step=70, anchor=1)
    offset_to_pivot, offset_to_nearest = (
        window.lane_features[0, :, 0],
        window.lane_features[0, :, 4],
    )
    assert offset_to_pivot[0] < -1.9 and abs(offset_to_pivot[-1]) < 0.1
    assert offset_to_nearest.abs().max() <= 1.0 + 1e-4
    at_start = build_window(scene, step=70, anchor=1, pivot_slot=0)
    assert at_start.lane_features[0, -1, 0] > 1.9


def test_scene_without_lanes_nearby(scene):
    far = dataclasses.replace(scene, road_map=make_road_map((900.0,)))
    window = build_window(far, step=70, anchor=1)
    assert len(window.line_points) == 0
    assert not window.lane_features.any()


def test_noise_is_reproducible_and_keeps_the_current_slot(scene):
    noise = TrackerNoise(position_std=0.3, heading_std_deg=3, flip_prob=0.2, dropout_prob=0.5)
    windows = [build_window(scene, 70, 1, noise, np.random.default_rng(seed)) for seed in (0, 0, 1)]
    torch.testing.assert_close(windows[0].positions, windows[1].positions)
    assert not torch.equal(windows[0].positions, windows[2].positions)
    assert windows[0].padding.any() and not windows[0].padding[:, CURRENT_SLOT].any()


def test_zero_noise_changes_nothing_but_the_speed_estimate(scene):
    silent = TrackerNoise(0, 0, 0, 0)
    window = build_window(scene, 70, 1, silent, np.random.default_rng(0))
    expected = build_window(scene, 70, 1)
    torch.testing.assert_close(window.positions, expected.positions)
    torch.testing.assert_close(window.headings, expected.headings)
    torch.testing.assert_close(window.lane_features, expected.lane_features)


def test_log_windows_use_the_ego_vehicle_when_the_first_track_is_hidden(scene):
    windows = LogWindows(hide(scene, 0, slice(0, 50)))
    assert len(windows) == 31
    assert windows[0].agent_index[0] == scene.tracks.ego_index
    assert windows[10].agent_index[0] == 0


def test_collate_pads_agents_and_lines(scene):
    small = build_window(hide(scene, 0, slice(70, 71)), step=70, anchor=2)
    batch = collate_windows([small, build_window(scene, step=70, anchor=2)])
    assert batch.agent_padding.tolist() == [[False, False, True], [False] * 3]
    assert batch.padding[0, 2].all() and not batch.positions[0, 2].any()
