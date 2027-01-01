import numpy as np
import pandas as pd
import pytest

from beyond_heuristics.scene.categories import AgentType, agent_type
from beyond_heuristics.scene.loading import build_tracks, has_missing_frames

TIMES = np.arange(4) * 500_000_000 + 1_000


def poses(yaw: float = 0.0) -> pd.DataFrame:
    """Ego vehicle at (100, 50) with a constant heading."""
    return pd.DataFrame(
        dict(timestamp_ns=TIMES, qw=np.cos(yaw / 2), qx=0.0, qy=0.0, qz=np.sin(yaw / 2),
             tx_m=100.0, ty_m=50.0, tz_m=0.0)
    )  # fmt: skip


def boxes(track: str, category: str, x: np.ndarray, times: np.ndarray = TIMES) -> pd.DataFrame:
    return pd.DataFrame(
        dict(track_uuid=track, category=category, timestamp_ns=times, tx_m=x, ty_m=0.0, tz_m=0.0,
             qw=1.0, qx=0.0, qy=0.0, qz=0.0)
    )  # fmt: skip


@pytest.fixture
def two_tracks() -> pd.DataFrame:
    car = boxes("car", "REGULAR_VEHICLE", np.array([10.0, 11, 12]), TIMES[:3])
    return pd.concat([boxes("ego", "EGO_VEHICLE", np.zeros(4)), car], ignore_index=True)


def test_two_hertz_input_fills_every_fifth_step(two_tracks):
    tracks = build_tracks(two_tracks, poses())
    assert tracks.ids == ("car", "ego") and tracks.ego_index == 1
    assert tracks.num_steps == 16
    assert np.flatnonzero(tracks.observed[1]).tolist() == [0, 5, 10, 15]
    assert tracks.observed[0].sum() == 3


def test_boxes_are_moved_to_the_city_frame(two_tracks):
    tracks = build_tracks(two_tracks, poses(yaw=np.pi / 2))
    np.testing.assert_allclose(tracks.position[0, 5], [100, 61], atol=1e-4)
    np.testing.assert_allclose(tracks.heading[0, 5], np.pi / 2)
    np.testing.assert_allclose(tracks.velocity[0, 5], [0, 2], atol=1e-4)


def test_order_of_rows_does_not_matter(two_tracks):
    expected = build_tracks(two_tracks, poses())
    shuffled = build_tracks(two_tracks.sample(frac=1, random_state=0), poses())
    assert shuffled.fingerprint() == expected.fingerprint()
    np.testing.assert_array_equal(shuffled.velocity, expected.velocity)


def test_missing_frames_are_noticed(two_tracks):
    assert not has_missing_frames(build_tracks(two_tracks, poses()))
    without_second = two_tracks[two_tracks.timestamp_ns != TIMES[1]]
    assert has_missing_frames(build_tracks(without_second, poses()))


def test_invalid_inputs_raise(two_tracks):
    with pytest.raises(ValueError, match="same timestamp"):
        build_tracks(pd.concat([two_tracks, two_tracks]), poses())
    with pytest.raises(ValueError, match="EGO_VEHICLE"):
        build_tracks(two_tracks[two_tracks.track_uuid == "car"], poses())
    with pytest.raises(ValueError, match="no common timestamp"):
        build_tracks(two_tracks, poses().assign(timestamp_ns=TIMES + 1))


def test_agent_types():
    assert agent_type("BOX_TRUCK") == AgentType.VEHICLE
    assert agent_type("MOTORCYCLIST") == AgentType.CYCLIST
    with pytest.raises(ValueError, match="unknown"):
        agent_type("SPACESHIP")
