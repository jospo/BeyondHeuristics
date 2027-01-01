"""All labels of one log."""

from pathlib import Path

import numpy as np
from av2.structures.cuboid import CuboidList
from refAV.utils import get_ego_SE3, get_ego_uuid, get_scenario_lanes, read_feather, track_rows

from ..predicates import AGENT_PREDICATES, PAIR_PREDICATES, Family
from .crossing import TrackPath, label_crossing, relative_motions
from .event_table import ON_ROAD, EventTable
from .lane_change import label_lane_change
from .turning import label_turning


def label_log(log_dir: Path) -> EventTable:
    """Find the events of all eight predicates, and the timestamps at which tracks are on a lane.

    Args:
        log_dir: folder with ``sm_annotations.feather``; map and ego poses come from the Argoverse 2
            sensor dataset if the folder does not contain them.
    """
    tracks = read_feather(log_dir / "sm_annotations.feather")["track_uuid"].unique().tolist()
    agents = {predicate.name: {} for predicate in AGENT_PREDICATES} | {ON_ROAD: {}}
    pairs = {predicate.name: {} for predicate in PAIR_PREDICATES}

    for track in tracks:
        lanes = get_scenario_lanes(track, log_dir)
        turns = label_turning(track, log_dir)
        changes = label_lane_change(track, log_dir, lanes)
        turning_frames = turns["left"] | turns["right"]
        for predicate in AGENT_PREDICATES:
            if predicate.family == Family.TURNING:
                times = turns[predicate.side]
            else:
                times = changes[predicate.side] - turning_frames
            if times:
                agents[predicate.name][track] = times
        on_road = {int(time) for time, lane in lanes.items() if lane is not None}
        if on_road:
            agents[ON_ROAD][track] = on_road

    paths = {track: _path(track, log_dir) for track in tracks}
    for reference in tracks:
        frame = reference_frame(reference, paths, log_dir)
        motions = relative_motions(reference, frame, paths, log_dir)
        for predicate in PAIR_PREDICATES:
            events = label_crossing(reference, motions, predicate, log_dir)
            for actor, times in events.items():
                pairs[predicate.name][actor, reference] = times
    return EventTable(agents, pairs)


def reference_frame(track: str, paths: dict[str, TrackPath], log_dir: Path) -> TrackPath:
    """Frame in which RefAV describes other agents relative to `track`.

    It is the box center, except for the ego vehicle: there it is the ego pose at the rear axle.
    """
    if track != get_ego_uuid(log_dir):
        return paths[track]
    poses = get_ego_SE3(log_dir)
    return TrackPath(
        np.array(list(poses)),
        np.stack([pose.translation for pose in poses.values()]),
        np.stack([pose.rotation for pose in poses.values()]),
    )


def _path(track: str, log_dir: Path) -> TrackPath:
    boxes = track_rows(track, log_dir)
    ego_poses = get_ego_SE3(log_dir)
    times = boxes["timestamp_ns"].to_numpy()
    poses = [
        ego_poses[time].compose(box.dst_SE3_object)
        for time, box in zip(times, CuboidList.from_dataframe(boxes))
    ]
    return TrackPath(
        times, np.stack([p.translation for p in poses]), np.stack([p.rotation for p in poses])
    )
