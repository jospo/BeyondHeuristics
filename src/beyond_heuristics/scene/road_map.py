"""Lanes and pedestrian crossings of one log as fixed-length polylines."""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
from av2.geometry.interpolate import compute_midpoint_line, interp_arc
from av2.map.map_api import ArgoverseStaticMap

POINTS_PER_LINE = 20
BOUNDARY_SAMPLES = 50


class LineType(IntEnum):
    VEHICLE_LANE = 0
    BIKE_LANE = 1
    BUS_LANE = 2
    CROSSING = 3


_LANE_TYPES = {
    "VEHICLE": LineType.VEHICLE_LANE,
    "BIKE": LineType.BIKE_LANE,
    "BUS": LineType.BUS_LANE,
}


@dataclass(frozen=True)
class RoadMap:
    """``M`` lines in the city frame: all lanes, then all pedestrian crossings."""

    centerlines: np.ndarray  # (M, POINTS_PER_LINE, 2)
    widths: np.ndarray  # (M,)
    types: np.ndarray  # (M,) LineType
    lane_boundaries: np.ndarray  # (lanes, 2 * BOUNDARY_SAMPLES, 2)

    def near(self, center: np.ndarray, radius: float) -> np.ndarray:
        """Mask ``(M,)`` of lanes with a boundary point strictly inside the square around `center`.

        Pedestrian crossings are always included.
        """
        offsets = np.abs(self.lane_boundaries - center).max(axis=-1)
        mask = np.ones(len(self.centerlines), dtype=bool)
        mask[: len(self.lane_boundaries)] = (offsets < radius).any(axis=1)
        return mask


def load_road_map(log_dir: Path) -> RoadMap:
    """Read the vector map from the ``map`` folder of an Argoverse 2 sensor log."""
    static_map = ArgoverseStaticMap.from_map_dir(log_dir / "map", build_raster=False)
    lines, widths, types, boundaries = [], [], [], []

    def add_line(left: np.ndarray, right: np.ndarray, line_type: LineType) -> None:
        line, width = compute_midpoint_line(left, right, num_interp_pts=POINTS_PER_LINE)
        lines.append(line[:, :2])
        widths.append(width)
        types.append(line_type)

    for lane in static_map.get_scenario_lane_segments():
        left, right = lane.left_lane_boundary.xyz[:, :2], lane.right_lane_boundary.xyz[:, :2]
        add_line(left, right, _LANE_TYPES[lane.lane_type.value])
        samples = [interp_arc(BOUNDARY_SAMPLES, points=side) for side in (left, right)]
        boundaries.append(np.concatenate(samples))
    for crossing in static_map.get_scenario_ped_crossings():
        add_line(crossing.edge1.xyz[:, :2], crossing.edge2.xyz[:, :2], LineType.CROSSING)

    return RoadMap(np.stack(lines), np.array(widths), np.array(types), np.stack(boundaries))
