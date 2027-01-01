"""The settings of the label rules.

They are saved with everything that depends on them: next to the labels, in every checkpoint and
next to the mining results. Labels made with different settings are therefore never mixed.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..predicates import AGENT_PREDICATES, PAIR_PREDICATES, Family, Predicate

PARAMETERS_FILE = "parameters.json"


@dataclass(frozen=True)
class TurningParameters:
    min_heading_change_deg: float = 45
    min_yaw_rate_deg_s: float = 5  # at the start or end of the track, where a turn may be cut off
    min_partial_heading_change_deg: float = 15  # for a cut-off turn near an intersection
    min_path_m: float = 4.0
    min_path_bend_deg: float = 25.0
    path_direction_steps: int = 2


@dataclass(frozen=True)
class LaneChangeParameters:
    min_speed_m_s: float = 0.1  # along the city y axis, as in RefAV
    min_cos_to_boundary: float = 0.5
    max_extent_s: float = 2.0  # before and after the switch of the lane


@dataclass(frozen=True)
class CrossingParameters:
    max_side_distance_m: float
    reach_m: float = 10.0  # distance from the box within which a crossing counts
    reach_margin_m: float = 1.0
    min_side_speed_m_s: float = 0.2
    max_extent_s: float = 1.0  # before and after the actor passes the edge


LABEL_RULES = {
    Family.TURNING: TurningParameters(),
    Family.LANE_CHANGE: LaneChangeParameters(),
    Family.CROSSING: CrossingParameters(max_side_distance_m=5.0),
    Family.PASSING: CrossingParameters(max_side_distance_m=10.0),
}
_REFAV_FUNCTIONS = {
    Family.TURNING: "turning",
    Family.LANE_CHANGE: "changing_lanes",
    Family.CROSSING: "being_crossed_by",
    Family.PASSING: "being_crossed_by",
}


def label_parameters() -> dict[str, dict]:
    """For every predicate the RefAV function it stands for and the settings of its label rule."""
    return {p.name: _describe(p) for p in AGENT_PREDICATES + PAIR_PREDICATES}


def save_label_parameters(folder: Path) -> None:
    """Write the settings next to the labels; raises an error if the labels there have others."""
    path = Path(folder) / PARAMETERS_FILE
    if path.exists() or any(Path(folder).glob("*.parquet")):
        check_label_parameters(folder)
    else:
        path.write_text(json.dumps(label_parameters(), indent=2))


def check_label_parameters(folder: Path) -> None:
    """Raise an error if the labels were not made with the settings of this code."""
    path = Path(folder) / PARAMETERS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; generate the labels in a new folder")
    saved, current = json.loads(path.read_text()), label_parameters()
    different = [name for name in current if saved.get(name) != current[name]]
    if different:
        raise ValueError(f"{path}: other settings for {', '.join(different)}; use a new folder")


def _describe(predicate: Predicate) -> dict:
    return {
        "refav_function": _REFAV_FUNCTIONS[predicate.family],
        "direction": predicate.refav_direction,
        **asdict(LABEL_RULES[predicate.family]),
    }
