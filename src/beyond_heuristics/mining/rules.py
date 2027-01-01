"""How the scores of a predicate family become events."""

from dataclasses import asdict, dataclass
from enum import Enum

from ..predicates import AGENT_PREDICATES, PAIR_PREDICATES, Family


class Surface(str, Enum):
    ROAD = "on_road"
    DRIVABLE_AREA = "in_drivable_area"


@dataclass(frozen=True)
class Rule:
    """`before_s` and `after_s` extend every event along the track.

    The extensions bridge the median gap between our labels and RefAV's event intervals.
    """

    before_s: float
    after_s: float
    surface: Surface


RULES = {
    Family.TURNING: Rule(0.0, 0.0, Surface.ROAD),
    Family.LANE_CHANGE: Rule(2.0, 2.0, Surface.ROAD),
    Family.CROSSING: Rule(4.0, 0.0, Surface.DRIVABLE_AREA),
    Family.PASSING: Rule(4.0, 0.0, Surface.DRIVABLE_AREA),
}


def mining_parameters(
    label_parameters: dict[str, dict], thresholds: dict[Family, float] | None = None
) -> dict[str, dict]:
    """For every predicate the settings that turn its labels or scores into events."""
    parameters = {}
    for predicate in AGENT_PREDICATES + PAIR_PREDICATES:
        mining = asdict(RULES[predicate.family])
        if thresholds:
            mining["threshold"] = thresholds[predicate.family]
        parameters[predicate.name] = {"label": label_parameters[predicate.name], "mining": mining}
    return parameters
