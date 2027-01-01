"""The eight spatio-temporal predicates. Every other module reads names and order from here.

Agent predicates describe one agent. Pair predicates describe an ordered pair
``(actor, reference)``: the actor crosses or passes, and the side is seen from the reference agent.
``crossing_front`` means that the actor crosses in front of the reference agent, and
``passing_left`` that the actor passes it on its left side.

RefAV names the same relations from the other side: ``being_crossed_by(reference, actor)``.
"""

from dataclasses import dataclass
from enum import Enum


class Family(str, Enum):
    """Predicates of one family share their threshold and mining rule."""

    TURNING = "turning"
    LANE_CHANGE = "lane_change"
    CROSSING = "crossing"
    PASSING = "passing"


@dataclass(frozen=True)
class Predicate:
    family: Family
    side: str
    refav_direction: str  # value of `direction` in the RefAV function

    @property
    def name(self) -> str:
        return f"{self.family.value}_{self.side}"


AGENT_PREDICATES = (
    Predicate(Family.TURNING, "left", "left"),
    Predicate(Family.TURNING, "right", "right"),
    Predicate(Family.LANE_CHANGE, "left", "left"),
    Predicate(Family.LANE_CHANGE, "right", "right"),
)
PAIR_PREDICATES = (
    Predicate(Family.CROSSING, "front", "forward"),
    Predicate(Family.CROSSING, "behind", "backward"),
    Predicate(Family.PASSING, "left", "left"),
    Predicate(Family.PASSING, "right", "right"),
)
AGENT_PREDICATE_NAMES = tuple(p.name for p in AGENT_PREDICATES)
PAIR_PREDICATE_NAMES = tuple(p.name for p in PAIR_PREDICATES)
