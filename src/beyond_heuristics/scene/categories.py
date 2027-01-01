"""The four agent types of the model and the Argoverse 2 categories they contain."""

from enum import IntEnum

EGO_CATEGORY = "EGO_VEHICLE"


class AgentType(IntEnum):
    VEHICLE = 0
    PEDESTRIAN = 1
    CYCLIST = 2
    BACKGROUND = 3


_CATEGORIES = {
    AgentType.VEHICLE: (
        "REGULAR_VEHICLE", "BUS", "BOX_TRUCK", "SCHOOL_BUS", "TRUCK", "EGO_VEHICLE", "TRUCK_CAB",
        "VEHICULAR_TRAILER", "LARGE_VEHICLE", "ARTICULATED_BUS", "RAILED_VEHICLE",
    ),
    AgentType.PEDESTRIAN: ("PEDESTRIAN", "OFFICIAL_SIGNALER", "STROLLER", "WHEELCHAIR"),
    AgentType.CYCLIST: (
        "BICYCLE", "BICYCLIST", "MOTORCYCLE", "MOTORCYCLIST", "WHEELED_DEVICE", "WHEELED_RIDER",
    ),
    AgentType.BACKGROUND: (
        "SIGN", "STOP_SIGN", "BOLLARD", "CONSTRUCTION_CONE", "CONSTRUCTION_BARREL",
        "MESSAGE_BOARD_TRAILER", "TRAFFIC_LIGHT_TRAILER", "MOBILE_PEDESTRIAN_CROSSING_SIGN",
        "ANIMAL", "DOG",
    ),
}  # fmt: skip
_TYPE_OF = {category: kind for kind, names in _CATEGORIES.items() for category in names}


def agent_type(category: str) -> AgentType:
    """Agent type of an Argoverse 2 sensor category."""
    if category not in _TYPE_OF:
        raise ValueError(f"unknown Argoverse 2 category {category!r}")
    return _TYPE_OF[category]
