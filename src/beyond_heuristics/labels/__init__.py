"""Event tables and the label rules. `generate` needs RefAV; reading labels does not."""

from .event_table import ON_ROAD, EventTable
from .parameters import check_label_parameters, label_parameters, save_label_parameters

__all__ = [
    "ON_ROAD", "EventTable", "check_label_parameters", "label_parameters", "save_label_parameters",
]  # fmt: skip
