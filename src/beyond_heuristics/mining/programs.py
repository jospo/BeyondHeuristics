"""Run RefAV programs with one of our detectors."""

import inspect
from dataclasses import dataclass
from pathlib import Path

import refAV.atomic_functions as refav
import refAV.paths
from refAV.utils import cache_manager, create_mining_pkl

from ..predicates import PAIR_PREDICATES
from .detectors import Detector, EventDetector


class DetectorError(RuntimeError):
    """An error in our code, as opposed to an error in the program or in RefAV."""


@dataclass(frozen=True)
class ProgramResult:
    log_id: str
    description: str
    error: str | None  # of the program itself; its result is saved as "nothing found"


def configure_refav(sensor_root: Path) -> None:
    """Tell RefAV where the Argoverse 2 sensor dataset (with its splits) is."""
    refAV.paths.AV2_DATA_DIR = Path(sensor_root)
    cache_manager.set_num_processes(1)


def run_program(
    program: str, description: str, log_dir: Path, output_dir: Path, detector: Detector
) -> ProgramResult:
    """Execute a program on one log and save its result as RefAV does.

    Args:
        program: Python code that ends with a call of ``output_scenario``.
        description: the prompt the program was written for.
        log_dir: folder with the ``sm_annotations.feather`` of the tracks.
        output_dir: the result goes to ``<output_dir>/<log>/<description>_predictions.pkl``.
        detector: answers ``turning``, ``changing_lanes`` and ``being_crossed_by``.
    """
    cache_manager.clear_all()
    names = {name: value for name, value in vars(refav).items() if not name.startswith("_")}
    names.update(_detector_functions(detector))
    names.update(log_dir=log_dir, output_dir=output_dir, description=description)
    error = None
    try:
        exec(program, names)
    except DetectorError:
        raise
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
        create_mining_pkl(description, {}, log_dir, output_dir)
    return ProgramResult(log_dir.name, description, error)


def _detector_functions(detector: Detector) -> dict:
    """The three functions under their RefAV names, with our own errors marked as such."""

    def guard(function):
        def call(*args, **kwargs):
            _check_arguments(function.__name__, args, kwargs)
            try:
                return function(*args, **kwargs)
            except Exception as exception:
                raise DetectorError(f"{function.__name__} failed") from exception

        call.__name__ = function.__name__
        call.__signature__ = inspect.signature(function)
        return call

    functions = (detector.turning, detector.changing_lanes, detector.being_crossed_by)
    return {function.__name__: guard(function) for function in functions}


def _check_arguments(name: str, args: tuple, kwargs: dict) -> None:
    """Raise the error of a wrong call, which is a mistake in the program."""
    call = inspect.signature(getattr(EventDetector, name)).bind(None, *args, **kwargs)
    call.apply_defaults()
    if name == "being_crossed_by":
        directions = [predicate.refav_direction for predicate in PAIR_PREDICATES]
        if call.arguments["direction"] not in directions:
            raise ValueError(f"direction must be one of {directions}")
