"""Label all logs of a folder with ``<log>/sm_annotations.feather``.

Example:
    python scripts/generate_labels.py --tracks data/tracks/ground_truth/train \
        --sensor-root data/argoverse2/sensor --output data/labels/train
"""

import argparse
from pathlib import Path

from beyond_heuristics.labels import save_label_parameters
from beyond_heuristics.labels.generate import label_log
from beyond_heuristics.mining import configure_refav
from beyond_heuristics.parallel import run_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--sensor-root", type=Path, required=True, help="Argoverse 2 sensor data")
    parser.add_argument(
        "--output", type=Path, required=True, help="<log>.parquet and parameters.json"
    )
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()

    options.output.mkdir(parents=True, exist_ok=True)
    logs = sorted(path.parent for path in options.tracks.glob("*/sm_annotations.feather"))
    if not logs:
        parser.error(f"no logs in {options.tracks}")
    save_label_parameters(options.output)
    missing = [log for log in logs if not (options.output / f"{log.name}.parquet").exists()]
    if len(missing) < len(logs):
        print(f"{len(logs) - len(missing)} logs already have labels in {options.output}; "
              "delete them if the tracks changed")  # fmt: skip
    run_parallel(save_labels, [(log, options) for log in missing], options.workers, "Logs")


def save_labels(log_dir: Path, options: argparse.Namespace) -> None:
    configure_refav(options.sensor_root)
    label_log(log_dir).save(options.output / f"{log_dir.name}.parquet")


if __name__ == "__main__":
    main()
