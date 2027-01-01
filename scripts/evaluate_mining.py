"""Score the results of `mine_scenarios.py` against the benchmark labels.

Example:
    python scripts/evaluate_mining.py --results outputs/ours --labels data/benchmark_labels_val.pkl
"""

import argparse
import json
import pickle
from pathlib import Path

from beyond_heuristics.evaluation import center_ego_boxes, load_results, score

BENCHMARK = Path(__file__).parents[1] / "benchmark"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, required=True, help="output of mine_scenarios.py")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=BENCHMARK / "log_prompt_pairs_val.json")
    options = parser.parse_args()

    pairs = json.loads(options.pairs.read_text())
    predictions = load_results(options.results / "results", pairs)
    with open(options.labels, "rb") as file:
        labels = pickle.load(file)
    missing = predictions.keys() - labels.keys()
    if missing:
        parser.error(f"{len(missing)} pairs have no labels, for example {sorted(missing)[0]}")
    labels = {key: labels[key] for key in predictions}
    center_ego_boxes(predictions, labels)
    metrics = score(predictions, labels, options.results / "evaluation")
    (options.results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for name, value in metrics.items():
        print(f"{name:14s} {100 * value:5.1f}")


if __name__ == "__main__":
    main()
