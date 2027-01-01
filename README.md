# Beyond Heuristics

Code for **"Beyond Heuristics: Learning Spatio-Temporal Action Predicates for Robust Driving
Scenario Mining"** (WACV 2027).

[Installation](#installation) · [Checkpoints](#checkpoints) · [Data](#data) ·
[Scenario mining](#scenario-mining) · [Training](#training) · [Results](#results) ·
[Poster](docs/poster.pdf) · [Citation](#citation)

![An LLM turns the query into a program. Our model encodes tracks and map once per log and scores all predicates. The program runs on these scores and returns the matching agents and times.](docs/method.png)

Language-guided scenario mining turns a text query into a program over predicates such as
`turning` or `being_crossed_by`. These predicates are usually hand-written rules, which are
brittle on noisy tracks. We train one model that predicts eight of them from tracks and the map, and
use it in place of the rules in [RefAV](https://github.com/CainanD/RefAV). The programs stay unchanged.

| Predicates | Meaning | RefAV function |
|---|---|---|
| `turning_left`, `turning_right` | an agent turns | `turning` |
| `lane_change_left`, `lane_change_right` | an agent changes its lane | `changing_lanes` |
| `crossing_front`, `crossing_behind` | the actor crosses in front of or behind the reference agent | `being_crossed_by`, `forward` / `backward` |
| `passing_left`, `passing_right` | the actor passes the reference agent on that side | `being_crossed_by`, `left` / `right` |

## Installation

Python 3.10 or newer is required, and a CUDA GPU is recommended. If your GPU driver is not recent,
first install a [PyTorch build](https://pytorch.org/get-started/previous-versions/) that supports it.
We tested PyTorch 2.10 on a GPU and 2.14 on a CPU.

```bash
git clone https://github.com/jospo/BeyondHeuristics.git
cd BeyondHeuristics
pip install -e ".[train,dev]"
bash scripts/setup_refav.sh   # downloads RefAV at a fixed version and applies our patch
pytest                        # small made-up scenes, needs no dataset
```

[third_party/README.md](third_party/README.md) lists what the RefAV patch changes.

## Checkpoints

The six models of the paper are attached to the
[v1.0 release](https://github.com/jospo/BeyondHeuristics/releases/tag/v1.0): `ours` is trained with
tracker noise, `clean` without, each with seeds 1234, 2333 and 4242. The examples below use this one:

```bash
mkdir -p checkpoints
wget -P checkpoints \
    https://github.com/jospo/BeyondHeuristics/releases/download/v1.0/ours_seed2333.pt
```

Each file also contains the thresholds for scenario mining.

## Data

The code needs the ego poses and maps of the Argoverse 2 Sensor dataset, but no images or lidar
([s5cmd](https://github.com/peak/s5cmd) is a fast S3 client):

```bash
for split in train val; do
  for files in "map/*" "city_SE3_egovehicle.feather"; do
    s5cmd --no-sign-request cp "s3://argoverse/datasets/av2/sensor/$split/*/$files" \
        data/argoverse2/sensor/$split/
  done
done
s5cmd --no-sign-request cp "s3://argoverse/tasks/scenario_mining/*" data/downloads/
```

Then write the ground-truth tracks and the labels of the benchmark:

```bash
python scripts/prepare_data.py ground-truth --sensor-root data/argoverse2/sensor \
    --annotations data/downloads/scenario_mining_val_annotations.feather \
    --pairs benchmark/log_prompt_pairs_val.json --labels data/benchmark_labels_val.pkl \
    --output data/tracks/ground_truth/val
python scripts/prepare_data.py ground-truth --sensor-root data/argoverse2/sensor \
    --annotations data/downloads/scenario_mining_train_annotations.feather \
    --output data/tracks/ground_truth/train
```

Tracker output uses the format of the Argoverse 2 tracking challenge. Le3DE2E is
[available from the RefAV authors](https://huggingface.co/datasets/CainanD/AV2_Tracker_Predictions):

```bash
python scripts/prepare_data.py tracker --sensor-root data/argoverse2/sensor \
    --predictions data/downloads/Le3DE2E_tracking_predictions_val.pkl --output data/tracks/le3de2e/val
```

**Our labels** for all 850 training and validation logs are attached to the release, so they do not
have to be generated:

```bash
wget -P data/downloads https://github.com/jospo/BeyondHeuristics/releases/download/v1.0/labels.zip
unzip data/downloads/labels.zip -d data   # data/labels/{train,val}
```

Each log is one table with the columns `predicate`, `track`, `reference` (pairs only) and
`timestamps_ns`; `labels.EventTable` reads it. `scripts/generate_labels.py` creates the same labels
from the tracks.

Crossing and passing follow the rule of RefAV's `being_crossed_by`, but last at most 1 s before and after
the actor passes the edge of the reference agent's path, and all actors are checked in the requested
direction.

## Scenario mining

```bash
python scripts/mine_scenarios.py --method model --checkpoint checkpoints/ours_seed2333.pt \
    --tracks data/tracks/le3de2e/val --sensor-root data/argoverse2/sensor --output outputs/ours_le3de2e
python scripts/evaluate_mining.py --results outputs/ours_le3de2e --labels data/benchmark_labels_val.pkl
```

| `--method` | Row in the paper |
|---|---|
| `refav` | Heuristic (RefAV) |
| `teacher` | Heuristic (teacher): the rules that create our training labels |
| `model` | clean or ours, depending on the checkpoint |
| `model-union`, `model-replace` | ours + union / replace extent |

`benchmark/` contains the 446 log-prompt pairs that use at least one of our predicates, and their
RefAV programs. A program that fails counts as an empty result; `failed_programs.json` lists them.
One of the published programs always fails, in RefAV's own code; it covers 7 of the 446 pairs.

## Frame-level evaluation

```bash
python scripts/evaluate_frames.py --checkpoint checkpoints/ours_seed2333.pt \
    --truth data/tracks/ground_truth/val --labels data/labels/val \
    --sensor-root data/argoverse2/sensor --output outputs/frames_gt
```

This selects the threshold of every predicate family on ground truth. To evaluate a tracker with them:

```bash
python scripts/evaluate_frames.py --checkpoint checkpoints/ours_seed2333.pt \
    --truth data/tracks/ground_truth/val --labels data/labels/val --tracks data/tracks/le3de2e/val \
    --thresholds outputs/frames_gt/thresholds.json \
    --sensor-root data/argoverse2/sensor --output outputs/frames_le3de2e
```

Use a separate output folder for every checkpoint and tracker. `--method teacher` instead of
`--checkpoint` evaluates the teacher.

## Training

Training starts from the public EMP-M weights (`empm.ckpt`) of
[EMP](https://github.com/a-pru/emp); save them as `checkpoints/empm.ckpt`.

```bash
python scripts/train.py --config-name ours seed=2333    # with tracker noise
python scripts/train.py --config-name clean seed=2333   # without
```

A new checkpoint (`model.pt`) has default thresholds. Select its own on ground truth:

```bash
python scripts/evaluate_frames.py --checkpoint outputs/train_ours_seed2333/model.pt \
    --truth data/tracks/ground_truth/val --labels data/labels/val \
    --sensor-root data/argoverse2/sensor --output outputs/train_ours_seed2333/frames_gt
python scripts/select_thresholds.py --checkpoint outputs/train_ours_seed2333/model.pt \
    --frames outputs/train_ours_seed2333/frames_gt --tracks data/tracks/ground_truth/val \
    --sensor-root data/argoverse2/sensor --labels data/benchmark_labels_val.pkl \
    --output outputs/train_ours_seed2333/selected
```

and use `outputs/train_ours_seed2333/selected/model.pt` for scenario mining. Turning and lane change take the
threshold with the best frame-level F1. Crossing and passing share one of ten values: the one with the best
HOTA-Temporal, averaged over the pairs whose program asks for them. The command uses all logs. For the
paper, the choice for scenario mining was cross-validated on ground truth, with 50 random two-fold splits of the
logs. No predicate threshold is fitted on tracker output.

The labels of the validation split are needed as well. A run takes 50 epochs and fits on a GPU with
24 GB. The turning and lane-change predicates are trained and evaluated only for vehicles and
cyclists on the road.

## Parameters

Every output folder says how it was made:

| File | Contents |
|---|---|
| `parameters.json` of the labels | for every predicate the RefAV function it stands for and the settings of its rule, such as the reach of 10 m for crossings |
| `parameters.json` of a mining run | method, tracks, checkpoint, and for every predicate the label settings, threshold and extension |
| checkpoint | thresholds and the settings of the labels it was trained with |

The settings of the label rules are in `labels/parameters.py`. Training and evaluation stop if the labels were
made with other settings; new settings need a new label folder and a new model.

A model has one output per predicate and does not read the arguments of a call. RefAV programs can call
`being_crossed_by` with arguments, which are applied to the detected events:

| Argument | Effect with our models and the teacher |
|---|---|
| `direction` | selects the predicate: crossing in front or behind, passing left or right |
| `in_direction` | keeps actors that move in this direction |
| `forward_thresh` | keeps crossings within this distance; more than 10 m has no effect, because the labels end there |
| `lateral_thresh` | none; the labels define when a crossing starts and ends |

## Results

All values are computed with this code. Clean and ours are means over three seeds. S+A is
SAFDNet+AB3DMOT, V+A is VoxelNeXt+AB3DMOT.

**Scenario mining** (Table 2): HOTA-Temporal / HOTA-Track / LB / TS, where LB is the `Log F1` and TS the
`Timestamp F1` of `evaluate_mining.py`. All values equal those in the
paper, except for the teacher on ground truth (paper: 45.8 / 60.2 / 78.5 / 58.7).
The teacher here follows the same lane-change rule as the released labels: no lane change while an agent turns.

| Method | Ground truth | Le3DE2E | S+A | V+A |
|---|---|---|---|---|
| Heuristic (RefAV) | 59.7 / 62.4 / 79.2 / 66.5 | 27.5 / 38.2 / 67.4 / 41.1 | 32.6 / 39.7 / 68.0 / 43.0 | 30.2 / 36.4 / 67.8 / 42.3 |
| Heuristic (teacher) | 46.2 / 60.6 / 78.6 / 59.3 | 29.5 / 41.5 / 65.7 / 45.4 | 31.3 / 44.4 / 69.0 / 46.3 | 28.8 / 41.5 / 65.0 / 43.8 |
| clean | 42.0 / 58.6 / 78.9 / 56.3 | 28.2 / 42.9 / 72.1 / 47.3 | 33.8 / 45.6 / 74.7 / 53.5 | 31.6 / 44.0 / 74.3 / 51.6 |
| ours | 42.7 / 59.2 / 78.8 / 56.8 | 32.1 / 45.0 / 75.4 / 52.6 | 34.9 / 46.4 / 74.0 / 53.9 | 33.2 / 45.4 / 74.0 / 52.8 |
| ours + union extent | 49.7 / 59.1 / 79.2 / 61.6 | 33.4 / 44.8 / 71.6 / 51.5 | 37.2 / 46.5 / 74.3 / 55.5 | 36.2 / 45.3 / 74.1 / 55.0 |
| ours + replace extent | 53.5 / 59.3 / 79.5 / 64.0 | 32.7 / 44.4 / 70.3 / 50.1 | 34.7 / 45.4 / 72.0 / 49.3 | 34.0 / 44.0 / 71.9 / 49.8 |

**Frame level** (Table 1): F1 on the released labels, with the value of the paper in parentheses.

| Tracks | Method | Turning | Lane change | Crossing | Passing |
|---|---|---|---|---|---|
| Ground truth | clean | .73 (.73) | .66 (.62) | .57 (.57) | .78 (.78) |
| | ours | .73 (.73) | .67 (.63) | .59 (.59) | .78 (.78) |
| Le3DE2E | teacher | .31 (.31) | .58 (.64) | .57 (.56) | .76 (.76) |
| | clean | .53 (.50) | .46 (.37) | .36 (.36) | .54 (.54) |
| | ours | .71 (.67) | .62 (.54) | .52 (.52) | .74 (.74) |
| S+A | teacher | .38 (.38) | .55 (.59) | .46 (.46) | .80 (.80) |
| | clean | .69 (.68) | .59 (.54) | .48 (.48) | .74 (.74) |
| | ours | .71 (.71) | .65 (.60) | .57 (.57) | .80 (.80) |
| V+A | teacher | .31 (.31) | .49 (.54) | .27 (.27) | .73 (.73) |
| | clean | .64 (.64) | .53 (.48) | .36 (.37) | .71 (.71) |
| | ours | .69 (.68) | .62 (.57) | .50 (.50) | .78 (.78) |

The teacher creates the labels, so it has an F1 of 1 on ground truth. Turning and lane change differ from
the paper because the released labels contain no lane change while an agent turns, and because the model
input for tracks with a wrong class was corrected.

**Retraining.** Means over three new training runs of ours with this code (seeds 1234, 2333 and 4242),
each with its own selected thresholds:

| Metric | Ground truth | Le3DE2E | S+A | V+A |
|---|---|---|---|---|
| Turning, F1 | .72 | .70 | .70 | .68 |
| Lane change, F1 | .66 | .62 | .63 | .61 |
| Crossing, F1 | .61 | .55 | .59 | .51 |
| Passing, F1 | .81 | .78 | .83 | .81 |
| HOTA-Temporal / HOTA-Track / LB / TS | 41.9 / 59.1 / 78.5 / 56.6 | 31.9 / 44.7 / 72.1 / 49.4 | 34.4 / 45.9 / 74.0 / 53.4 | 33.1 / 45.0 / 74.3 / 53.0 |

Compared with the published checkpoints, crossing and passing are better at frame level, and turning and
lane change are equal or about .01 lower. Scenario mining is at the same level or slightly lower; on Le3DE2E, LB and
TS are about 3 points lower. The scorer selects a confidence cut-off for the tracks by HOTA and computes LB
and TS with it, so these two can change by several points between training runs.

## Code

```
src/beyond_heuristics/
  predicates.py   the eight predicates
  scene/          tracks and map of a log
  labels/         rules that create the labels; also used as teacher
  data/           model input, tracker noise, training windows
  model/          encoder, heads, checkpoint format
  training/       loss and training step
  inference/      scores for all predicates of a log
  mining/         scores to events, detectors, RefAV programs
  evaluation/     scenario mining and frame-level metrics
```

To mine with your own predicate model, implement the `Detector` interface in `mining/detectors.py`.

## Differences from the paper

The published checkpoints are the ones evaluated in the paper. Some details of the code differ from
the text:

- **RefAV baseline.** It includes the fixes of our patch and, for turning and lane changes, the
  same road filter as our model.
  [third_party/README.md](third_party/README.md) lists its scores without them.
- **Crossing extension.** Crossing events are extended by 4 s as in the paper. The value was derived
  from the median gap to RefAV's intervals (3.8 s) on an earlier version of the labels.
- **Minor correctness fixes** in the training code. Newly trained models therefore differ slightly from the
  published checkpoints (see Retraining in [Results](#results)).

## Coming soon

- The tracks of SAFDNet+AB3DMOT and VoxelNeXt+AB3DMOT, which we created for the validation split.
- Events of further RefAV functions, such as `stationary` and `following`, mined on the same logs,
  and training on any of these predicates.
- Support for datasets in the [123D](https://github.com/kesai-labs/py123d) format.
- Support and mined data for the Argoverse 2 Motion Forecasting dataset.

## Citation

```bibtex
@inproceedings{spoecklberger2027beyond,
  title     = {Beyond Heuristics: Learning Spatio-Temporal Action Predicates for Robust Driving
               Scenario Mining},
  author    = {Sp{\"o}cklberger, Johannes and Prutsch, Alexander and Mali{\'c}, Du{\v{s}}an and
               Fruhwirth-Reisinger, Christian and Possegger, Horst},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

The code is released under the [BSD 3-Clause License](LICENSE) and builds on
[EMP](https://github.com/a-pru/emp). RefAV has an MIT license.

Argoverse 2 (© 2021 Argo AI, LLC) is licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Files derived from it, such
as our checkpoints, labels and tracks, and the camera images in the figures are shared under the same
license, for non-commercial use.
