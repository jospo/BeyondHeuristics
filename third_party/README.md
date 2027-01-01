# RefAV

We use [RefAV](https://github.com/CainanD/RefAV) (MIT license) at commit `5c5be64` with
`refav.patch`. `scripts/setup_refav.sh` downloads, patches and installs it.

The patch
- fixes three errors: the lane boundary direction in `changing_lanes` for left lane changes, and
  the normalisation of direction vectors in `heading_toward` and `heading_in_relative_direction_to`;
- reads the files and the map of a log once instead of in every function call;
- stops with an error if a log has no evaluation timestamps, instead of guessing them;
- adds a `pyproject.toml`, so that RefAV can be installed.

All rows of our tables, including the RefAV baseline, use the patched version. In addition, the
RefAV baseline keeps turns and lane changes only for vehicles and cyclists on the road, like our
model does (see `RefAVDetector`).

The RefAV baseline with and without these changes (HOTA-Temporal / HOTA-Track / LB / TS):

| RefAV baseline | Ground truth | Le3DE2E | S+A | V+A |
|---|---|---|---|---|
| as in our tables | 59.7 / 62.4 / 79.2 / 66.5 | 27.5 / 38.2 / 67.4 / 41.1 | 32.6 / 39.7 / 68.0 / 43.0 | 30.2 / 36.4 / 67.8 / 42.3 |
| without the three fixes | 60.2 / 62.8 / 79.1 / 66.9 | 27.5 / 38.5 / 65.9 / 41.2 | 32.6 / 39.8 / 66.4 / 43.0 | 30.6 / 36.5 / 67.0 / 42.4 |
| also without the road filter | 60.3 / 63.1 / 80.3 / 67.1 | 27.4 / 38.4 / 67.4 / 41.2 | 31.9 / 37.5 / 68.1 / 42.5 | 29.4 / 34.2 / 67.5 / 42.0 |
