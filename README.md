# neuroseg

Detection of neuronal cell bodies in 2D+t calcium imaging, comparing temporal and
morphological evidence.

## Overview

Calcium imaging records images over time, so there are two independent sources of
evidence that a neuron sits at a given location: how it looks in a summary image, and
how its pixels fluctuate over time.

- **Correlation** detection uses only the fluctuation, so it is blind to silent cells.
- **Cellpose** uses only the appearance, so it is blind to activity.

This repository runs both and scores them against Neurofinder ground truth. It is the
basis for three questions: whether combining the two kinds of evidence detects more
neurons than either alone, how each degrades as motion increases, and whether
correlation detection is biased towards active neurons.

## Setup

```bash
git clone https://github.com/shaizalyasin/neuroseg.git
cd neuroseg
pip install -r requirements.txt
```

Paths are not hardcoded, because the data root differs between the cluster and local
development:

```bash
export NEUROSEG_DATA=$WORK/neuroseg/data      # defaults to ./data
export NEUROSEG_OUTPUT=$WORK/neuroseg/output  # defaults to ./results
```

Datasets are the 19 labelled Neurofinder training series. A series is named by number
(`02.00`); both the flat and doubled-up directory layouts are handled.

## Usage

```bash
# Baseline, both methods, on the development series
python main.py --series 02.00

# Development run on a frame cap (see the warning below)
python main.py --series 02.00 --max-frames 500

# One method, on a held-out lab
python main.py --series 03.00 --method correlation
```

### Key arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--series` | Neurofinder series name (`02.00`) or path | `02.00` |
| `--method` | `correlation`, `cellpose`, or `both` | `both` |
| `--max-frames` | Cap frames. **Development only** | all |
| `--projection` | Projection Cellpose sees: `mean` or `max` | `mean` |
| `--dff-window-seconds` | dF/F baseline smoothing, in seconds | `4.0` |
| `--background-stage` | `after_dff`, `before_dff` or `none` | `after_dff` |
| `--dff-baseline` | `smoothed`, `global` or `sliding` | `smoothed` |
| `--cp-diameter` | Expected neuron diameter in px, auto if unset | `None` |
| `--gpu` | Run Cellpose on GPU | `False` |
| `--seed` | Random seed, recorded in the log | `0` |

Two arguments are not free choices:

- `--max-frames` is not a neutral knob. Correlation quality depends on the number of
  timepoints, so a short movie handicaps the temporal method specifically. Use the same
  cap for every condition being compared, and full length for final results.
- `--projection mean` keeps the morphology channel activity-blind. `max` brightens
  active cells, which would make Cellpose partly activity-dependent and confound H3.

## Preprocessing

Motion correction, then dF/F, then background subtraction, frozen across all
conditions.

Background subtraction runs *after* dF/F. Subtracting a blurred copy first centres the
data near zero and makes it partly negative, and dF/F then divides by a negative
baseline: measured on `02.00`, F0 came out at -155 and 64% of the output pinned to the
lower bound.

The dF/F baseline is the 10th percentile per pixel over the whole recording, taken
after averaging each pixel over `--dff-window-seconds`. The smoothing is what makes a
low percentile usable: 24.6% of raw values in this data are exactly 0, so the
unsmoothed 10th percentile is 0 for 97% of pixels. The result is not clipped.

Per-neuron activity is **not** read off that stack. A single pixel in a single frame is
shot-noise dominated here, so traces are extracted as raw ROI means and converted with
`src.traces.trace_dff`, where spatial averaging makes the baseline well defined.

## Scoring

The headline metric reproduces the Neurofinder benchmark: one-to-one matching on region
centres, greedy in ground-truth order, 5 px threshold, reported as precision, recall and
F1 plus pixel-level inclusion and exclusion. IoU-matched F1 at 0.5 and 0.3 is reported
alongside as a secondary convention.

The `neurofinder` package is not installable under numpy 2 (it imports the removed
`numpy.NaN`), so its algorithm is reimplemented in [src/evaluate.py](src/evaluate.py).
The reimplementation was verified against the real package on 14 cases built from real
ground truth, agreeing to within 4.4e-16; those expected values are pinned in
[tests/test_evaluate.py](tests/test_evaluate.py).

Pixel metrics such as Dice and mean IoU are deliberately not reported: a model that
fuses a cluster of neurons into one blob scores well on them while detecting the wrong
number of cells. The task is instance detection.

## Splits

Splits are by **lab**, not by series: `00.xx` and `02.xx` are both Svoboda, so a split
on series number would put the same prep and optics on both sides. Training is Svoboda;
Hausser, Losonczy and Harvey are held out. `04.01` runs at 3 Hz against 7–8 Hz
elsewhere and is excluded from pooled results.

```bash
python -c "from src.splits import describe_splits; print(describe_splits())"
```

## Experiment log

Every run is logged in the repository, because the log is a deliverable:

```
experiments/
├── experiments.csv              one row per run
├── configs/config_<uid>.yaml    the config that reproduces that run
└── metrics/<uid>.json           full scores, including per-neuron match lists
```

Reproduce any logged run from its config alone:

```bash
python main.py --from-config experiments/configs/config_<uid>.yaml
```

The UID is collision-free, so concurrent cluster jobs cannot overwrite each
other, and `experiments.csv` is derived rather than appended to:

```bash
python -c "from src.logger import rebuild_experiments_csv as r; r()"
```

Bulk artefacts — overlays, trace plots, per-neuron tables — go to
`$NEUROSEG_OUTPUT` and stay out of git.

See [docs/experiments.md](docs/experiments.md) for the column reference and
for why seed spread is not used as the error bar.

## Project structure

```
neuroseg/
├── main.py                     # the pipeline: one run, one series
├── src/
│   ├── config.py               # data/output roots from the environment
│   ├── data_loading.py         # Neurofinder loader, frame rate from info.json
│   ├── data_preprocessing.py   # motion correction, background, dF/F
│   ├── regions.py              # region lists, label images, centroids
│   ├── evaluate.py             # centroid and IoU matched scoring
│   ├── splits.py               # lab-level splits
│   ├── fuse.py                 # the three fusion routes
│   ├── activity.py             # per-neuron activity and detection table
│   ├── logger.py               # per-run config and metrics
│   ├── traces.py               # trace extraction, SNR
│   ├── visualize.py            # overlays and trace plots
│   └── segment/
│       ├── correlation.py      # temporal evidence
│       └── cellpose.py         # morphological evidence
├── scripts/
│   ├── preflight.py            # check everything before queueing jobs
│   ├── analyse_neurons.py      # per-neuron detection and activity analysis
│   └── check_determinism.py    # verify seeds change nothing
├── jobs/                       # SLURM scripts for the cluster
├── experiments/                # the experiment log, tracked in git
├── docs/
└── tests/
```

Cellpose 4.x ignores `model_type` and always loads its single `cpsam` model, so earlier
log rows recording `cp_model=cyto3` were in fact `cpsam` runs.

## Checks

```bash
python scripts/preflight.py        # datasets, packages, paths, splits
python -m pytest tests     # unit tests
```

Run `scripts/preflight.py` before submitting any cluster job; it fails loudly on a
missing dataset or a broken environment rather than letting every job discover
the same problem an hour in.

## Documentation

[docs/index.md](docs/index.md) — [data](docs/data.md),
[pipeline](docs/pipeline.md), [metrics](docs/metrics.md),
[experiments](docs/experiments.md), and [docs/cluster.md](docs/cluster.md) for running
on NHR@FAU TinyGPU.

## References

- **Correlation method** — https://orgerlab.org/wp-content/uploads/2016/12/2016-Correlating.pdf
- **Cellpose** — https://github.com/MouseLand/cellpose
- **Neurofinder benchmark** — http://neurofinder.codeneuro.org
- **Matching criterion and reference scores** — HNCcorr, arXiv:1703.01999
