# neuroseg

Detection of neuronal cell bodies in 2D+t calcium imaging, comparing temporal
and morphological evidence.

![The two kinds of evidence, on one recording](figures/overview.png)

One recording (`02.00`, 8000 frames), shown on a 160 px crop so that
individual cells are legible. Reading left to right:

- **Mean image.** Average the movie over time and a neuron is an object,
  a ring of cytoplasm around a dark nucleus. This is what a segmentation model
  such as Cellpose reads, and a neuron looks the same in it whether or not it
  ever fired.
- **Correlation map.** Give each pixel its average correlation with its
  neighbours and a neuron lights up, because the pixels of one cell brighten
  and dim together while neuropil does not. This is what the temporal detector
  reads. Compare it with the panel to its left: many cells visible there are
  dark here. Those are the silent ones, and they are invisible to this kind of
  evidence.
- **The two detectors' output**, each against the expert labels (dashed).
- **The traces below** are the ΔF/F of six labelled neurons over the whole
  recording, numbered 1 to 6 in the first panel, quietest first. They span
  the range of peak amplitude rather than showing the loudest, and they are
  the evidence the correlation map is built from.

That difference between the first two panels is the subject of this
repository: the two sources are blind in opposite ways, and the question is
what each contributes and whether combining them helps.

Regenerate the figure with `python scripts/make_figures.py --overview`.

## Overview

Calcium imaging records images over time, so there are two independent sources
of evidence that a neuron sits at a given location: how it looks in a summary
image, and how its pixels fluctuate over time.

- **Correlation** detection uses only the fluctuation, so it is blind to
  silent cells.
- **Cellpose** uses only the appearance, so it is blind to activity.

This repository runs both and scores them against Neurofinder ground truth,
then uses four controlled experiments to ask where each detector's evidence
actually comes from.

**To check the results, see [docs/reproduce.md](docs/reproduce.md).** Every number below
is printed by a handful of commands that read the experiment log committed
here: no GPU, no data download, a few minutes.

## Results

Reported on 18 recordings; each analysis names the one it excludes and why.

| Question | Finding |
|---|---|
| Does fusing the two kinds of evidence detect more neurons? | Not reliably: **+0.020 F1 [-0.012, +0.052]** over the better single detector, better on 10 of 18. It does help on the four held-out labs, **+0.114 [+0.084, +0.164]**, 4 of 4. |
| Are the two detectors redundant, then? | No. Requiring shape overlap rather than proximity, the correlation map keeps **44.9%** of its score against Cellpose's **81.2%**. Temporal evidence localises neurons; morphological evidence delineates them. |
| When is temporal evidence worth reading at all? | When the recording contains events to read. Observed events per neuron per 1000 frames predicts the temporal detector's F1 at **r = +0.73** (p = 0.0005), and still does with trace noise partialled out (**+0.75**), so it is activity rather than image quality. Recording length alone does not (r = +0.46). |
| Is Cellpose's bias towards active neurons intrinsic? | No, it is inherited from the projection it reads. A more activity-sensitive projection makes it **+0.369 [+0.228, +0.548]** more biased, on 18 of 18, while the temporal detector moves by exactly **+0.000**. |
| Does motion damage the two differently? | Motion costs the temporal detector more under both components (**+11.7%** jitter, **+11.5%** drift at 4 px, above a resampling control), but jitter and drift do not separate as predicted. |
| Does any of this hold outside Neurofinder? | Partly, and less than it first looked. On a labelled zebrafish recording Cellpose scores 0.765 and the correlation map 0.169 at precision 0.881, but that deposit's labels were produced by a Cellpose-based workflow, so they cannot settle whether morphological evidence transfers. What does survive: the fusion model extrapolates, predicting **-0.149** against an observed **-0.147**, and the recording exposes a restricted range the benchmark hides. See [docs/external.md](docs/external.md). |
| Does denoising help the temporal detector specifically? | Not answered. The denoiser raised background neighbour-correlation from **0.03 to 0.81**, flattening the map the temporal detector reads. Measured directly with `scripts/check_denoised.py` rather than inferred from the score drop. |

## Setup

```bash
git clone https://github.com/shaizalyasin/neuroseg.git
cd neuroseg
pip install -r requirements.txt            # the pipeline, including cellpose
pip install -r requirements-analysis.txt   # only to check the results
```

The second list is about 100 MB. The first adds cellpose, and with it torch
and the CUDA stack, roughly 3 GB, needed only to run detection.

Paths are not hardcoded, because the data root differs between the cluster and
local development:

```bash
export NEUROSEG_DATA=$WORK/neuroseg/data      # defaults to ./data
export NEUROSEG_OUTPUT=$WORK/neuroseg/output  # defaults to ./results
```

Datasets are the 19 labelled Neurofinder training series. A series is named by
number (`02.00`); both the flat and the doubled-up directory layouts are
handled.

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

- `--max-frames` is not a neutral knob. Correlation quality depends on the
  number of timepoints, so a short movie handicaps the temporal method
  specifically. Use the same cap for every condition being compared, and full
  length for final results.
- `--projection mean` keeps the morphology channel activity-blind. `max`
  brightens active cells, which would make Cellpose partly activity-dependent
  and confound H3.

## Preprocessing

Motion correction, then dF/F, then background subtraction, frozen across all
conditions.

Background subtraction runs *after* dF/F. Subtracting a blurred copy first
centres the data near zero and makes it partly negative, and dF/F then divides
by a negative baseline: measured on `02.00`, F0 came out at -155 and 64% of
the output pinned to the lower bound.

The dF/F baseline is the 10th percentile per pixel over the whole recording,
taken after averaging each pixel over `--dff-window-seconds`. The smoothing is
what makes a low percentile usable: 24.6% of raw values in this data are
exactly 0, so the unsmoothed 10th percentile is 0 for 97% of pixels. The
result is not clipped.

Per-neuron activity is not read off that stack. A single pixel in a single
frame is shot-noise dominated here, so traces are extracted as raw ROI means
and converted with `src.traces.trace_dff`, where spatial averaging makes the
baseline well defined.

## Scoring

The headline metric reproduces the Neurofinder benchmark: one-to-one matching
on region centres, greedy in ground-truth order, 5 px threshold, reported as
precision, recall and F1 plus pixel-level inclusion and exclusion. IoU-matched
F1 at 0.5 and 0.3 is reported alongside as a secondary convention.

The `neurofinder` package is not installable under numpy 2, since it imports
the removed `numpy.NaN`, so its algorithm is reimplemented in
[src/evaluate.py](src/evaluate.py). The reimplementation was verified against
the real package on 14 cases built from real ground truth, agreeing to within
4.4e-16; those expected values are pinned in
[tests/test_evaluate.py](tests/test_evaluate.py).

Pixel metrics such as Dice and mean IoU are deliberately not reported: a model
that fuses a cluster of neurons into one blob scores well on them while
detecting the wrong number of cells. The task is instance detection.

## Splits

Splits are by **lab**, not by series: `00.xx` and `02.xx` are both Svoboda, so
a split on series number would put the same prep and optics on both sides.
Training is Svoboda; Hausser, Losonczy and Harvey are held out. `04.01` runs
at 3 Hz against 7-8 Hz elsewhere and is excluded from pooled results.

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

Bulk artefacts, meaning overlays, trace plots and per-neuron tables, go to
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
│   ├── imagej_roi.py           # Fiji .roi labels as regions
│   ├── traces.py               # trace extraction, SNR
│   ├── visualize.py            # overlays and trace plots
│   └── segment/
│       ├── correlation.py      # temporal evidence
│       └── cellpose.py         # morphological evidence
├── scripts/
│   ├── preflight.py            # check everything before queueing jobs
│   ├── analyse_hypotheses.py   # fusion, and activity slopes
│   ├── analyse_division.py     # what survives when shape counts
│   ├── check_evidence.py       # what predicts the temporal detector
│   ├── run_external.py         # recordings outside Neurofinder
│   ├── check_projection.py     # where the activity bias comes from
│   ├── analyse_perturbation.py # the motion sweep
│   ├── denoise.py              # train a denoiser, write the movie
│   ├── analyse_denoise.py      # raw against denoised, paired
│   ├── check_denoised.py       # is a denoised movie still the recording?
│   ├── analyse_neurons.py      # per-neuron detection and activity table
│   └── check_determinism.py    # verify seeds change nothing
├── jobs/                       # SLURM scripts for the cluster
├── experiments/                # the log: one config, metrics and neuron
│                               # table per run, tracked in git
├── docs/
└── tests/
```

Cellpose 4.x ignores `model_type` and always loads its single `cpsam` model,
so earlier log rows recording `cp_model=cyto3` were in fact `cpsam` runs.

## Checks

```bash
python scripts/preflight.py   # datasets, packages, paths, splits
python -m pytest -q           # unit tests
python -m ruff check .        # lint, configured in pyproject.toml
```

Run `scripts/preflight.py` before submitting any cluster job. It fails loudly
on a missing dataset or a broken environment rather than letting every job
discover the same problem an hour in.

## Figures

```bash
python scripts/make_figures.py              # from the log, seconds, no data
python scripts/make_figures.py --overview   # adds the panel above, needs data
```

Figures are written to [figures/](figures/) and are never edited by hand. The
hypothesis figures import their numbers from the analysis scripts that print
them, so a figure and the table it illustrates cannot drift apart. The
overview panel is the one exception that needs the raw data, because the log
stores scores and per-neuron match lists but not pixels.

## Documentation

[docs/index.md](docs/index.md): [reproducing the
results](docs/reproduce.md), [data](docs/data.md),
[pipeline](docs/pipeline.md), [metrics](docs/metrics.md),
[experiments](docs/experiments.md) and [external
recordings](docs/external.md).

The SLURM scripts used on NHR@FAU TinyGPU are in [jobs/](jobs/); each one
states at the top what it runs and why.

## References

- Correlation method: https://orgerlab.org/wp-content/uploads/2016/12/2016-Correlating.pdf
- Cellpose: https://github.com/MouseLand/cellpose
- Neurofinder benchmark: http://neurofinder.codeneuro.org
- Matching criterion and reference scores: HNCcorr, arXiv:1703.01999

## Citation

If you use or refer to this work, cite it with the metadata in
[CITATION.cff](CITATION.cff). GitHub reads that file, so the "Cite this
repository" button on the repository page gives the same entry in BibTeX or
APA.

## Licence

All rights reserved, see [LICENSE](LICENSE). The repository may be read, and
the code run unmodified to reproduce the results; anything beyond that needs
permission. The datasets are not covered by it and keep their own terms.
