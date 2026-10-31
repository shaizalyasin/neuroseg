# Datasets and splits

All 19 labelled Neurofinder training series are used. Every one is mouse,
two-photon, cytoplasmic GCaMP. Confirmed from each series' `info.json`:

| Series | Lab | Region | Indicator | Rate | Neurons |
| --- | --- | --- | --- | --- | --- |
| 00.00–00.11 (12) | Svoboda | vS1 | GCaMP6s | 7 Hz | 317–499 |
| 01.00–01.01 (2) | Hausser | V1 | GCaMP6s | 7.5 Hz | 345–350 |
| 02.00–02.01 (2) | Svoboda | vS1 | GCaMP6s | 8 Hz | 178–197 |
| 03.00 (1) | Losonczy | dHPC CA1 | GCaMP6f | 7.5 Hz | 621 |
| 04.00–04.01 (2) | Harvey | hindlimb S1 / PPC | GCaMP6s | 6.75 / 3 Hz | 235–254 |

The `*.test` series have no public labels and are not used.

## Splits are by lab, not by series

Series number is not lab: `00.xx` and `02.xx` are **both Svoboda**. There are
four labs across five series numbers. Same lab means same preparation and
same optics, so a Svoboda-to-Svoboda split measures how well a method
generalises to another recording from the same rig, not to another lab.

Training is Svoboda (14 series); Hausser, Losonczy and Harvey are held out.

`src/splits.py` holds the mapping, and `verify_lab_table()` checks it against
every `info.json` present rather than trusting the table. `scripts/preflight.py` runs
that check before any job is submitted.

## Series that matter most

- **`03.00`** — 621 neurons, by far the densest set. Densely packed somata are
  where a morphology detector merges neighbours and where temporal evidence
  should be able to separate them, so it is the most informative series for
  the fusion question and gives the tightest activity curves.
- **`02.00`** — the development series: 8 Hz, 197 neurons, used for every
  smoke test and the determinism check.
- **`04.01`** — runs at 3 Hz against 7–8 Hz everywhere else. A different
  temporal regime, so it is tagged `excluded` from pooled results and treated
  as its own condition rather than silently averaged in.

## Frame rate

The rate comes from `info.json` and is never defaulted. `frame_rate()` raises
rather than guessing, because a silent fallback previously scored the 8 Hz
development series as though it were 6 Hz, which shifts every time-based
preprocessing parameter.

All time-based settings are specified in **seconds** and converted using that
rate. A fixed frame count means different durations at 3, 7 and 8 Hz, and
`04.01` would be furthest off.

## What the raw data is actually like

Worth knowing before trusting any derived quantity:

- **24.6% of raw pixel values in `02.00` are exactly 0.** The data is
  photon-starved, so a low-percentile baseline taken per pixel is 0 for 97% of
  pixels unless the signal is smoothed over about a second first. This drives
  the dF/F design (see `docs/pipeline.md`).
- **Most neurons are silent in any short window.** With a 100-frame cap
  (12.5 s) on `02.00`, 78% of labelled neurons produced no detectable event.
  Activity scores and anything derived from the temporal channel are therefore
  only meaningful at full length.
- Ground-truth regions can in principle overlap, which is why they are kept as
  coordinate lists rather than a label image.

## Paths

Nothing is hardcoded; the data root differs between the cluster and local
development:

```bash
export NEUROSEG_DATA=$WORK/neuroseg/data     # defaults to ./data
export NEUROSEG_OUTPUT=$WORK/neuroseg/output # defaults to ./results
```

A series is named by number (`02.00`); both the flat and the doubled-up
directory layouts produced by unzipping are handled.
