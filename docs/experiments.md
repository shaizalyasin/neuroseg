# Experimental log and reproducibility

Every run writes three things, all tracked in git:

```
experiments/
├── experiments.csv              one row per run
├── configs/config_<uid>.yaml    the configuration that reproduces that run
└── metrics/<uid>.json           the full scores behind the row, plus the
                                 per-neuron match lists
```

The log lives in the repository, not in the output directory. Results that
only exist on a cluster filesystem are not a record anyone else can check.
Figures and other bulk artefacts go to `$NEUROSEG_OUTPUT` and stay out of git.

## Run identifiers

A run's UID is a timestamp plus the SLURM job and array task when present,
plus a short random suffix:

```
20261031T171518-j1851674-t7-695813-fusion_channels
```

The identifier is generated independently by each job. An earlier version
took the next integer by reading the CSV, which meant two jobs starting
together chose the same number and appended conflicting rows. The motion
sweep submits dozens of concurrent jobs, so that would have corrupted the log
precisely when the log mattered most.

For the same reason, `experiments.csv` is derived rather than appended to.
Each job writes only its own two files; the table is rebuilt from them:

```bash
python -c "from src.logger import rebuild_experiments_csv as r; r()"
```

Rebuilding is idempotent and safe to run while jobs are still writing.

## Reproducing a run

The config file alone is enough; it carries its own UID, so nothing needs to
be looked up:

```bash
python main.py --from-config experiments/configs/config_<uid>.yaml
```

Every other flag is ignored, so a rerun is the logged run rather than a
mixture of the two. The condition name determines which detectors run, the
recorded frame count determines whether a cap is reapplied, and a run that
read every frame reproduces without a cap.

## Seeds

The prescribed minimum is three seeds per experiment. That rule exists for
pipelines with a stochastic component — weight initialisation, data shuffling,
dropout — where seed-to-seed spread is the natural error bar.

**This pipeline has no such component.** There is no training. Motion
correction, background subtraction, dF/F, the correlation map and Cellpose
inference are all deterministic functions of their input, and no random
number generator is consumed anywhere in `src/`. Three seeds would therefore
produce three byte-identical rows, and reporting their spread as an
uncertainty estimate would be reporting zero.

What is done instead:

1. **The determinism is tested, not assumed.** `jobs/run_seeds.sh` runs one
   series at seeds 0, 1 and 2, and `scripts/check_determinism.py` compares every
   metric across them. Agreement is the expected result and is evidence that
   the pipeline reproduces exactly; disagreement would mean a stochastic step
   had crept in, and the check is there to catch that.

2. **Uncertainty comes from the sources that actually vary.** Across the 19
   recordings, which differ in lab, preparation, optics, density and firing
   rate; and within a recording, by bootstrapping over neurons, since the
   neurons are the sampling unit for precision and recall.

3. **Seeds become meaningful for the motion sweep**, where synthetic motion is
   generated randomly at each amplitude. There, several seeds per amplitude
   are genuinely needed and are used.

The seed is recorded on every row regardless, so the log is complete and the
determinism claim is checkable from it.

## Columns

| Column | Meaning |
| --- | --- |
| `uid` | run identifier, unique across concurrent jobs |
| `timestamp` | UTC, ISO 8601 |
| `hypothesis` | which question the run belongs to |
| `condition` | `morphology_only`, `temporal_only`, `fusion_decision`, `fusion_channels`, `fusion_score` |
| `method` | the detector that produced the regions |
| `dataset`, `lab`, `split` | series, its lab, and whether it is train or held out |
| `seed` | recorded for every run; see above |
| `n_frames_loaded`, `n_frames_total` | a cap is visible, never implicit |
| `rate_hz` | from the recording's `info.json`, never assumed |
| `motion_correct`, `background_stage`, `dff_baseline`, `dff_window_seconds` | preprocessing, frozen across conditions |
| `projection`, `cp_model`, `cp_diameter` | morphology detector settings |
| `corr_threshold`, `corr_min_area`, `corr_max_area` | temporal detector settings |
| `precision_centroid`, `recall_centroid`, `f1_centroid` | headline scores |
| `inclusion`, `exclusion` | pixel-level agreement on matched pairs |
| `*_iou50`, `*_iou30` | the secondary matching convention |
| `mean_snr`, `std_snr` | trace signal-to-noise |
| `git_commit` | the code that produced the row |
| `runtime_s`, `slurm_job_id`, `notes` | provenance |

`git_commit` is what makes a row traceable: the configuration says what was
asked for, the commit says what actually ran.

## Frame caps

`--max-frames` exists for development and is never neutral. Correlation
detection needs timepoints, so a short movie handicaps the temporal method
specifically, which is one of the quantities under test.

Measured on `02.00` with a 100-frame cap: **78% of labelled neurons produced
no detectable event at all**, holding correlation's recall to 0.36 against
0.72 on neurons that did fire. Any comparison drawn from capped runs is a
comparison of recording lengths as much as of methods. Capped runs are
therefore logged with their frame count visible, and conclusions are drawn
only from full-length runs.
