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

**The detection pipeline has no such component.** There is no training.
Motion correction, background subtraction, dF/F, the correlation map and
Cellpose inference are all deterministic functions of their input. Three
seeds on a detection run therefore produce three byte-identical rows, and
reporting their spread as an uncertainty estimate would be reporting zero.

**H2 adds stages that do.** Synthetic motion is drawn from a seeded generator
in `src/perturb.py`, and a self-supervised denoiser has weight initialisation
and data shuffling of its own. So the claim is not that this project is
deterministic; it is that the detection stages are, and that the stages which
are not are confined to the input and are seeded explicitly. A run's
`motion_seed` is logged separately from its `seed` for exactly that reason:
the two mean different things, and only the first varies anything.

The chance-calibrated correlation threshold also consumes a generator, in
`null_threshold`. It is opt-in and not used by the default `q88` threshold,
but a run that selects it is seeded like any other.

What is done instead:

1. **The determinism is tested, not assumed.** `jobs/run_seeds.sh` runs one
   series at seeds 0, 1 and 2, and `scripts/check_determinism.py` compares every
   metric across them. Agreement is the expected result and is evidence that
   the pipeline reproduces exactly; disagreement would mean a stochastic step
   had crept in, and the check is there to catch that. On `02.00` all five
   conditions agree exactly across the three seeds.

   **The seed is not the only axis, and the claim is narrower than "the
   pipeline is deterministic".** Repeating the *same* configuration in a
   different job gives slightly different Cellpose numbers: `02.00` scored
   0.703, 0.696 and 0.7026 across three runs, with 304, 306 and 304
   predictions. Cellpose does not read the correlation threshold, so those
   runs differ only in which GPU they landed on, and cuDNN selects
   convolution algorithms by benchmarking them at runtime. The temporal path
   has no such variation: it is NumPy on the CPU and reproduces bit for bit
   (0.6826666... in every run).

   So the accurate statement is that **the temporal path is bit-exact and the
   GPU path varies by under 0.01 F1 between runs**, which is an order of
   magnitude smaller than the effects reported here (the smallest, H1's
   fusion gain on held-out labs, is 0.114). Forcing deterministic cuDNN
   kernels would remove it at a cost in speed; it is not done, because the
   variation is measured and too small to matter, and saying so is more
   useful than claiming an exactness the GPU does not provide.

2. **Uncertainty comes from the sources that actually vary.** Across the 19
   recordings, which differ in lab, preparation, optics, density and firing
   rate; and within a recording, by bootstrapping over neurons, since the
   neurons are the sampling unit for precision and recall.

3. **Seeds are a real error bar for the motion sweep**, where synthetic
   motion is drawn at each amplitude. `jobs/run_motion.sh` runs three seeds
   per amplitude for that reason. Its zero-amplitude point is the exception
   and is the more useful one: with nothing injected the seeds cannot differ,
   so the spread there measures GPU non-determinism instead, which is the
   floor the rest of the curve has to be read against. A drop smaller than
   the spread at zero is not a drop.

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
| `perturbation` | `none`, `motion`, `movie` or `movie+motion`: what was done to the input before any detection stage saw it |
| `motion_jitter_px`, `motion_drift_px`, `motion_kind`, `motion_seed` | the injected motion, in the units `scripts/measure_motion.py` reports on the real recordings. Blank, not zero, on a run with no motion stage. `motion_kind` is `jitter`, `drift` or `both` for a motion arm and `constant` or `roundtrip` for a resampling control; see below |
| `motion_recovery` | fraction of the injected displacement that motion correction removed; says whether correction held or broke down. **Not meaningful on either control** -- see below -- and blank on `roundtrip`, which leaves nothing to recover |
| `movie_source` | the stack that replaced the series' own images, for denoised runs |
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

## Controls for the motion manipulation

Injecting motion resamples every frame, and motion correction resamples it
again. Two resamplings strip high-frequency detail, which costs a pixel-level
correlation map more than a time average -- and that looks exactly like
"jitter damages temporal evidence" while being an artefact of interpolation.
So a drop in a motion arm means nothing until the cost of the measurement
itself is priced. The sweep carries two arms for that, and the difference
between them is worth recording because the first one is misleading above a
certain amplitude.

**`constant`** displaces every frame by the same offset: the same resampling,
no relative motion. Its levels are fractional on purpose, because an integer
shift lands on the pixel grid and barely interpolates.

It is only readable below the 5 px centroid matching radius. Motion
correction registers each frame to the stack's own mean, which a constant
offset displaces identically, so `phase_cross_correlation` detects nothing
and the offset survives correction untouched. Every detection then sits that
far from its labelled centroid. Below the radius they still match and the arm
measures what it was meant to; above it nothing matches, both detectors
collapse to the same value, and the arm reports the matching radius rather
than the blur. The identical pair of numbers is the fingerprint, because the
failure is in the matching step downstream of both detectors.

Its logged `motion_recovery` is an artefact of the same mechanism:
`frame_displacements` measures the residual against the displaced mean too,
so it reads near zero and the recovery figure approaches 100% for an offset
that was not corrected at all. It is suppressed in the analysis rather than
reported.

**`roundtrip`** has no such ceiling. It applies an arm's own displacement
forwards and then backwards: the same two resamplings with the same subpixel
phases, no motion left in the stack, and the frames back on the original
coordinates, so the ground truth still describes them at any amplitude.
Nothing is left for correction to remove, so its recovery is undefined rather
than zero -- a zero would read as correction having failed.

There is **one round trip per motion arm**, not one shared. Jitter draws
independent per-frame offsets and drift a ramp along one direction; at the
same seed the two are uncorrelated, measured at |r| < 0.02, so a drift round
trip prices nothing about the jitter arm. `motion_kind` is `roundtrip` for
both and which amplitude field is set says which arm it prices, which is how
`analyse_perturbation.py` tells them apart.

What it found is the largest single effect in the sweep. On 02.00, two
resamplings with no motion left cost the correlation map 12% of its score at
8 px and 30% at 16 px, while Cellpose does not move. Precision *rises* over
that range (0.70 to 0.81) while recall falls (0.67 to 0.44), so it is not
inventing regions: resampling blurs the per-pixel time series until real
neurons stop correlating. Any reading of a motion arm that does not subtract
this is reporting the measurement.

### Reading a motion arm against the control

Three things about this comparison were got wrong before the control was run,
and each is worth stating because each changed the answer.

**The control's cost depends on amplitude.** On 02.00 the roundtrip gap is
+1.0% at 4 px, +13.2% at 8 px and +31.7% at 16 px. So it has to be read at
the same amplitude as the arm it is pricing. Taking it from the far end of
its own sweep charged an 8 px comparison with 16 px of resampling, which
turned a settled result into an undecided one.

**The seed is a pairing key, not only a replicate** -- but only against a
matched control. The same seed gives an arm and a round trip of *its own*
displacement the identical shifts, and how much damage a given sequence does
varies far more between draws than between conditions: at 8 px the drift
control's own correlation range is a third of its score, larger than the
effect being tested. So that variation is a nuisance the two share rather
than real uncertainty, and subtracting within a seed cancels it exactly.
`motion_seed` is logged on every row, so pairing needs no rerun.

Pairing against an *unmatched* control cancels nothing, and still shrinks a
three-seed range by chance. Doing it to the jitter arm against the drift
round trip reported an 8 px row as settled at a tenth of its real noise, with
the sign opposite to the same arm at 4 px. `MATCHED_CONTROL` in the script is
what prevents it; an arm with no matched control is priced against the best
available one and left unpaired, and the output says so.

**A gap does not say which detector moved.** At 4 px on 02.00 most of the gap
is the morphological detector *improving*: injecting motion and correcting it
dithers the sampling grid, which reduces fixed-pattern noise in a time
average, and that is what Cellpose reads. "Motion damages temporal evidence"
and "correcting motion improves morphological evidence" predict the same
number and are not the same claim, so the two sides are reported apart.

`scripts/analyse_perturbation.py` does all of this: it prefers `roundtrip`
where both controls are present, caps `constant` at the matching radius,
compares at every amplitude all three arms reach rather than one chosen
point, pairs by seed where seeds are logged, and splits the gap into each
detector's own change.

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
