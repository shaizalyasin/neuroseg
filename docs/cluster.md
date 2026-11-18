# Running on NHR@FAU TinyGPU

Step-by-step, from a fresh login to results on disk. Commands are written for
the TinyGPU cluster, where the SLURM commands carry a `.tinygpu` suffix.

## 0. Before you start

Push your local commits first. The cluster runs what is in the remote, so
anything uncommitted on your laptop will not be there.

```bash
# on your laptop
git status          # should be clean
git push origin main
```

## 1. Log in

```bash
ssh tinyx           # proxies through csnhr
```

Three filesystems, with different jobs:

| Variable | Use | Notes |
| --- | --- | --- |
| `$HOME` | code only | small, 300k file limit |
| `$WORK` | data and outputs | 1 TB quota, use this |
| `$HPCVAULT` | archive | |

Everything below lives under `$WORK/neuroseg`.

## 2. Get the code there

If `$WORK/neuroseg/code` is empty or missing, clone into it:

```bash
mkdir -p "$WORK/neuroseg"
cd "$WORK/neuroseg"
git clone https://github.com/shaizalyasin/neuroseg.git code
```

If it already contains a clone from an earlier session, update it instead:

```bash
cd "$WORK/neuroseg/code"
git status          # check nothing local is waiting
git pull origin main
```

Check which commit you are about to run, and write it down — every logged run
records it too, so results can always be traced back:

```bash
git log --oneline -1
```

## 3. Check the environment

No conda environment is activated; the module plus packages in `~/.local` is
the whole setup.

```bash
module load python/3.12-conda
python -c "import numpy, scipy, skimage, tifffile, cellpose, torch; \
print('numpy', numpy.__version__); print('cellpose', cellpose.version); \
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

`cuda` reports `False` on the login node, which is expected — there is no GPU
there. It must report `True` inside a job.

The `neurofinder` package is deliberately **not** installed: version 1.1.1
imports `numpy.NaN`, removed in numpy 2, so it cannot run. Its scoring is
reimplemented in `src/evaluate.py` and checked against the real package's
output.

## 4. Point the code at the data

Nothing is hardcoded; the code reads two environment variables. The job
scripts set them, but set them in your shell too for interactive work:

```bash
export NEUROSEG_DATA="$WORK/neuroseg/data"
export NEUROSEG_OUTPUT="$WORK/neuroseg/output"
mkdir -p "$NEUROSEG_OUTPUT"
```

Confirm the data is found and the splits resolve. This also verifies that each
series' `info.json` agrees with the lab table:

```bash
cd "$WORK/neuroseg/code"
python -c "from src.splits import describe_splits, verify_lab_table; \
print(describe_splits()); print('mismatches:', verify_lab_table())"
```

`mismatches: {}` means every `info.json` matches. If a series is missing from
the listing, its directory layout is not being found — check
`$NEUROSEG_DATA` has `neurofinder.XX.XX` directories each containing
`images/`.

## 5. Smoke test, interactively

Before queueing anything long, run a capped job interactively to confirm the
GPU, the model weights and the paths all work. Interactive jobs cap at 4 h.

```bash
salloc.tinygpu --gres=gpu:1 --time=01:00:00
module load python/3.12-conda
export NEUROSEG_DATA="$WORK/neuroseg/data"
export NEUROSEG_OUTPUT="$WORK/neuroseg/output"
cd "$WORK/neuroseg/code"

python -c "import torch; print('cuda:', torch.cuda.is_available())"
python -u main.py --series 02.00 --max-frames 200 --fusion all --gpu
exit
```

Expect four conditions reported: correlation, cellpose, fusion_decision,
fusion_channels, plus fusion_score. The numbers will be poor — a 200-frame
window starves the correlation detector — so judge only that it completes.

First Cellpose run downloads the `cpsam` weights (~1.2 GB) into `~/.cellpose`
if they are not cached. Let that happen here, not inside a batch job.

## 6. Dry run on one series, full length

```bash
cd "$WORK/neuroseg/code"
sbatch.tinygpu jobs/run_series.sh 02.00
squeue.tinygpu                      # watch the queue
tail -f logs/neuroseg-one-<jobid>.out
```

About an hour per series. The stages and their share, extrapolated from a
100-frame run: background subtraction ~21 min, motion correction ~12 min,
correlation map ~7 min, dF/F ~3 min, plus reading 8000 TIFF files. Cellpose is
seconds on a GPU.

Batch jobs may run up to 24 h. The 4 h limit announced at login applies to
**interactive** jobs only, which is why the smoke test above is scoped to 1 h.

Check the result before going further. The log lives in the repository, not in
the output directory:

```bash
column -s, -t experiments/experiments.csv | less -S
```

## 7. Determinism check

The pipeline has no stochastic component, so the same inputs must give the
same numbers. Three seeds on one series demonstrates that:

```bash
sbatch.tinygpu jobs/run_seeds.sh 02.00
```

It finishes by running `scripts/check_determinism.py`, which compares every metric
across the seeds and fails if any differ. See `docs/experiments.md` for why
seed spread is not used as the error bar here.

## 8. Correlation maps and the threshold sweep

Do this before the full run. The correlation map is the expensive part of a
run and does not depend on the detection threshold, so it is computed once and
saved; the threshold is then chosen offline instead of by resubmitting the
whole array per value tried.

```bash
sbatch.tinygpu jobs/run_maps.sh
squeue.tinygpu
```

Cheaper than the full array: Cellpose and the fusion routes are skipped. When
it finishes, the maps are under `$NEUROSEG_OUTPUT/maps`, and the sweep needs
no GPU, so it runs on the login node in seconds:

```bash
python scripts/sweep_threshold.py
```

It reports mean F1 per percentile for the training labs and the held-out labs
separately, and picks the percentile on the **training labs only**. Add
`--split` to reproduce the merged-component comparison in
`docs/pipeline.md`. Set the
value it names as `QUANTILE_PERCENTILE` in `src/segment/correlation.py`,
commit it, and then run the full array. A test fails if the CLI default and
that constant disagree, so the chosen value cannot silently drift.

## 9. All series

One array task per series, 19 tasks:

```bash
sbatch.tinygpu jobs/run_all.sh
squeue.tinygpu
```

Array tasks each write only their own directory under
`$NEUROSEG_OUTPUT/runs`, so they cannot overwrite each other. The summary CSV
is **not** rebuilt per task, to avoid 19 jobs writing one file. Build it once
when the array finishes:

```bash
cd "$WORK/neuroseg/code"
python -c "from src.logger import rebuild_experiments_csv as r; r()"
```

The log is part of the repository, so commit it when the array finishes:

```bash
git add experiments/
git commit -m "Add full-length results for all series"
git push origin main
```

If git is not configured on the cluster, copy the log back and commit locally
instead:

```bash
# from your laptop
rsync -av tinyx:"$WORK"/neuroseg/code/experiments/ ./experiments/
```

Then the per-neuron tables, one series at a time:

```bash
for s in 02.00 03.00 01.00 04.00; do
    python -u scripts/analyse_neurons.py --series "$s"
done
```

## 10. Where the results are

The experiment log goes into the repository, because it is a deliverable:

```
experiments/
├── experiments.csv              one row per condition per run, rebuilt from below
├── configs/config_<uid>.yaml    everything needed to reproduce that run
└── metrics/<uid>.json           scores, counts, per-neuron match lists
```

Bulk artefacts go to the output directory, which is not in git:

```
$NEUROSEG_OUTPUT/
├── <uid>_*.png                  overlays and trace plots
└── neurons_<uid>.csv            per-neuron activity and detection table
```

Reproduce any logged run from its config alone:

```bash
python main.py --from-config experiments/configs/config_<uid>.yaml
```

To copy results back to your laptop:

```bash
# from your laptop
rsync -av tinyx:/home/woody/<group>/<account>/neuroseg/output/ ./cluster-output/
```

## Troubleshooting

**`torch.cuda.is_available()` is False inside a job.** The job did not get a
GPU. Check `--gres=gpu:1` is present and that you used `sbatch.tinygpu`, not
plain `sbatch`.

**Job dies immediately with an import error.** `--export=NONE` is required on
this cluster and is set in the scripts; it also means the job starts with a
clean environment, so the `module load` inside the script is what makes Python
available. Do not remove it.

**Out of memory.** Peak is about 16 GB for a full series: the raw stack and
the dF/F stack are both live, since the raw one is still needed for the
projections and the traces.

`--mem` is **not** the lever here. TinyGPU allocates RAM in proportion to the
GPUs requested and rejects the flag, so none of the job scripts set it and one
GPU's share — about 20 GB observed — is what a task has to fit. That is why
summary statistics are taken on subsamples rather than whole stacks: a
`np.percentile` over a full stack would allocate another 8 GB at exactly the
wrong moment.

If a task is still killed, run fewer at once rather than asking for more
memory per task:

```bash
sbatch.tinygpu --array=0-18%4 jobs/run_all.sh
```

which limits it to 4 concurrent tasks.

**`No Neurofinder series 'XX.XX' under ...`.** `NEUROSEG_DATA` is wrong, or the
series directory does not contain `images/`. The error message lists the paths
it tried.

**Queue is long.** `work` (RTX 2080 Ti, 11 GB) is the default and usually the
quickest to schedule. `a100` is the busiest. Keep jobs short rather than
batching everything into one long job.

**A series fails but others succeed.** Each array task is independent. Find
the failed index in `logs/neuroseg-all-<arrayid>_<task>.out` and resubmit just
that one: `sbatch.tinygpu --array=7 jobs/run_all.sh`.

Job output goes to `logs/`. That directory is tracked while its contents are
ignored, because SLURM cannot create an output directory itself.
