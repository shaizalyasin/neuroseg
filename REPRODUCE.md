# Reproducing the results

Two levels, costing very different amounts.

**Tier 1 verifies every number in the report** from the experiment log
committed here. Six commands and the test suite, about five minutes, no
data download. Start here — it is the level that checks the claims.

**Tier 2 regenerates that log** from the raw recordings. ~20 GB of data and
anywhere from a day on a GPU cluster to a week on CPU.

---

## Tier 1 — verify the results

```bash
git clone https://github.com/shaizalyasin/neuroseg.git
cd neuroseg
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-analysis.txt
```

Python 3.11 or 3.12. That is the short list — numpy, scipy and friends,
about 100 MB. Use `requirements.txt` only to run the pipeline: it adds
cellpose, which pulls in torch and the CUDA stack, roughly 3 GB that takes
a long time to unpack on a shared filesystem and that nothing in Tier 1
touches.

```bash
python scripts/analyse_hypotheses.py  --neurons experiments/neurons   # H1, activity slopes
python scripts/check_projection.py    --neurons experiments/neurons   # H3
python scripts/analyse_division.py                                    # H1, division of labour
python scripts/analyse_perturbation.py                                # H2b
python scripts/analyse_denoise.py     --neurons experiments/neurons   # H2a
python scripts/check_evidence.py      --neurons experiments/neurons   # H1, what predicts the gain
python -m pytest -q                                                   # 702 tests
```

Each prints its tables, intervals and a verdict in words.
`analyse_hypotheses.py` takes two to three minutes for the bootstrap; pass
`--bootstrap 1000` to cut that. The rest take seconds.

The warnings about `NEUROSEG_DATA` and `NEUROSEG_OUTPUT` are expected — those
point at the raw data and bulk outputs, and Tier 1 reads neither.

Results are reported on **18 recordings**; the analyses name the one they
exclude and why.

### Expected output

| | |
|---|---|
| **H1** fusion − best single, all 18 | +0.020 [−0.012, +0.052], 10/18 |
| **H1** training labs (14) | −0.007 [−0.033, +0.016], 6/14 |
| **H1** held-out labs (4) | +0.114 [+0.084, +0.164], 4/4 |
| **H1** IoU-50 score retained — cellpose / correlation / fusion | 81.2% / 44.9% / 76.9% |
| **H1** retention gap, correlation − cellpose | −36.4% [−40.2, −31.8], 18/18, p = 7.6e-06 |
| **H3** activity-slope change, max vs mean projection | +0.369 [+0.228, +0.548], 18/18 |
| **H3** same on the control detector | +0.000, 0/18, p = 7.6e-06 |
| **H2b** jitter excess over its control at 4 px | +11.7%, noise 3.3% |
| **H2b** drift excess over its control at 4 px | +11.5%, noise 4.6% |
| **H2a** difference of the two gains | −0.094 [−0.222, +0.020], p = 0.48 |
| **H1** events/neuron/1000 frames → temporal F1 | r = +0.734, p = 0.0005; partial r = +0.750 |
| **H1** fraction of silent neurons → fusion gain | r = −0.610, p = 0.0072; partial r = −0.647 |

Three intervals contain zero. In each case that is the result, not a
failure. `scripts/check_denoised.py` measures why H2a came out that way.

### The log

```
experiments/
├── experiments.csv              one row per run
├── configs/config_<uid>.yaml    the configuration that reproduces that run
├── metrics/<uid>.json           the full scores behind the row
└── neurons/neurons_<group>.csv  one row per labelled neuron, per run
```

`experiments.csv` is derived, never appended to, so rebuilding is
idempotent and safe while jobs are still writing:

```bash
python -c "from src.logger import rebuild_experiments_csv as r; print(r())"
```

A single run replays from its config alone, which carries its own UID:

```bash
python main.py --from-config experiments/configs/config_<uid>.yaml
```

That needs the data, so it belongs to Tier 2.

`tests/test_evaluate.py::TestAgainstReference` is worth a look. The official
`neurofinder` package will not install under numpy 2 — it imports
`numpy.NaN`, removed in that release — so the matching rule is reimplemented
in `src/evaluate.py` and pinned against values from the genuine package.

---

## Tier 2 — regenerate the log

### Data

```bash
mkdir -p data && cd data
for s in 00.00 00.01 00.02 00.03 00.04 00.05 00.06 00.07 00.08 00.09 \
         00.10 00.11 01.00 01.01 02.00 02.01 03.00 04.00 04.01; do
    curl -O "https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.${s}.zip"
    unzip -q "neurofinder.${s}.zip" && rm "neurofinder.${s}.zip"
done
```

Each series needs:

```
neurofinder.02.00/
├── images/*.tiff        one TIFF per frame
├── regions/regions.json ground-truth ROIs
└── info.json            rate-hz, pixels-per-micron
```

The doubled nesting some unzip tools produce is handled.

```bash
export NEUROSEG_DATA=/path/to/data        # defaults to ./data
export NEUROSEG_OUTPUT=/path/to/output    # defaults to ./results
python scripts/preflight.py --series 02.00
```

### Running

Pass `--gpu` to put Cellpose on the GPU; omit it to run on CPU. Everything
else is NumPy on the CPU either way, and the correlation map is the slower
half of the pipeline, so the GPU helps less than you would expect — perhaps
2–3× on a full run. The denoiser is the exception and is impractical
without one.

One recording, both detectors:

```bash
python main.py --series 02.00 --method both --fusion all --gpu
```

The experiments are SLURM arrays written for NHR@FAU TinyGPU. On another
scheduler the `#SBATCH` headers need changing; the `python` lines do not.

| Script | What | Tasks | Per task |
|---|---|---|---|
| `jobs/run_all.sh` | H1, all conditions | 19 | ~20 min |
| `jobs/run_projection.sh` | H3, max projection | 19 | ~20 min |
| `jobs/run_motion.sh` | H2b, motion sweep, 3 seeds | 72 | ~40 min |
| `jobs/setup_denoiser.sh` | H2a, denoiser environment | — | login node, once |
| `jobs/run_denoise.sh` | H2a, train and write the movies | 19 | **~8 h** |
| `jobs/run_h2a.sh` | H2a, both arms through the pipeline | 38 | ~20 min |

Read the header of `jobs/run_denoise.sh` first. Inference allocates buffers
the size of the whole movie, and what a GPU request actually buys has to be
read off `ReqTRES` rather than assumed.

Without a scheduler, the `python` line inside each script runs directly —
loop over the series list in the script's header.

`scripts/check_proxy.py` belongs here rather than in Tier 1: it reads the
correlation maps, which are bulk arrays written to `$NEUROSEG_OUTPUT` and
not kept in the repository. Produce them with `jobs/run_maps.sh`.

Then rebuild the log and run Tier 1.

---

## Seeds

The protocol asks for three seeds per experiment. The detection pipeline has
no stochastic component — there is no training, and motion correction,
background subtraction, dF/F, the correlation map and Cellpose inference are
all deterministic functions of their input. Three seeds give three identical
rows, and their spread is not an error bar.

That is tested rather than assumed:

```bash
bash jobs/run_seeds.sh                   # one series at seeds 0, 1, 2
python scripts/check_determinism.py      # compares every metric across them
```

On `02.00` all five conditions agree exactly.

Three seeds **are** used where the randomness is real: `jobs/run_motion.sh`
draws synthetic motion from a seeded generator and runs three seeds at every
amplitude. `motion_seed` is logged separately from `seed` because only the
first varies anything.

The variation that does exist was measured instead of being assumed away.
Repeating one configuration in a different job gives slightly different
Cellpose numbers — `02.00` scored 0.703, 0.696 and 0.7026, with 304, 306 and
304 predictions. Cellpose does not read the seed, so those runs differ only
in which GPU they landed on; cuDNN picks convolution algorithms by
benchmarking at runtime. The temporal path is NumPy on the CPU and
reproduces bit for bit.

So the temporal path is bit-exact and the GPU path varies by under 0.01 F1 —
an order of magnitude below the smallest effect reported (0.114). Uncertainty
comes from what actually varies: across the 18 recordings, which differ in
lab, preparation, optics, density and firing rate, and within a recording by
bootstrapping over neurons, since neurons are the sampling unit for precision
and recall. `docs/experiments.md` sets this out in full.

---

## What will not match exactly

- **Cellpose scores in the third decimal**, from GPU kernel selection.
  Bounded under 0.01 F1, measured. Running on CPU removes it.
- **Run UIDs**, which carry a timestamp and SLURM job id so concurrent jobs
  cannot collide.

The denoiser is pinned: `setup_denoiser.sh` checks out DeepCAD-RT at
`0f53a5e`, the commit H2a's movies came from.

Tier 1 is deterministic and should match the table above exactly.
