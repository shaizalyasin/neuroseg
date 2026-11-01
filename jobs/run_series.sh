#!/bin/bash -l
#SBATCH --job-name=neuroseg-one
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --export=NONE
#SBATCH --output=neuroseg-one.o%j
#
# Full-length run of every condition on ONE series. Use this first, as a dry
# run, before submitting the array over all series.
#
#   sbatch.tinygpu jobs/run_series.sh 02.00
#
# Runtime scales with frame count. Recordings range from about 1800 frames
# (01.01) to 8000 (02.00, 02.01); the median is near 3100. Extrapolated from a
# 100-frame run, a 3000-frame series takes roughly 20 minutes and an
# 8000-frame one roughly an hour. Cellpose is seconds on a GPU. The 3 h limit
# is headroom.
#
# Memory: the raw stack is 8000 x 512 x 512 float32, about 7.8 GB, and the
# dF/F stack is another 7.8 GB; both are live at once because the raw stack is
# still needed for the projections and the per-neuron traces. Peak is about
# 16 GB plus temporaries. A default allocation was not enough and the job was
# OOM killed at 20.7 GiB, hence the explicit request above.

set -euo pipefail

SERIES="${1:?Usage: sbatch.tinygpu jobs/run_series.sh <series>, e.g. 02.00}"

module load python/3.12-conda

export NEUROSEG_DATA="${WORK}/neuroseg/data"
export NEUROSEG_OUTPUT="${WORK}/neuroseg/output"

cd "${WORK}/neuroseg/code"

echo "host        : $(hostname)"
echo "job         : ${SLURM_JOB_ID:-none}"
echo "series      : ${SERIES}"
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "data root   : ${NEUROSEG_DATA}"
echo "output root : ${NEUROSEG_OUTPUT}"
echo "started     : $(date --iso-8601=seconds)"
echo

# Fail fast on a missing dataset or a broken environment, rather than an
# hour into the run.
python scripts/preflight.py --series "${SERIES}" --quick
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo

# No frame cap. A cap starves the correlation detector specifically, and that
# is the quantity this run exists to measure: on 02.00 at 100 frames, 78% of
# labelled neurons never fired, holding correlation's recall to 0.36 against
# 0.72 on neurons that did fire. Do not add --max-frames here.
python -u main.py \
    --series "${SERIES}" \
    --method both \
    --fusion all \
    --projection mean \
    --gpu \
    --hypothesis h1 \
    --seed 0 \
    --notes "full length, all conditions"

echo
echo "finished    : $(date --iso-8601=seconds)"

# Per-neuron detection and activity table, from the run just logged.
python -u scripts/analyse_neurons.py --series "${SERIES}"
