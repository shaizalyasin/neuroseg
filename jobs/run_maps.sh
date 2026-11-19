#!/bin/bash -l
#SBATCH --job-name=neuroseg-maps
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=02:00:00
#SBATCH --export=NONE
#SBATCH --array=0-18
#SBATCH --output=logs/%x-%A_%a.out
#
# Compute and save the correlation map for every series, and nothing else.
#
#   sbatch.tinygpu jobs/run_maps.sh
#
# Why this exists. The correlation map is the expensive part of a run and does
# not depend on the detection threshold, so saving it once makes every later
# threshold question answerable offline:
#
#   python scripts/sweep_threshold.py
#
# That picks the threshold percentile on the training labs, after which the
# full run (jobs/run_all.sh) is submitted once at the chosen value, rather
# than once per value tried.
#
# Cheaper than the full array: Cellpose and the three fusion routes are
# skipped, so there is no model load and no morphology pass.

set -euo pipefail

SERIES_LIST=(
    00.00 00.01 00.02 00.03 00.04 00.05
    00.06 00.07 00.08 00.09 00.10 00.11
    01.00 01.01
    02.00 02.01
    03.00
    04.00 04.01
)

INDEX="${SLURM_ARRAY_TASK_ID:?This script must be submitted as an array job}"
if (( INDEX < 0 || INDEX >= ${#SERIES_LIST[@]} )); then
    echo "Array index ${INDEX} is outside 0-$(( ${#SERIES_LIST[@]} - 1 ))" >&2
    exit 1
fi
SERIES="${SERIES_LIST[$INDEX]}"

module load python/3.12-conda

export NEUROSEG_DATA="${WORK}/neuroseg/data"
export NEUROSEG_OUTPUT="${WORK}/neuroseg/output"
# Create it rather than assume it exists. docs/cluster.md says to make it by
# hand once, so every job quietly depended on that having been done -- and on
# $WORK being reachable at the moment the task starts. Three tasks died 28
# seconds in with a bare "No such file or directory" when nodes came back
# from maintenance before the filesystem was ready.
mkdir -p "${NEUROSEG_OUTPUT}"

cd "${WORK}/neuroseg/code"

echo "host        : $(hostname)"
echo "job         : ${SLURM_ARRAY_JOB_ID:-none} task ${INDEX}"
echo "series      : ${SERIES}"
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started     : $(date --iso-8601=seconds)"
echo

python scripts/preflight.py --series "${SERIES}" --quick
echo

python -u main.py \
    --series "${SERIES}" \
    --method correlation \
    --fusion none \
    --gpu \
    --hypothesis h1 \
    --seed 0 \
    --notes "correlation map only, for the threshold sweep"

echo
echo "finished    : $(date --iso-8601=seconds)"
