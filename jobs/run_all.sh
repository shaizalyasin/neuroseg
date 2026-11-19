#!/bin/bash -l
#SBATCH --job-name=neuroseg-all
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH --array=0-18
#SBATCH --output=logs/%x-%A_%a.out
#
# Full-length run of every condition on every labelled series, one array task
# per series.
#
#   sbatch.tinygpu jobs/run_all.sh
#
# An array of short jobs rather than one long job: short jobs schedule into
# gaps far better, and one series failing does not take the rest with it.
#
# Runtime varies with recording length: most series are near 3000 frames and
# take roughly 20 minutes; 02.00 and 02.01 are 8000 frames and take about an
# hour. 66000 frames in total across the 19.
#
# Each task writes only its own files under experiments/configs and
# experiments/metrics, so there is no contention. experiments.csv is NOT
# rebuilt per task (the logger skips it when SLURM_ARRAY_TASK_ID is set);
# aggregate once at the end:
#
#   python -c "from src.logger import rebuild_experiments_csv as r; r()"
#
# The log is part of the repository, so commit it when the array finishes:
#
#   git add experiments/ && git commit -m "Add full-length results" && git push

set -euo pipefail

# All 19 labelled Neurofinder training series. 04.01 runs at 3 Hz against
# 7-8 Hz elsewhere; it is still run, and the code tags it as excluded from
# pooled results so it can be treated as its own condition.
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

# Fail fast on a missing dataset or a broken environment, rather than an
# hour into the run.
python scripts/preflight.py --series "${SERIES}" --quick
echo

# The identifier of the run this task produces, so the table below describes
# THIS run rather than whichever run of the same recording finished last.
UID_FILE="${NEUROSEG_OUTPUT}/uid_${SLURM_ARRAY_JOB_ID:-local}_${INDEX}.txt"

python -u main.py \
    --series "${SERIES}" \
    --method both \
    --fusion all \
    --projection mean \
    --gpu \
    --hypothesis h1 \
    --seed 0 \
    --uid-file "${UID_FILE}" \
    --notes "full length, all conditions, array task ${INDEX}"

echo
echo "finished    : $(date --iso-8601=seconds)"

# Per-neuron detection and activity table, from the run just logged. Needed
# for the activity-bias analysis, which has to cover every series rather than
# only the ones run through run_series.sh. Pinned by uid: with two arrays on
# one recording, "newest for this series" is the other array's run.
python -u scripts/analyse_neurons.py --uid-file "${UID_FILE}"
rm -f "${UID_FILE}"
