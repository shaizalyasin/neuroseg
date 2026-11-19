#!/bin/bash -l
#SBATCH --job-name=neuroseg-projection
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH --array=0-17
#SBATCH --output=logs/%x-%A_%a.out
#
# H3's mechanism: is Cellpose's activity bias inherited from its projection?
#
#   sbatch.tinygpu jobs/run_projection.sh
#
# Repeats every series on a MAXIMUM projection, against the mean projection
# the main array already ran. A maximum is more activity-sensitive by
# construction -- a neuron that fires rarely contributes its peak to the
# maximum and almost nothing to the average -- so if the bias comes in
# through the input, the activity slope should be steeper here.
#
# This replaces the adjustment in check_visibility.py, which cannot separate
# mediation from over-adjustment on Cellpose's own probability map. Changing
# the input settles what conditioning on it could not.
#
# 03.00 is left out: centroid matching saturates at its neuron density, so its
# detection flags cannot carry an activity slope worth comparing. That makes
# 18 tasks, indices 0-17.
#
# --method both, not cellpose alone, for two reasons. analyse_neurons.py needs
# two methods with stored match lists before it will write a table, and the
# temporal detector is this experiment's null control: the projection never
# reaches it, so its slope must come out the same as in the mean-projection
# run. Whatever it does move is the floor below which a Cellpose difference
# means nothing.
#
# --fusion none: the fused conditions are not part of this comparison and the
# correlation map is already the expensive stage. Nothing here needs cellprob
# maps either, so nothing is saved beyond the log and the table.
#
# No --mem: TinyGPU allocates RAM per GPU and rejects the flag, so the job
# fits what one GPU's share provides (about 20 GB observed). Nothing here
# needs more than run_all.sh already fits into that.
#
# Aggregate once when the array finishes, as with run_all.sh:
#
#   python -c "from src.logger import rebuild_experiments_csv as r; r()"
#   python scripts/check_projection.py

set -euo pipefail

# Every labelled series except 03.00; see above.
SERIES_LIST=(
    00.00 00.01 00.02 00.03 00.04 00.05
    00.06 00.07 00.08 00.09 00.10 00.11
    01.00 01.01
    02.00 02.01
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
echo "projection  : max"
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started     : $(date --iso-8601=seconds)"
echo

python scripts/preflight.py --series "${SERIES}" --quick
echo

# The identifier of the run this task produces, so the table below describes
# THIS run rather than whichever run of the same recording finished last.
# Two arrays touching one series is not hypothetical: it already cost 02.00
# its max-projection table, with no error and no skipped-series message.
UID_FILE="${NEUROSEG_OUTPUT}/uid_${SLURM_ARRAY_JOB_ID:-local}_${INDEX}.txt"

python -u main.py \
    --series "${SERIES}" \
    --method both \
    --fusion none \
    --projection max \
    --gpu \
    --hypothesis h3 \
    --seed 0 \
    --uid-file "${UID_FILE}" \
    --notes "max projection, H3 mechanism, array task ${INDEX}"

echo
echo "finished    : $(date --iso-8601=seconds)"

# The per-neuron table is what check_projection.py reads. It is named after
# this run group, so it sits alongside the mean-projection table rather than
# replacing it. Pinned by uid, not by series: see above.
python -u scripts/analyse_neurons.py --uid-file "${UID_FILE}"
rm -f "${UID_FILE}"
