#!/bin/bash -l
#SBATCH --job-name=neuroseg-seeds
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/%x-%j.out
#
# Determinism experiment: the same series and conditions at three seeds.
#
#   sbatch.tinygpu jobs/run_seeds.sh 02.00
#
# The detection pipeline has no stochastic component -- no training, and no
# random number generator is consumed anywhere in motion correction, dF/F, the
# correlation map or Cellpose inference. The three runs should therefore agree
# exactly, and that is the point: it demonstrates reproducibility rather than
# manufacturing variance.
#
# Uncertainty for the hypotheses comes from the sources that actually vary:
# across the 19 recordings, and by bootstrapping over neurons within one.
#
# Check afterwards with:
#   python scripts/check_determinism.py --series 02.00

set -euo pipefail

SERIES="${1:?Usage: sbatch.tinygpu jobs/run_seeds.sh <series>}"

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

echo "host     : $(hostname)"
echo "series   : ${SERIES}"
echo "commit   : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started  : $(date --iso-8601=seconds)"
echo

python scripts/preflight.py --series "${SERIES}" --quick
echo

for SEED in 0 1 2; do
    echo "=== seed ${SEED} ==============================================="
    python -u main.py \
        --series "${SERIES}" \
        --method both \
        --fusion all \
        --projection mean \
        --gpu \
        --hypothesis h1 \
        --seed "${SEED}" \
        --notes "determinism check, seed ${SEED}"
done

echo
echo "finished : $(date --iso-8601=seconds)"
python scripts/check_determinism.py --series "${SERIES}"
