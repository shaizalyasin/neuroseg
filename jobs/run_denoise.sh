#!/bin/bash -l
#SBATCH --job-name=neuroseg-denoise
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --array=0-18
#SBATCH --output=logs/%x-%A_%a.out
#
# H2a, stage one: write a denoised copy of every recording.
#
#   sbatch.tinygpu --array=14 jobs/run_denoise.sh     # time one first
#   sbatch.tinygpu jobs/run_denoise.sh                # then the rest
#
# Nothing here touches the pipeline. The denoiser trains on each recording by
# itself, in its own virtualenv, and writes a movie to disk; jobs/run_h2a.sh
# then runs the unmodified pipeline over the raw and denoised copies. The two
# never share a process, which is what keeps every detection stage
# byte-identical between the two arms and is the only reason the comparison
# means anything.
#
# Self-supervised: it is trained to predict each frame from its neighbours,
# so no label and no ground truth enters this stage. There is nothing here
# for it to leak.
#
# WALLTIME IS A CEILING, NOT AN ESTIMATE. The smoke test measured 84 s for
# 240 frames at patch 64, one epoch and 200 patches, and the real settings
# are 150-pixel patches, ten epochs and 6000 patches on 3000-8000 frames.
# Extrapolating across that gap would be guesswork, so this asks for the
# maximum and reports what it actually used. Run one task first -- index 14
# is 02.00, the longest recording at 8000 frames and therefore the worst
# case -- read "took" from its log, and size the submission for the rest
# from that.
#
# Disk is the other unknown. Each recording is copied to uint16 for the
# denoiser, the library writes its own nested output tree, and the denoised
# stack is kept. That is roughly three times one recording at once, and
# about 35 GB of denoised movies across all 19. The intermediates are
# removed per recording unless --keep-intermediate is passed. The check
# below refuses to start rather than dying mid-training with a full
# filesystem.
#
# No --mem: TinyGPU allocates RAM per GPU and rejects the flag. One rtx2080ti
# on tg06a comes with 23000M, and that is the real ceiling here -- the GPU
# itself peaked at 4.9 GB of 11.
#
# THE 8000-FRAME RECORDINGS NEED TWO GPUS. Training is patch by patch and fits
# anywhere, but inference allocates buffers the size of the whole movie, so
# the cost is set by frame count: about 15 GiB at 3000 frames and about 39 at
# 8000. 02.00 (index 14) and 02.01 (index 15) are the two at 8000 and they
# exceed 23000M; everything else is 2250-3024 frames and fits. Asking for a
# second GPU doubles the memory share, and the denoiser still uses one -- GPU
# and ngpu below are both fixed at a single device, so the output is
# unchanged:
#
#   sbatch.tinygpu --gres=gpu:2 --array=14,15 jobs/run_denoise.sh
#
# 02.00 learned this the hard way: trained for 7h28m, then was OOM-killed 37
# seconds into inference at patch 57 of 8448.

set -euo pipefail

# Same 19 series as run_all.sh, in the same order, so an array index means
# the same recording in both.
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

VENV="${DENOISE_VENV:-${WORK}/neuroseg/denoise-venv}"
# Overridable so the first timing run can be cut down without editing the
# script, which would change what the later tasks run. --export=NONE above
# means a variable set at submission time does not reach the job, so these
# take effect only via --export=ALL,DENOISE_EPOCHS=1, which also drags in
# whatever the login shell had loaded. The model folder below takes a script
# argument instead, for that reason.
EPOCHS="${DENOISE_EPOCHS:-10}"
PATCH="${DENOISE_PATCH:-150}"
TRAIN_SIZE="${DENOISE_TRAIN_SIZE:-6000}"
# A model folder under <output>/denoise/<series>/pth, to run inference only.
# Training writes weights every epoch and inference is a separate stage, so a
# task that trained and then died in inference needs nothing retrained.
#
# Given as this script's first argument rather than through the environment,
# because --export=NONE above means a variable set at submission time does
# not reach the job. It names one recording's model, so submit it with a
# single-task array:
#
#   sbatch.tinygpu --gres=gpu:2 --array=14 jobs/run_denoise.sh <folder>
MODEL="${1:-${DENOISE_MODEL:-}}"
# Needs at least this much free before starting: the input copy, the nested
# output tree and the denoised stack, for the longest recording.
REQUIRED_GB="${DENOISE_REQUIRED_GB:-20}"

module load python/3.12-conda

if [[ ! -d "${VENV}" ]]; then
    echo "No environment at ${VENV}." >&2
    echo "Run jobs/setup_denoiser.sh on the login node first." >&2
    exit 1
fi

# PYTHONNOUSERSITE is deliberately NOT set. The venv shares the cluster's
# torch from ~/.local, which that variable hides -- setting it here would
# make torch vanish and report a working install as broken.
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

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
echo "interpreter : $(which python)"
echo "patch       : ${PATCH}"
if [[ -n "${MODEL}" ]]; then
    echo "model       : ${MODEL} (inference only, training skipped)"
else
    echo "epochs      : ${EPOCHS}"
    echo "train size  : ${TRAIN_SIZE} patches per epoch"
fi
echo "commit      : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started     : $(date --iso-8601=seconds)"
echo
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo

# Hours of training thrown away by a full filesystem is the one failure here
# that is both likely and entirely avoidable.
AVAILABLE_GB="$(df -BG --output=avail "${NEUROSEG_OUTPUT}" \
                | tail -1 | tr -dc '0-9')"
echo "free space  : ${AVAILABLE_GB} GB on $(df --output=target \
    "${NEUROSEG_OUTPUT}" | tail -1)"
if [[ -n "${AVAILABLE_GB}" ]] && (( AVAILABLE_GB < REQUIRED_GB )); then
    echo "Only ${AVAILABLE_GB} GB free and this needs about ${REQUIRED_GB} GB" >&2
    echo "for the input copy, the library's output tree and the result." >&2
    echo "Remove earlier denoised movies or raise DENOISE_REQUIRED_GB." >&2
    exit 1
fi
echo

# The recording has to exist and be loadable before an hour of training goes
# into it. --quick skips the slow checks; the denoiser needs no GPU-side
# pipeline state, only the data.
python scripts/preflight.py --series "${SERIES}" --quick
echo

MODEL_ARGS=()
if [[ -n "${MODEL}" ]]; then
    MODEL_ARGS=(--model "${MODEL}")
fi

python -u scripts/denoise.py \
    --series "${SERIES}" \
    --patch "${PATCH}" \
    --epochs "${EPOCHS}" \
    --train-size "${TRAIN_SIZE}" \
    "${MODEL_ARGS[@]}" \
    --workers 4

deactivate

echo
echo "finished    : $(date --iso-8601=seconds)"
echo
echo "Denoised movie is under ${NEUROSEG_OUTPUT}/denoise/."
echo "When every task has finished, run the pipeline over both arms:"
echo "  sbatch.tinygpu jobs/run_h2a.sh"
