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
#   sbatch.tinygpu jobs/run_denoise.sh
#
# Nothing here touches the pipeline. The denoiser trains on each recording
# by itself, in its own virtualenv, and writes a movie to disk;
# jobs/run_h2a.sh then runs the unmodified pipeline over the raw and
# denoised copies. The two never share a process, which is what keeps every
# detection stage byte-identical between the arms.
#
# Self-supervised: trained to predict each frame from its neighbours, so no
# label enters this stage.
#
# MEMORY IS THE BINDING CONSTRAINT, AND IT IS HOST RAM, NOT THE GPU. Across
# every failure here the GPU peaked under 5 GB of 11. No --mem: TinyGPU
# allocates RAM per GPU and rejects the flag.
#
# Training is patch by patch and fits anywhere. INFERENCE ALLOCATES BUFFERS
# THE SIZE OF THE WHOLE MOVIE, so its cost is set by frame count. Measured
# on 00.05: 3755 frames needed 30.4 GiB. With ~3 GiB fixed overhead,
#
#   peak GiB  ~=  (30.4 - 3) * frames / 3755  +  3
#
#   3024 frames -> ~25 GiB     8000 frames -> ~61 GiB
#
# What a request buys must be read off ReqTRES; it does not follow from the
# node's physical RAM. `work` hands out a FLAT 23000M per GPU whatever the
# node type; `a100` gives 120000M for one GPU:
#
#   sacct -M tinygpu -j <jobid> --format=JobID%18,ReqTRES%80
#
#   work, 1 GPU        23000M = 22.5 GiB
#   work, 4 GPUs       92000M = 89.8 GiB
#   a100, 1 GPU       120000M = 117.2 GiB
#
# So one GPU covers up to about 3000 frames and no more. 02.00 and 02.01
# (index 14, 15) at 8000 frames and 00.05 (index 5) at 3755 need either one
# a100 or four GPUs on `work`:
#
#   sbatch.tinygpu --partition=a100 --gres=gpu:a100:1 --array=14 \
#       --time=02:00:00 jobs/run_denoise.sh <model folder>
#
# Match the walltime to the work. Inference alone is well under an hour; the
# 24h default below is for training, and a 24h request schedules far worse
# than a 2h one.
#
# Disk: each recording is copied to uint16, the library writes its own
# nested output tree, and the denoised stack is kept -- roughly three times
# one recording at once, about 35 GB across all 19. Intermediates are
# removed per recording unless --keep-intermediate is passed, and the check
# below refuses to start rather than dying mid-training on a full
# filesystem.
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
# --export=NONE above means a variable set at submission time does not reach
# the job, so these only take effect via --export=ALL,VAR=..., which also
# drags in whatever the login shell had loaded. The model folder below takes
# a script argument instead, for that reason.
EPOCHS="${DENOISE_EPOCHS:-10}"
PATCH="${DENOISE_PATCH:-150}"
TRAIN_SIZE="${DENOISE_TRAIN_SIZE:-6000}"
# A model folder under <output>/denoise/<series>/pth, to run inference only.
# Weights are written every epoch and inference is a separate stage, so a
# task that trained and then died needs nothing retrained. It names one
# recording's model, so submit it with a single-task array:
#
#   sbatch.tinygpu --array=14 jobs/run_denoise.sh <folder>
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
# Create it rather than assume it exists: $WORK is not always reachable the
# moment a task starts, and the failure is a bare "No such file or directory".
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
