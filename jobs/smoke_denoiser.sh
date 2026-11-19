#!/bin/bash -l
#SBATCH --job-name=neuroseg-denoise-smoke
#SBATCH --gres=gpu:1
#SBATCH --partition=work
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/%x-%j.out
#
# Does the denoiser actually run on this cluster's GPUs?
#
#   sbatch.tinygpu jobs/smoke_denoiser.sh
#
# jobs/setup_denoiser.sh installs it on the login node, where there is
# internet but no GPU, so it can report what landed but not whether the GPU
# is usable. That is the question most likely to end the attempt: a denoiser
# pinned to an older torch may install cleanly and then find no device it can
# talk to, because the torch it brought was built for a different CUDA than
# the driver here provides.
#
# This answers that, and nothing more. It does not denoise a recording. If
# this passes, the next step is a wrapper that writes a denoised stack to
# disk for `main.py --movie` to read back.
#
# Pass means: a GPU is visible, a tensor operation runs on it, and the
# denoiser's own modules import against that torch.

set -euo pipefail

VENV="${DENOISE_VENV:-${WORK}/neuroseg/denoise-venv}"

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

echo "host        : $(hostname)"
echo "job         : ${SLURM_JOB_ID:-none}"
echo "interpreter : $(which python)"
echo "started     : $(date --iso-8601=seconds)"
echo
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader || true
echo

python - <<'PY'
import sys

failures = []

try:
    import torch
except Exception as exc:                           # noqa: BLE001
    print(f"FAIL  torch did not import: {exc}")
    sys.exit(1)

print(f"torch            : {torch.__version__}")
print(f"built for CUDA   : {torch.version.cuda}")
print(f"cuda.is_available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    failures.append(
        "torch sees no GPU. Usually its CUDA build does not match the "
        "driver here. Reinstall torch in the venv against the driver's "
        "CUDA, or stop and use the fallback.")
else:
    print(f"device           : {torch.cuda.get_device_name(0)}")
    try:
        # A real kernel launch, not just a device query: allocation can
        # succeed on a device that then cannot run anything.
        a = torch.randn(512, 512, device="cuda")
        b = (a @ a).sum().item()
        print(f"matmul on GPU    : ok ({b:.3e})")
    except Exception as exc:                       # noqa: BLE001
        failures.append(f"a GPU operation failed: {type(exc).__name__}: {exc}")

try:
    import deepcad
    print(f"deepcad          : imported from {deepcad.__file__}")
except Exception as exc:                           # noqa: BLE001
    failures.append(f"deepcad did not import: {type(exc).__name__}: {exc}")

if failures:
    print("\n--- NOT USABLE ---")
    for item in failures:
        print(f"  {item}")
    print("\nNothing outside the venv was touched; the pipeline is "
          "unaffected.\nIf this is the two-day box expiring, the fallback "
          "is to implement the\nsame method directly: a small network "
          "trained to predict each frame\nfrom its neighbours, which needs "
          "no new dependency beyond the torch\nalready installed.")
    sys.exit(1)

print("\n--- GPU AND IMPORTS OK ---")
PY

# Imports and a kernel launch are necessary, not sufficient: the library's
# two stages communicate through directories they name at runtime, and a
# mismatch there fails only when something actually runs. So train one epoch
# on a short clip and denoise it. A patch smaller than the default keeps it
# to minutes, and nothing about this run is used as a result.
echo
echo "=============================================================="
echo " End-to-end on a short clip of ${SMOKE_SERIES:-02.00}"
echo "=============================================================="
export NEUROSEG_DATA="${WORK}/neuroseg/data"
export NEUROSEG_OUTPUT="${WORK}/neuroseg/output"
# Create it rather than assume it exists. docs/cluster.md says to make it by
# hand once, so every job quietly depended on that having been done -- and on
# $WORK being reachable at the moment the task starts. Three tasks died 28
# seconds in with a bare "No such file or directory" when nodes came back
# from maintenance before the filesystem was ready.
mkdir -p "${NEUROSEG_OUTPUT}"
cd "${WORK}/neuroseg/code"

python -u scripts/denoise.py \
    --series "${SMOKE_SERIES:-02.00}" \
    --max-frames 240 \
    --patch 64 \
    --epochs 1 \
    --train-size 200 \
    --workers 2 \
    --root "${WORK}/neuroseg/denoise-smoke"

echo
echo "--- USABLE ---"
echo "The denoiser trains, infers, and writes a stack the pipeline can read."
echo "Remove the smoke output when you are done with it:"
echo "  rm -rf ${WORK}/neuroseg/denoise-smoke"

deactivate
echo
echo "finished    : $(date --iso-8601=seconds)"
