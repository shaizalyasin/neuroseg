#!/bin/bash -l
#
# H2a's one dependency: a self-supervised denoiser, installed WITHOUT
# touching the environment every logged run so far was produced in.
#
#   bash jobs/setup_denoiser.sh
#
# Run this on the LOGIN node, not through sbatch: compute nodes have no
# internet, so nothing can be downloaded there. It needs no GPU.
#
# Why an isolated environment, and not the usual ~/.local
# ------------------------------------------------------
# Everything else in this project runs from packages in ~/.local with no
# virtualenv between them -- cellpose 4.2.1.1 and the torch 2.14.1 it pulled
# in. A plain `pip install --user` of a denoiser's requirements can resolve to
# a different torch and replace that one in place. Nothing would fail at
# install time. The next Cellpose run would simply produce different numbers,
# or none, and every row logged before it would stop being reproducible.
#
# So the denoiser gets its own virtualenv and the two never share a process.
# Denoising writes a movie to disk; the pipeline reads it back through
# `main.py --movie`. That also keeps the detection code byte-identical
# between the raw and denoised arms of the experiment, which is the whole
# point of the comparison.
#
# The venv lives under $WORK, not $HOME: $HOME has a 300k file limit and a
# torch install alone runs to tens of thousands of files.
#
# It is built WITH --system-site-packages, deliberately. The cluster already
# has a torch that works against this driver (2.14.1+cu130 on CUDA 13), and
# that is the hardest part of this install to get right. Downloading a second
# torch and hoping it picks a compatible build is a worse bet than reusing
# the one already proven here. Sharing them read-only is safe: with a venv
# active, pip installs into the venv, never into ~/.local -- which the check
# below verifies rather than assumes.
#
# `pip install deepcad` from PyPI is NOT this denoiser. That name resolves to
# a 4.5 kB package with no torch dependency and no importable module. The
# PyTorch implementation lives in a subdirectory of the GitHub repository.

set -euo pipefail

VENV="${DENOISE_VENV:-${WORK}/neuroseg/denoise-venv}"
PACKAGE="${DENOISE_PACKAGE:-git+https://github.com/cabooster/DeepCAD-RT#subdirectory=DeepCAD_RT_pytorch}"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this on the login node: compute nodes have no internet." >&2
    exit 1
fi

module load python/3.12-conda

# Captured before any environment is activated, and always invoked with
# PYTHONNOUSERSITE cleared. The main environment's packages live in
# ~/.local, which that variable hides -- so a check that inherits it reports
# everything missing and looks exactly like the catastrophe it is meant to
# detect. An earlier version of this script did that and raised a false
# alarm.
MAIN_PYTHON="$(command -v python)"
main_python() { env -u PYTHONNOUSERSITE -u VIRTUAL_ENV "${MAIN_PYTHON}" "$@"; }

echo "=============================================================="
echo " Before: the environment every logged run was produced in"
echo "=============================================================="
BEFORE=$(main_python - <<'PY'
import json
out = {}
for name in ("torch", "cellpose", "numpy"):
    try:
        module = __import__(name)
        out[name] = getattr(module, "__version__", None) or getattr(
            module, "version", "unknown")
    except Exception as exc:                       # noqa: BLE001
        out[name] = f"missing ({type(exc).__name__})"
print(json.dumps(out))
PY
)
echo "${BEFORE}"
echo

echo "=============================================================="
echo " Creating the isolated environment"
echo "=============================================================="
if [[ -d "${VENV}" ]]; then
    echo "Already exists: ${VENV}"
    echo "Delete it first if you want a clean install:"
    echo "  rm -rf ${VENV}"
else
    python -m venv --system-site-packages "${VENV}"
    echo "Created ${VENV} (sharing the cluster's torch, read-only)"
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

echo
echo "Interpreter : $(command -v python)"
echo "Write-target check:"
python - <<'PY'
import sys, sysconfig
target = sysconfig.get_paths()["purelib"]
print("  pip installs into :", target)
print("  inside the venv   :", target.startswith(sys.prefix))
if not target.startswith(sys.prefix):
    raise SystemExit("REFUSING: this environment would install outside "
                     "itself, so the main environment is not protected")
try:
    import torch
    print(f"  torch visible     : {torch.__version__}")
except Exception as exc:                           # noqa: BLE001
    print(f"  torch visible     : no ({type(exc).__name__})")
    raise SystemExit("REFUSING: the shared torch is not visible, so this "
                     "venv would need one of its own")
PY

echo
echo "=============================================================="
echo " Installing ${PACKAGE}"
echo "=============================================================="
python -m pip install --quiet --upgrade pip
set +e
python -m pip install "${PACKAGE}"
STATUS=$?
set -e

if (( STATUS != 0 )); then
    echo
    echo "--------------------------------------------------------------"
    echo " Install failed."
    echo "--------------------------------------------------------------"
    echo "Nothing outside ${VENV} was touched, so the pipeline is fine."
    echo
    echo "Next things to try, in order:"
    echo "  1. Clone and install from the working tree, which shows you the"
    echo "     layout rather than guessing at the subdirectory:"
    echo "       git clone https://github.com/cabooster/DeepCAD-RT \\"
    echo "         \"\${WORK}/neuroseg/DeepCAD-RT\""
    echo "       python -m pip install -e \\"
    echo "         \"\${WORK}/neuroseg/DeepCAD-RT/DeepCAD_RT_pytorch\""
    echo "  2. If it pins a torch incompatible with 2.14.1+cu130, install it"
    echo "     without dependencies and add only what it actually imports:"
    echo "       python -m pip install --no-deps <path>"
    echo "  3. If that fails too, stop. That is the two-day box expiring,"
    echo "     and the fallback keeps the hypothesis and changes the tool:"
    echo "     a small network trained to predict each frame from its"
    echo "     neighbours, which needs nothing beyond the torch already here."
    exit "${STATUS}"
fi

echo
echo "=============================================================="
echo " What landed"
echo "=============================================================="
# What the package actually ships, by name. A successful install that
# provides no importable module is the failure mode that already caught us
# once, and it reports itself as success.
echo "Files the package installed:"
python -m pip show -f deepcad 2>/dev/null | head -30 || \
    echo "  (pip show found no 'deepcad' distribution)"
echo

python - <<'PY'
import importlib, json, pkgutil

report = {}
for name in ("torch", "numpy"):
    try:
        module = importlib.import_module(name)
        report[name] = getattr(module, "__version__", "unknown")
    except Exception as exc:                       # noqa: BLE001
        report[name] = f"missing ({type(exc).__name__})"
print(json.dumps(report, indent=2))

# The API surface, so the wrapper can be written against what is actually
# there rather than against what a README says. CUDA is not checked here:
# the login node has no GPU and would report False for the wrong reason.
try:
    import deepcad
    print("\ndeepcad package contents:")
    for item in pkgutil.iter_modules(deepcad.__path__):
        print("   ", item.name)
    for candidate in ("deepcad.train_collection", "deepcad.test_collection",
                      "deepcad.movie_display", "deepcad.utils"):
        try:
            module = importlib.import_module(candidate)
            public = [n for n in dir(module) if not n.startswith("_")
                      and n[0].isupper()]
            print(f"\n{candidate}: {', '.join(public[:12]) or '(no classes)'}")
        except Exception as exc:                   # noqa: BLE001
            print(f"\n{candidate}: not importable ({type(exc).__name__})")
except Exception as exc:                           # noqa: BLE001
    print(f"\ndeepcad did not import: {type(exc).__name__}: {exc}")
PY

deactivate

echo
echo "=============================================================="
echo " After: the main environment must be unchanged"
echo "=============================================================="
AFTER=$(main_python - <<'PY'
import json
out = {}
for name in ("torch", "cellpose", "numpy"):
    try:
        module = __import__(name)
        out[name] = getattr(module, "__version__", None) or getattr(
            module, "version", "unknown")
    except Exception as exc:                       # noqa: BLE001
        out[name] = f"missing ({type(exc).__name__})"
print(json.dumps(out))
PY
)
echo "${AFTER}"
echo

if [[ "${BEFORE}" == "${AFTER}" ]]; then
    echo "UNCHANGED. Every logged run still reproduces."
else
    echo "CHANGED -- the main environment reports differently:"
    echo "  before: ${BEFORE}"
    echo "  after : ${AFTER}"
    echo
    echo "Check this by hand before believing it, because a blind check"
    echo "looks identical to a broken environment:"
    echo "  unset PYTHONNOUSERSITE"
    echo "  python -c 'import torch, cellpose; print(torch.__version__)'"
    echo
    echo "If that prints the versions, nothing is wrong and this check is at"
    echo "fault. If it does not, stop: results logged under the old versions"
    echo "are not reproducible until it is restored."
    exit 1
fi

echo
echo "Next: sbatch.tinygpu jobs/smoke_denoiser.sh"
