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

set -euo pipefail

VENV="${DENOISE_VENV:-${WORK}/neuroseg/denoise-venv}"
PACKAGE="${DENOISE_PACKAGE:-deepcad}"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this on the login node: compute nodes have no internet." >&2
    exit 1
fi

module load python/3.12-conda

echo "=============================================================="
echo " Before: the environment every logged run was produced in"
echo "=============================================================="
BEFORE=$(python - <<'PY'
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
    python -m venv "${VENV}"
    echo "Created ${VENV}"
fi

# A venv disables user site-packages, so ~/.local cannot leak in. Setting
# this as well makes that explicit rather than relying on the default, and
# stops any pip inside the venv writing back out to ~/.local.
export PYTHONNOUSERSITE=1
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

echo
echo "Interpreter : $(which python)"
echo "Site packages leak check:"
python - <<'PY'
import site, sys
print("  user site enabled :", site.ENABLE_USER_SITE)
local = [p for p in sys.path if ".local" in p]
print("  ~/.local on path  :", local or "no")
if site.ENABLE_USER_SITE or local:
    raise SystemExit("REFUSING: this venv can see ~/.local; "
                     "the main environment is not protected")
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
    echo "  1. Install from source, which often carries looser pins:"
    echo "       python -m pip install \\"
    echo "         'git+https://github.com/cabooster/DeepCAD-RT#subdirectory=DeepCAD_RT_pytorch'"
    echo "  2. Install torch first, then the package, so pip does not pick"
    echo "     a torch for you:"
    echo "       python -m pip install torch --index-url \\"
    echo "         https://download.pytorch.org/whl/cu121"
    echo "       python -m pip install ${PACKAGE}"
    echo "  3. If it pins a torch too old for this cluster's driver, stop."
    echo "     That is the two-day box expiring: the fallback is to"
    echo "     implement the same method directly, which is a small U-Net"
    echo "     trained to predict each frame from its neighbours."
    exit "${STATUS}"
fi

echo
echo "=============================================================="
echo " What landed"
echo "=============================================================="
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
AFTER=$(python - <<'PY'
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
    echo "CHANGED -- the main environment was modified:"
    echo "  before: ${BEFORE}"
    echo "  after : ${AFTER}"
    echo
    echo "Stop and restore it before running anything else. Results logged"
    echo "under the old versions are no longer reproducible until you do."
    exit 1
fi

echo
echo "Next: sbatch.tinygpu jobs/smoke_denoiser.sh"
