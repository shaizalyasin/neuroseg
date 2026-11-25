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
# There is nothing to pip install. `pip install deepcad` from PyPI resolves
# to an unrelated 4.5 kB package with no torch dependency and no importable
# module, and the GitHub subdirectory carries neither setup.py nor
# pyproject.toml, so pip refuses it as "not a Python project". Both were
# tried; both are recorded here so neither gets tried again.
#
# What it actually is: a source tree holding a `deepcad` package and two demo
# scripts. So it is cloned, and the tree is put on the venv's path with a
# .pth file. That is the supported way to make a directory importable without
# installing it, and it leaves the clone editable and pinned to a commit we
# can record in the experiment log.

set -euo pipefail

VENV="${DENOISE_VENV:-${WORK}/neuroseg/denoise-venv}"
SOURCE="${DENOISE_SOURCE:-${WORK}/neuroseg/DeepCAD-RT}"
REPO="${DENOISE_REPO:-https://github.com/cabooster/DeepCAD-RT}"
# The commit H2a's denoised movies were produced with. `master` moving would
# change what H2a measured without changing anything in this repository, and
# H2a's result is a negative one -- "the denoiser destroyed the evidence" is
# only checkable against the denoiser that did it.
REF="${DENOISE_REF:-0f53a5e09b4355d03b5ab2d9923b6caa96ddd643}"
# The importable root inside the clone: `deepcad` sits directly under it.
PACKAGE_ROOT="${SOURCE}/DeepCAD_RT_pytorch"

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
echo " Fetching the source"
echo "=============================================================="
python -m pip install --quiet --upgrade pip

if [[ -d "${SOURCE}/.git" ]]; then
    echo "Already cloned: ${SOURCE}"
else
    git clone --quiet "${REPO}" "${SOURCE}"
fi

# Pin the denoiser. The movies used in the report came from this commit, and
# `master` moving would change what H2a measured without changing anything
# in this repository. Override with DENOISE_REF to test another version.
if [[ -n "${REF}" ]]; then
    git -C "${SOURCE}" fetch --quiet origin "${REF}" 2>/dev/null || true
    if ! git -C "${SOURCE}" checkout --quiet "${REF}" 2>/dev/null; then
        echo "Cannot check out ${REF} in ${SOURCE}." >&2
        echo "If the clone is shallow: git -C ${SOURCE} fetch --unshallow" >&2
        exit 1
    fi
else
    echo "WARNING: no commit pinned, using whatever ${REPO} HEAD is today."
    echo "         The report's results came from a specific commit."
fi

if [[ ! -d "${PACKAGE_ROOT}/deepcad" ]]; then
    echo "No deepcad package under ${PACKAGE_ROOT}." >&2
    echo "The repository layout has changed; look at what is there:" >&2
    echo "  ls ${SOURCE}" >&2
    exit 1
fi

COMMIT=$(git -C "${SOURCE}" rev-parse --short HEAD)
echo "Commit      : ${COMMIT}"
echo "Package root: ${PACKAGE_ROOT}"

# A .pth file in site-packages adds that directory to sys.path at startup.
# This is what makes an unpackaged source tree importable without pretending
# it is a distribution, and it keeps the clone editable and pinned.
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "${PACKAGE_ROOT}" > "${SITE}/deepcad-source.pth"
echo "Path file   : ${SITE}/deepcad-source.pth"

echo
echo "=============================================================="
echo " Resolving what it actually imports"
echo "=============================================================="
# Imported lazily, deep inside a call, so no import probe can find them: the
# loop below sees only what a module needs at import time. DeepCAD exports an
# ONNX copy of the model every time it saves one, and torch 2.x's exporter
# pulls in onnxscript when that runs -- a minute into training, long after
# every import has succeeded.
python -m pip install --quiet onnxscript || {
    echo "Could not install onnxscript, which torch.onnx.export needs." >&2
    exit 1
}

# The tree ships no requirements file, so the rest of the dependency list is
# discovered by importing each module and seeing what is missing, rather than
# guessed.
for attempt in 1 2 3; do
    MISSING=$(python - <<'PY'
import importlib

# Import name -> the distribution that provides it, where they differ.
DISTRIBUTION = {"cv2": "opencv-python-headless", "skimage": "scikit-image",
                "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit-learn"}
MODULES = ("deepcad.train_collection", "deepcad.test_collection",
           "deepcad.network", "deepcad.model_3DUnet", "deepcad.data_process",
           "deepcad.movie_display", "deepcad.utils", "deepcad.buildingblocks")

missing = []
for name in MODULES:
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        absent = (exc.name or "").split(".")[0]
        if absent and absent != "deepcad":
            missing.append(DISTRIBUTION.get(absent, absent))
    except Exception:                              # noqa: BLE001
        # Imports fine but fails at module scope; not a missing dependency.
        pass
print(" ".join(sorted(set(missing))))
PY
)
    if [[ -z "${MISSING}" ]]; then
        echo "Attempt ${attempt}: every module imports."
        break
    fi
    echo "Attempt ${attempt}: installing ${MISSING}"
    # shellcheck disable=SC2086
    python -m pip install --quiet ${MISSING} || {
        echo
        echo "Could not install: ${MISSING}" >&2
        echo "Nothing outside ${VENV} was touched, so the pipeline is fine." >&2
        echo
        echo "That is the two-day box expiring. The fallback keeps the" >&2
        echo "hypothesis and changes the tool: a small network trained to" >&2
        echo "predict each frame from its neighbours, needing nothing" >&2
        echo "beyond the torch already here." >&2
        exit 1
    }
done

echo
echo "=============================================================="
echo " What landed"
echo "=============================================================="
# There is no distribution to inspect; the check that matters is whether the
# package imports and where from. An install that reports success while
# providing no importable module is the failure mode that already caught us
# once, so this asks the question directly.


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
    print(f"\ndeepcad imports from: {deepcad.__path__[0]}")
    print("modules:")
    for item in pkgutil.iter_modules(deepcad.__path__):
        print("   ", item.name)
except Exception as exc:                           # noqa: BLE001
    print(f"\ndeepcad did not import: {type(exc).__name__}: {exc}")
    raise SystemExit(1)

# The wrapper is written against these signatures, so print them rather than
# trusting a README. training_class takes one dict and runs on .run().
import inspect
for candidate, attribute in (("deepcad.train_collection", "training_class"),
                             ("deepcad.test_collection", "testing_class")):
    try:
        module = importlib.import_module(candidate)
        obj = getattr(module, attribute, None)
        if obj is None:
            public = [n for n in dir(module) if not n.startswith("_")
                      and n[0].islower() or n[0].isupper()]
            print(f"\n{candidate}: no {attribute}; has "
                  f"{', '.join(public[:10])}")
            continue
        methods = [n for n in dir(obj) if not n.startswith("_")]
        print(f"\n{candidate}.{attribute}")
        print(f"    __init__{inspect.signature(obj.__init__)}")
        print(f"    methods: {', '.join(methods[:12])}")
    except Exception as exc:                       # noqa: BLE001
        print(f"\n{candidate}: not importable "
              f"({type(exc).__name__}: {exc})")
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
