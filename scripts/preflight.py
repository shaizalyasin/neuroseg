"""Check everything a full run needs, before queueing anything.

Run this on the cluster after cloning and before submitting the array. It
fails loudly rather than letting 19 jobs discover the same problem
independently an hour in.

    python preflight.py
    python preflight.py --series 02.00 03.00
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (ENV_DATA, ENV_OUTPUT, data_root, experiments_root,
                        neurofinder_path, output_root)
from src.splits import LAB_BY_SERIES, lab_of, split_by_lab, verify_lab_table

# Recordings vary from about 1800 to 8000 frames; 02.00 and 02.01 are the
# longest, not typical. Only flag a recording short enough that the temporal
# detector has little to work with.
SHORT_RECORDING_SECONDS = 120

# Checked for on disk: compute nodes cannot download it.
DEFAULT_CELLPOSE_MODEL = "cpsam"


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-run environment check")
    parser.add_argument("--series", nargs="*", default=sorted(LAB_BY_SERIES),
                        help="Series to check; default is all 19")
    parser.add_argument("--quick", action="store_true",
                        help="Skip counting frames, which stats every file")
    return parser.parse_args()


class Check:
    def __init__(self):
        self.failures = []
        self.warnings = []

    def ok(self, message):
        print(f"  [ ok ] {message}")

    def warn(self, message):
        print(f"  [warn] {message}")
        self.warnings.append(message)

    def fail(self, message):
        print(f"  [FAIL] {message}")
        self.failures.append(message)


def check_packages(check):
    print("\nPackages")
    # One import per package: a single combined import stops at the first
    # missing one and hides whether the rest are installed.
    for module, label in (("numpy", "numpy"), ("scipy", "scipy"),
                          ("skimage", "scikit-image"), ("tifffile", "tifffile"),
                          ("yaml", "PyYAML"), ("matplotlib", "matplotlib"),
                          ("tqdm", "tqdm")):
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "")
            check.ok(f"{label} {version}".strip())
        except ImportError:
            check.fail(f"{label} missing: pip install --user {label}")

    try:
        import numpy as np
        if int(np.__version__.split(".")[0]) < 2:
            check.warn(f"numpy {np.__version__} is older than the pinned 2.x")
    except ImportError:
        pass

    try:
        import cellpose
        check.ok(f"cellpose {cellpose.version}")
    except ImportError as exc:
        check.fail(f"cellpose not importable: {exc}")

    try:
        import torch
        if torch.cuda.is_available():
            check.ok(f"torch {torch.__version__}, CUDA {torch.cuda.get_device_name(0)}")
        else:
            check.warn(f"torch {torch.__version__} but CUDA unavailable "
                       f"(expected on a login node, a problem inside a job)")
    except ImportError as exc:
        check.fail(f"torch not importable: {exc}")

    try:
        import neurofinder  # noqa: F401
        check.warn("the neurofinder package imported; scoring does not use it "
                   "and it cannot run under numpy 2")
    except ImportError:
        check.ok("neurofinder package absent, as expected (scoring is built in)")

    check_cellpose_weights(check)


def check_cellpose_weights(check):
    """The model weights must already be on disk before a job starts.

    Compute nodes have no internet access, so Cellpose cannot fetch them:
    a job gets all the way through preprocessing and then dies with
    "Network is unreachable", wasting the whole run. Downloading once on a
    login node fixes it permanently.
    """
    from pathlib import Path

    custom = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
    search = [Path(custom)] if custom else []
    search.append(Path.home() / ".cellpose" / "models")

    for directory in search:
        weights = directory / DEFAULT_CELLPOSE_MODEL
        if weights.is_file():
            size_gb = weights.stat().st_size / 2 ** 30
            check.ok(f"cellpose weights present ({size_gb:.1f} GB) at {weights}")
            return

    check.fail(
        f"cellpose weights '{DEFAULT_CELLPOSE_MODEL}' not found in "
        f"{', '.join(str(d) for d in search)}. Compute nodes have no internet, "
        f"so download them on a login node first:\n"
        f"           python -c \"from cellpose.models import CellposeModel; "
        f"CellposeModel(pretrained_model='{DEFAULT_CELLPOSE_MODEL}', gpu=False)\"")


def check_paths(check):
    print("\nPaths")

    # An unset variable silently falls back to a placeholder directory inside
    # the repository, which looks like a missing dataset rather than a missing
    # export. Say which one is in use.
    for variable in (ENV_DATA, ENV_OUTPUT):
        if os.environ.get(variable):
            check.ok(f"{variable}={os.environ[variable]}")
        else:
            check.warn(f"{variable} is not set, falling back to a directory "
                       f"inside the repository. Environment variables do not "
                       f"survive a new login; export it again.")

    root = data_root()
    if root.is_dir():
        check.ok(f"data root {root}")
    else:
        check.fail(f"data root does not exist: {root} (set {ENV_DATA})")

    out = output_root()
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".preflight"
        probe.write_text("ok")
        probe.unlink()
        check.ok(f"output root writable {out}")
    except OSError as exc:
        check.fail(f"output root not writable: {out} ({exc})")

    log = experiments_root()
    try:
        log.mkdir(parents=True, exist_ok=True)
        check.ok(f"experiment log {log} (tracked in git)")
    except OSError as exc:
        check.fail(f"experiment log directory not writable: {log} ({exc})")


def check_series(check, names, quick):
    print(f"\nDatasets ({len(names)} requested)")
    found = []
    for name in names:
        try:
            path = neurofinder_path(name)
        except FileNotFoundError:
            check.fail(f"{name}: not found under {data_root()}")
            continue

        regions = path / "regions" / "regions.json"
        info_file = path / "info.json"
        if not regions.exists():
            check.fail(f"{name}: no regions.json, cannot be scored")
            continue
        if not info_file.exists():
            check.fail(f"{name}: no info.json, so rate and lab are unknown")
            continue

        info = json.loads(info_file.read_text())
        rate = info.get("rate-hz")
        if rate is None:
            check.fail(f"{name}: info.json has no rate-hz")
            continue

        n_neurons = len(json.loads(regions.read_text()))
        detail = f"{name}: {lab_of(name):<9} {rate:>5} Hz  {n_neurons:>4} neurons"

        if quick:
            check.ok(detail)
        else:
            n_frames = sum(1 for _ in (path / "images").glob("*.tif*"))
            if n_frames == 0:
                check.fail(f"{name}: no image frames")
                continue
            duration = n_frames / rate
            line = f"{detail}  {n_frames:>5} frames  {duration:>5.0f} s"
            if duration < SHORT_RECORDING_SECONDS:
                check.warn(f"{line}  <- little temporal evidence")
            else:
                check.ok(line)
        found.append(name)
    return found


def check_splits(check, found, complete):
    """Report the splits, and require them only when checking everything.

    A single-series check cannot have a held-out lab, so demanding one would
    fail every per-series job. `complete` says whether the whole set was
    requested, which is when the requirement is meaningful.
    """
    print("\nSplits")
    mismatches = verify_lab_table()
    if mismatches:
        for series, (table, actual) in mismatches.items():
            check.fail(f"{series}: lab table says {table}, info.json says {actual}")
    else:
        check.ok("lab table agrees with every info.json present")

    splits = split_by_lab(found)
    for key in ("train", "heldout", "excluded"):
        labs = sorted({lab_of(s) for s in splits[key]})
        check.ok(f"{key:<9}: {len(splits[key]):>2} series, labs {labs or 'none'}")

    if not complete:
        check.ok("subset requested, so split coverage is not enforced")
        return
    if not splits["train"]:
        check.fail("no training series available")
    if not splits["heldout"]:
        check.fail("no held-out series, so no generalisation claim is possible")


def main():
    args = parse_args()
    check = Check()

    print("=" * 62)
    print("  Pre-run check")
    print("=" * 62)

    check_packages(check)
    check_paths(check)
    found = check_series(check, args.series, args.quick)
    if found:
        complete = set(args.series) >= set(LAB_BY_SERIES)
        check_splits(check, found, complete)

    print("\n" + "=" * 62)
    if check.failures:
        print(f"  {len(check.failures)} FAILURE(S) - do not submit jobs yet")
        for failure in check.failures:
            print(f"    - {failure}")
        print("=" * 62)
        return 1
    if check.warnings:
        print(f"  Ready, with {len(check.warnings)} warning(s)")
    else:
        print("  Ready")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
