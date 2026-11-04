"""Measure how much each recording moves, which H2 needs and the metadata omits.

Two uses. It picks the base recording for the motion sweep -- the stillest one,
so injected motion is the only motion. And it gives H2 an observational first
pass: whether the temporal detector does relatively worse on recordings that
move more, across the recordings as they are, before any motion is injected.

Needs no GPU. Frames are read at a stride rather than loading whole stacks:
the displacement *distribution* does not need every frame, and an 8000-frame
recording is 8.4 GB in memory against 0.8 GB at stride 10.

    python scripts/measure_motion.py
    python scripts/measure_motion.py --series 02.00 --stride 5

Writes experiments/motion.csv, which is small and tracked.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import experiments_root, neurofinder_path, warn_if_paths_unset
from src.data_preprocessing import frame_displacements
from src.splits import LAB_BY_SERIES, lab_of

MOTION_CSV = "motion.csv"
DEFAULT_STRIDE = 10

# Fraction of the recording averaged at each end to separate slow drift from
# frame-to-frame jitter. Drift is what registration removes well; jitter is
# what survives it, and the two should not be reported as one number.
EDGE_FRACTION = 0.1

COLUMNS = ("series", "lab", "rate_hz", "n_frames_total", "n_frames_measured",
           "stride", "median_px", "p95_px", "p99_px", "max_px", "max_frame",
           "jitter_px", "drift_px", "n_outliers")

# A displacement this many times the 95th percentile is not motion. Phase
# correlation can lock onto a wrong peak on a blank or saturated frame and
# return a shift of hundreds of pixels on a field that never moves more than
# half a pixel. Such frames are counted and located rather than averaged in.
OUTLIER_RATIO = 20.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure per-recording motion for H2")
    parser.add_argument("--series", nargs="*", default=sorted(LAB_BY_SERIES))
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE,
                        help="Measure every Nth frame (default 10)")
    parser.add_argument("--out", default=None,
                        help="Where to write the CSV "
                             "(default: experiments/motion.csv)")
    return parser.parse_args()


def strided_stack(folder, stride):
    """Every `stride`-th frame, as a (T, H, W) float32 stack."""
    paths = sorted((folder / "images").glob("*.tif*"))
    if not paths:
        raise FileNotFoundError(f"No TIFF frames in {folder / 'images'}")
    chosen = paths[::stride]

    first = tifffile.imread(str(chosen[0]))
    stack = np.empty((len(chosen), *first.shape), dtype=np.float32)
    stack[0] = first
    for index, path in enumerate(chosen[1:], start=1):
        stack[index] = tifffile.imread(str(path))
    return stack, len(paths)


def summarise_motion(shifts):
    """Displacement statistics, in pixels.

    `jitter` is the median frame-to-frame change and `drift` the net movement
    from one end of the recording to the other. A recording can drift a long
    way while being steady frame to frame, and only the second kind of motion
    blurs a correlation map.
    """
    magnitude = np.linalg.norm(shifts, axis=1)
    steps = np.linalg.norm(np.diff(shifts, axis=0), axis=1)

    edge = max(1, int(len(shifts) * EDGE_FRACTION))
    drift = float(np.linalg.norm(shifts[-edge:].mean(axis=0)
                                 - shifts[:edge].mean(axis=0)))

    p95 = float(np.percentile(magnitude, 95))
    outliers = int((magnitude > OUTLIER_RATIO * max(p95, 1e-6)).sum())

    return {
        "median_px": float(np.median(magnitude)),
        "p95_px": p95,
        "p99_px": float(np.percentile(magnitude, 99)),
        "max_px": float(magnitude.max()),
        "max_frame": int(np.argmax(magnitude)),
        "jitter_px": float(np.median(steps)) if steps.size else 0.0,
        "drift_px": drift,
        "n_outliers": outliers,
    }


def measure(series, stride):
    folder = neurofinder_path(series)
    stack, n_total = strided_stack(folder, stride)
    shifts = frame_displacements(stack)

    info = {}
    info_file = folder / "info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())

    row = {
        "series": series,
        "lab": lab_of(series),
        "rate_hz": info.get("rate-hz", ""),
        "n_frames_total": n_total,
        "n_frames_measured": len(shifts),
        "stride": stride,
    }
    row.update(summarise_motion(shifts))
    del stack
    return row


def merge_rows(target, rows):
    """Measured rows, plus any previously measured series not re-measured.

    Writing only what was just measured silently discards the rest: running
    with --series on three recordings replaced a table of nineteen, and the
    stillest recording was then chosen from those three.
    """
    measured = {row["series"] for row in rows}
    kept = []
    if Path(target).exists():
        with open(target, newline="") as handle:
            for existing in csv.DictReader(handle):
                if existing.get("series") not in measured:
                    kept.append({name: existing.get(name, "")
                                 for name in COLUMNS})
    combined = list(rows) + kept
    combined.sort(key=lambda row: row["series"])
    return combined


def main():
    args = parse_args()
    warn_if_paths_unset()

    target = (Path(args.out) if args.out
              else experiments_root() / MOTION_CSV)
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"Measuring motion on {len(args.series)} recording(s), "
          f"stride {args.stride}")
    print(f"{'series':<8}{'lab':<10}{'median':>9}{'p95':>8}{'p99':>8}"
          f"{'max':>10}{'jitter':>9}{'drift':>8}{'bad':>5}")

    rows = []
    for series in args.series:
        try:
            row = measure(series, args.stride)
        except (FileNotFoundError, OSError) as exc:
            print(f"  {series}: skipped ({exc})", file=sys.stderr)
            continue
        rows.append(row)
        print(f"{row['series']:<8}{row['lab']:<10}"
              f"{row['median_px']:>9.3f}{row['p95_px']:>8.3f}"
              f"{row['p99_px']:>8.3f}{row['max_px']:>10.3f}"
              f"{row['jitter_px']:>9.3f}{row['drift_px']:>8.3f}"
              f"{row['n_outliers']:>5}", flush=True)
        if row["n_outliers"]:
            print(f"         registration failed on {row['n_outliers']} "
                  f"frame(s); worst is measured frame {row['max_frame']} "
                  f"(original frame ~{row['max_frame'] * row['stride']})")

    if not rows:
        print("Nothing measured.", file=sys.stderr)
        return 1

    merged = merge_rows(target, rows)
    with open(target, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(merged)
    kept = len(merged) - len(rows)
    print()
    print(f"Wrote {len(rows)} measured row(s)"
          + (f", kept {kept} already measured" if kept > 0 else "")
          + f", {len(merged)} total in {target}")

    stillest = min(merged, key=lambda r: (float(r["p95_px"]),
                                          float(r["jitter_px"])))
    print(f"Stillest recording: {stillest['series']} "
          f"(p95 {float(stillest['p95_px']):.3f} px) -- "
          f"the base for the H2 sweep")
    if len(merged) < len(LAB_BY_SERIES):
        print(f"Note: only {len(merged)} of {len(LAB_BY_SERIES)} recordings "
              f"measured, so that choice is provisional")
    return 0


if __name__ == "__main__":
    sys.exit(main())
