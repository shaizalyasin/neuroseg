"""Why is Cellpose activity-biased at all? H3's one open question.

H3 found both detectors biased towards active neurons, the temporal one about
2.5 times more steeply. The temporal bias is expected. Cellpose reads a mean
projection and should be activity-blind, yet its slope is positive on 15 of 18
recordings and its pooled interval excludes zero. Cell area and trace noise do
not explain it.

The candidate explanation: the mean projection is not activity-blind. A neuron
that fires more often is brighter in a time average, so a morphological
detector inherits some activity dependence through its input. If that is the
mechanism, then Cellpose's own probability map should already encode it --
active neurons should look more like cells to Cellpose -- and controlling for
that probability should flatten its activity slope.

The correlation detector is the control. Its bias is not supposed to be
mediated by Cellpose's probability map, so its slope should survive.

Runs offline from saved maps and the per-neuron tables. No image data, no GPU.

    python scripts/check_visibility.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activity import logistic_bias
from src.config import (neurofinder_path, output_root, warn_if_paths_unset)
from src.logger import load_runs
from src.regions import regions_from_json
from src.splits import SATURATED_METRIC_SERIES
from scripts.analyse_hypotheses import (as_bool, bootstrap_ci,
                                        load_neuron_tables)

MEASURE = "n_events"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test whether Cellpose's activity bias is mediated by "
                    "its own probability map")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES))
    parser.add_argument("--measure", default=MEASURE,
                        choices=("n_events", "peak_dff"))
    parser.add_argument("--maps", default=None,
                        help="Directory of cellprob_*.npy "
                             "(default: <output root>/maps)")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def region_means(probability, regions):
    """Mean of a map inside each ground-truth region.

    How strongly a purely morphological detector responds where a labelled
    neuron actually is, independent of whether it ended up segmenting one.
    """
    height, width = probability.shape
    values = np.empty(len(regions), dtype=np.float64)
    for index, coords in enumerate(regions):
        rows = np.clip(coords[:, 0], 0, height - 1)
        cols = np.clip(coords[:, 1], 0, width - 1)
        values[index] = float(probability[rows, cols].mean())
    return values


def load_visibility(directory, series):
    """Per-neuron Cellpose probability, in ground-truth order."""
    path = Path(directory) / f"cellprob_{series}.npy"
    if not path.exists():
        return None
    regions_file = neurofinder_path(series) / "regions" / "regions.json"
    if not regions_file.exists():
        return None
    regions = regions_from_json(json.loads(regions_file.read_text()))
    return region_means(np.load(path), regions)


def columns_from(rows, measure, method):
    activity = np.array([float(row[measure]) for row in rows], dtype=float)
    found = np.array([as_bool(row[f"detected_{method}"]) for row in rows],
                     dtype=bool)
    return activity, found


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set(args.exclude)

    directory = Path(args.maps) if args.maps else output_root() / "maps"
    records = load_runs()
    tables = load_neuron_tables(
        Path(args.maps).parent if args.maps else output_root(),
        exclude, records)
    if not tables:
        print("No per-neuron tables found.", file=sys.stderr)
        return 1

    pooled = {"activity": [], "visibility": [], "cellpose": [],
              "correlation": [], "area": [], "noise": []}
    per_series = []
    missing = []

    for series, rows in sorted(tables.items()):
        visibility = load_visibility(directory, series)
        if visibility is None:
            missing.append(series)
            continue
        if len(visibility) != len(rows):
            print(f"  {series}: {len(visibility)} regions against "
                  f"{len(rows)} table rows; skipping", file=sys.stderr)
            continue

        activity, found_cell = columns_from(rows, args.measure, "cellpose")
        _, found_corr = columns_from(rows, args.measure, "correlation")

        pooled["activity"].append(activity)
        pooled["visibility"].append(visibility)
        pooled["cellpose"].append(found_cell)
        pooled["correlation"].append(found_corr)
        pooled["area"].append(
            np.array([float(r["area_px"]) for r in rows]))
        pooled["noise"].append(
            np.array([float(r["noise_sigma"]) for r in rows]))

        keep = np.isfinite(activity) & np.isfinite(visibility)
        r = (float(np.corrcoef(activity[keep], visibility[keep])[0, 1])
             if keep.sum() > 2 and np.ptp(activity[keep]) > 0 else float("nan"))
        per_series.append((series, r, len(rows)))

    if missing:
        print(f"  No cellprob map for: {', '.join(missing)}", file=sys.stderr)
    if not per_series:
        print("No recording had both a probability map and a table.",
              file=sys.stderr)
        return 1

    stacked = {key: np.concatenate(value) for key, value in pooled.items()}
    n = stacked["activity"].size
    print(f"{len(per_series)} recordings, {n} labelled neurons")
    print(f"Activity measured as {args.measure}")

    print("\n" + "-" * 68)
    print("  Step 1. Are active neurons more visible to Cellpose?")
    print("-" * 68)
    print(f"  {'series':<8}{'r(activity, cellprob)':>24}{'neurons':>10}")
    for series, r, count in per_series:
        print(f"  {series:<8}{r:>24.3f}{count:>10}")
    values = [r for _, r, _ in per_series if np.isfinite(r)]
    mean, low, high = bootstrap_ci(values, n=args.bootstrap, seed=args.seed)
    print(f"\n  mean across recordings {mean:+.3f}  [{low:+.3f}, {high:+.3f}]"
          f"  positive on {sum(v > 0 for v in values)} of {len(values)}")
    print("  (if positive, the mean projection is not activity-blind: a "
          "neuron\n   that fires more is brighter in a time average)")

    print("\n" + "-" * 68)
    print("  Step 2. Does that explain each detector's activity slope?")
    print("-" * 68)
    print(f"  {'method':<14}{'slope':>8}{'+ area, noise':>15}"
          f"{'+ visibility':>14}{'change':>9}")
    base_covariates = np.column_stack([stacked["area"], stacked["noise"]])
    full_covariates = np.column_stack([stacked["area"], stacked["noise"],
                                       stacked["visibility"]])
    for method in ("cellpose", "correlation"):
        found = stacked[method]
        plain = logistic_bias(stacked["activity"], found)["slope"]
        partial = logistic_bias(stacked["activity"], found,
                                covariates=base_covariates)["slope"]
        full = logistic_bias(stacked["activity"], found,
                             covariates=full_covariates)["slope"]
        print(f"  {method:<14}{plain:>8.3f}{partial:>15.3f}"
              f"{full:>14.3f}{full - partial:>+9.3f}")

    print("\n  Reading it: Cellpose's slope collapsing once its own "
          "probability\n  map is held fixed means its bias is inherited from "
          "its input, not\n  from activity directly. The correlation "
          "detector is the control --\n  its slope should survive.")

    print("\n" + "=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
