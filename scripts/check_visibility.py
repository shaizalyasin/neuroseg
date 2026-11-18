"""Is the mean projection activity-blind? A premise, not H3's mechanism.

H3 found both detectors biased towards active neurons, the temporal one about
2.5 times more steeply. Cellpose reads a time projection and should be
activity-blind, yet its slope is positive on 15 of 18 recordings.

Step 1 here measures the premise behind the obvious explanation: whether a
neuron that fires more is in fact brighter where Cellpose looks. That is worth
measuring and the answer is interesting -- it depends entirely on how the
recording was labelled.

Step 2 ONCE CLAIMED MORE THAN IT CAN. It was written to test the mechanism by
adjustment: hold Cellpose's own probability map fixed, refit the activity
slope, and read a collapse as the bias having been inherited through the
input. That inference does not hold, and this script's own output is what
showed it. On the six hand-drawn recordings activity and visibility are
uncorrelated (+0.007 [-0.062, +0.072]), so there is nothing for visibility to
mediate -- and Cellpose's slope still moved by -0.902.

Two reasons, both fatal to the inference:

- The probability map is a common effect of activity and morphology. Holding
  it fixed, a more active neuron must be morphologically weaker, so less
  likely to be segmented. The conditioning manufactures a negative
  coefficient whether or not any mediation exists.
- The original fit pooled every neuron from every recording into one model,
  with a raw probability map as a covariate. That map is a network output
  whose scale differs per image, so pooling let it absorb between-recording
  variance and move the activity coefficient freely.

The second problem is fixed below: the fits are now per recording and paired,
like every other result in this project that survived, and visibility is
standardised within each recording. The first problem cannot be fixed by
adjustment at all. So step 2 is kept as a descriptive diagnostic and no longer
as an answer.

H3's mechanism is settled by `check_projection.py`, which changes the input
instead of conditioning on it.

Runs offline from saved maps and the per-neuron tables. No image data, no GPU.

    python scripts/check_visibility.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activity import logistic_bias
from src.config import neurofinder_path, output_root, warn_if_paths_unset
from src.logger import load_runs
from src.regions import regions_from_json
from src.splits import SATURATED_METRIC_SERIES, label_protocol
from scripts.analyse_hypotheses import as_bool, bootstrap_ci
from scripts.check_projection import columns_from, tables_by_projection

MEASURE = "n_events"
METHODS = ("cellpose", "correlation")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure whether the projection Cellpose reads carries "
                    "activity information")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES))
    parser.add_argument("--measure", default=MEASURE,
                        choices=("n_events", "peak_dff"))
    parser.add_argument("--projection", default="mean",
                        choices=("mean", "max"),
                        help="Which runs to read. The saved probability maps "
                             "come from the mean-projection runs, so pairing "
                             "them with another projection's detections "
                             "would compare two different runs")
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


def standardised(values):
    """Zero mean, unit spread, within this recording.

    A raw probability map is a network output whose scale differs from image
    to image, so the same number means different things in two recordings.
    Standardising within a recording is what makes a covariate slope
    comparable across them -- and is the step whose absence let the pooled
    version of this test go wrong.
    """
    values = np.asarray(values, dtype=float)
    spread = float(np.nanstd(values))
    if not np.isfinite(spread) or spread == 0:
        return None
    return (values - float(np.nanmean(values))) / spread


def slope_with(activity, found, covariates=None):
    """Activity slope for one recording, or NaN where not identifiable."""
    if found.all() or not found.any():
        return float("nan")
    try:
        fit = logistic_bias(activity, found, covariates=covariates)
    except (ValueError, np.linalg.LinAlgError):
        return float("nan")
    return float(fit["slope"])


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set(args.exclude)

    maps_dir = (Path(args.maps) if args.maps
                else output_root() / "maps")
    neurons_dir = Path(args.maps).parent if args.maps else output_root()

    by_projection = tables_by_projection(load_runs(), neurons_dir, exclude)
    tables = {series: rows for (series, projection), rows
              in by_projection.items() if projection == args.projection}
    if not tables:
        print(f"No per-neuron table from a {args.projection}-projection run.",
              file=sys.stderr)
        return 1

    rows = []
    missing = []
    for series, table in sorted(tables.items()):
        visibility = load_visibility(maps_dir, series)
        if visibility is None:
            missing.append(series)
            continue
        if len(visibility) != len(table):
            print(f"  {series}: {len(visibility)} regions against "
                  f"{len(table)} table rows; skipping", file=sys.stderr)
            continue

        scaled = standardised(visibility)
        if scaled is None:
            print(f"  {series}: probability map has no spread; skipping",
                  file=sys.stderr)
            continue

        activity, _ = columns_from(table, args.measure, METHODS[0])
        keep = np.isfinite(activity) & np.isfinite(visibility)
        correlation = (float(np.corrcoef(activity[keep],
                                         visibility[keep])[0, 1])
                       if keep.sum() > 2 and np.ptp(activity[keep]) > 0
                       else float("nan"))

        area = np.array([float(r["area_px"]) for r in table])
        noise = np.array([float(r["noise_sigma"]) for r in table])
        base = np.column_stack([area, noise])
        full = np.column_stack([area, noise, scaled])

        entry = {"series": series, "protocol": label_protocol(series),
                 "n": len(table), "r_visibility": correlation}
        for method in METHODS:
            _, found = columns_from(table, args.measure, method)
            plain = slope_with(activity, found)
            adjusted = slope_with(activity, found, base)
            held = slope_with(activity, found, full)
            entry[f"{method}_plain"] = plain
            entry[f"{method}_adjusted"] = adjusted
            entry[f"{method}_held"] = held
            entry[f"{method}_change"] = held - adjusted
        rows.append(entry)

    if missing:
        print(f"  No cellprob map for: {', '.join(missing)}", file=sys.stderr)
    if not rows:
        print("No recording had both a probability map and a table.",
              file=sys.stderr)
        return 1

    total = sum(entry["n"] for entry in rows)
    print(f"\n{len(rows)} recordings, {total} labelled neurons, "
          f"{args.projection} projection")
    print(f"Activity measured as {args.measure}")

    print("\n" + "-" * 74)
    print("  Step 1. Are active neurons brighter where Cellpose looks?")
    print("-" * 74)
    print(f"  {'series':<8}{'protocol':<12}{'r(activity, cellprob)':>23}"
          f"{'neurons':>10}")
    for entry in rows:
        print(f"  {entry['series']:<8}{entry['protocol']:<12}"
              f"{entry['r_visibility']:>23.3f}{entry['n']:>10}")

    values = [entry["r_visibility"] for entry in rows
              if np.isfinite(entry["r_visibility"])]
    mean, low, high = bootstrap_ci(values, n=args.bootstrap, seed=args.seed)
    print(f"\n  all recordings {mean:+.3f}  [{low:+.3f}, {high:+.3f}]"
          f"   positive on {sum(v > 0 for v in values)} of {len(values)}")

    groups = {}
    for entry in rows:
        if np.isfinite(entry["r_visibility"]):
            groups.setdefault(entry["protocol"], []).append(
                entry["r_visibility"])
    if len(groups) > 1:
        for protocol, group in sorted(groups.items()):
            mean, low, high = bootstrap_ci(group, n=args.bootstrap,
                                           seed=args.seed)
            print(f"  {protocol:<14}{mean:+.3f}  [{low:+.3f}, {high:+.3f}]"
                  f"   {len(group)} recordings")
        print("\n  The split is the finding. An anatomical label set includes"
              "\n  silent neurons, so activity spans its full range and the"
              "\n  coupling to brightness is visible. A hand-drawn set stops"
              "\n  where an annotator could no longer see the cell, which"
              "\n  truncates the range and flattens the correlation.")

    print("\n" + "-" * 74)
    print("  Step 2. DIAGNOSTIC ONLY -- holding visibility fixed")
    print("-" * 74)
    print(f"  {'series':<8}{'cellpose':>10}{'+ vis':>9}{'change':>9}"
          f"{'  |':>3}{'correlation':>13}{'+ vis':>9}{'change':>9}")
    for entry in rows:
        print(f"  {entry['series']:<8}"
              f"{entry['cellpose_adjusted']:>10.3f}"
              f"{entry['cellpose_held']:>9.3f}"
              f"{entry['cellpose_change']:>+9.3f}"
              f"{'  |':>3}"
              f"{entry['correlation_adjusted']:>13.3f}"
              f"{entry['correlation_held']:>9.3f}"
              f"{entry['correlation_change']:>+9.3f}")

    print()
    for method in METHODS:
        changes = [entry[f"{method}_change"] for entry in rows
                   if np.isfinite(entry[f"{method}_change"])]
        if not changes:
            continue
        mean, low, high = bootstrap_ci(changes, n=args.bootstrap,
                                       seed=args.seed)
        print(f"  {method:<12} change {mean:>+8.3f}  [{low:+.3f}, {high:+.3f}]"
              f"   negative on {sum(c < 0 for c in changes)} "
              f"of {len(changes)}")

    print("\n  Do not read a collapse here as the bias having been inherited.")
    print("  Cellpose's probability map is a common effect of activity and")
    print("  morphology, so holding it fixed makes a more active neuron the")
    print("  morphologically weaker one and drives the coefficient down on")
    print("  its own. On the hand-drawn recordings, where activity and")
    print("  visibility are uncorrelated and there is nothing to mediate,")
    print("  the collapse happens anyway. The numbers describe the fit; they")
    print("  do not identify the mechanism.")
    print("\n  H3's mechanism: scripts/check_projection.py, which changes the")
    print("  projection rather than conditioning on what it produced.")

    print("\n" + "=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
