"""Per-neuron analysis of logged runs.

Builds the shared neuron table from runs that already exist, so neither
question below needs new segmentation compute:

- Fusion premise: do the two methods miss the same neurons or different ones?
  Only neurons found by exactly one method are headroom for any fusion.
- Activity bias: does a method's detection rate depend on how active a
  neuron is?

Usage:
    python analyse_neurons.py                 # latest paired run per series
    python analyse_neurons.py --series 02.00
"""
import argparse
import sys
import csv
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activity import detection_summary, neuron_activity, neuron_table
from src.config import output_root
from src.data_loading import frame_rate, load_neurofinder
from src.logger import load_runs

N_QUANTILES = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="Per-neuron detection and activity analysis of logged runs")
    parser.add_argument("--series", default=None,
                        help="Restrict to one series, e.g. 02.00")
    parser.add_argument("--uid", default=None,
                        help="Describe this exact run group rather than the "
                             "newest for the series. A job that just "
                             "produced a run should pass it: with two arrays "
                             "touching one recording at once, 'newest' is "
                             "whichever finished last, and the table then "
                             "describes the other job's run")
    parser.add_argument("--uid-file", default=None,
                        help="Read --uid from this file, which main.py "
                             "writes when given --uid-file")
    parser.add_argument("--activity", default="peak_dff",
                        choices=["peak_dff", "n_events", "event_rate_hz",
                                 "mean_dff"],
                        help="Activity measure to stratify by")
    parser.add_argument("--methods", nargs=2, default=None,
                        metavar=("A", "B"),
                        help="The two conditions to compare, e.g. cellpose "
                             "correlation. Defaults to the two baselines when "
                             "present, otherwise the first two logged")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def group_runs(records: list) -> dict:
    """Group logged runs by the pipeline run they came from.

    Each pipeline run logs one record per method, named '<uid>-<method>', so
    stripping the method suffix recovers the group.
    """
    groups = {}
    for record in records:
        uid = record.get("uid", "")
        method = record.get("method", "")
        if not uid or not method or not uid.endswith(f"-{method}"):
            continue
        if record.get("matches_centroid") is None:
            continue
        groups.setdefault(uid[: -len(method) - 1], {})[method] = record
    return groups


def named_group(groups: dict, uid: str, methods: list = None):
    """One run group by name, with the reason it is unusable if it is.

    Pinning by name is what makes a job's own table its own. Falling back to
    the newest group when the name is absent would reintroduce exactly the
    error this avoids, so an absent or unusable name is an error.
    """
    base = uid[:-1] if uid.endswith("-") else uid
    by_method = groups.get(base)
    if by_method is None:
        # A uid with the method suffix still attached is the likeliest slip.
        for method in ("cellpose", "correlation"):
            if base.endswith(f"-{method}"):
                by_method = groups.get(base[: -len(method) - 1])
                if by_method is not None:
                    base = base[: -len(method) - 1]
                    break
    if by_method is None:
        raise SystemExit(
            f"No logged run group '{base}' with stored match lists. The run "
            "may have failed before logging, or the uid may be from a "
            "different output directory.")
    if len(by_method) < 2:
        raise SystemExit(
            f"Run group '{base}' logged only {len(by_method)} method(s); two "
            "are needed to compare detections.")
    if methods and not set(methods).issubset(by_method):
        raise SystemExit(
            f"Run group '{base}' has {sorted(by_method)}, not {methods}.")
    return base, by_method


def latest_group(groups: dict, series: str = None, methods: list = None):
    """Most recent run group with at least two methods, optionally by series.

    Runs now log more than two conditions (two baselines plus fusion), so a
    group is no longer a pair. Requiring exactly two would silently fall back
    to an older run and report numbers from the wrong one, so instead the
    latest group is taken and `methods` selects which two to compare.
    """
    candidates = []
    for base, by_method in groups.items():
        if len(by_method) < 2:
            continue
        any_record = next(iter(by_method.values()))
        if series and any_record.get("dataset") != series:
            continue
        if methods and not set(methods).issubset(by_method):
            continue
        candidates.append((any_record.get("timestamp", ""), base, by_method))
    if not candidates:
        return None, None
    candidates.sort()
    _, base, by_method = candidates[-1]
    return base, by_method


def stratify(rows: list, measure: str, methods: list,
             n_quantiles: int = N_QUANTILES) -> list:
    """Detection rate per method within activity bins of equal population.

    Equal-population bins rather than equal-width, because activity is
    heavily skewed: equal-width bins would put almost every neuron in the
    first bin.
    """
    values = np.array([row[measure] for row in rows], dtype=np.float64)
    if len(values) == 0:
        return []

    edges = np.quantile(values, np.linspace(0, 1, n_quantiles + 1))
    # Collapse duplicate edges, which happen when the measure is mostly ties
    # (for example n_events = 0 for most neurons).
    edges = np.unique(edges)
    if len(edges) < 2:
        return []

    bin_index = np.clip(np.digitize(values, edges[1:-1], right=False),
                        0, len(edges) - 2)

    table = []
    for b in range(len(edges) - 1):
        in_bin = bin_index == b
        if not in_bin.any():
            continue
        entry = {
            "bin": b + 1,
            "range": f"{edges[b]:.2f} to {edges[b + 1]:.2f}",
            "n": int(in_bin.sum()),
        }
        for method in methods:
            found = np.array([row[f"detected_{method}"] for row in rows])
            entry[method] = float(found[in_bin].mean())
        table.append(entry)
    return table


def main():
    args = parse_args()
    records = load_runs()
    if not records:
        print("No logged runs found. Run main.py first.")
        return

    groups = group_runs(records)
    uid = args.uid
    if uid is None and args.uid_file:
        path = Path(args.uid_file)
        if not path.exists():
            raise SystemExit(f"No uid file at {path}; the run that was "
                             "supposed to write it did not get that far.")
        uid = path.read_text().strip()
        if not uid:
            raise SystemExit(f"{path} is empty.")

    if uid:
        base, by_method = named_group(groups, uid, args.methods)
    else:
        base, by_method = latest_group(groups, args.series, args.methods)
    if base is None:
        print("No run with two or more methods and stored match lists found."
              + (f" (series {args.series})" if args.series else "")
              + (f" (methods {args.methods})" if args.methods else ""))
        return

    if args.methods:
        methods = list(args.methods)
    elif {"cellpose", "correlation"}.issubset(by_method):
        methods = ["cellpose", "correlation"]
    else:
        methods = sorted(by_method)[:2]

    available = sorted(by_method)
    if len(available) > 2:
        print(f"Conditions logged: {', '.join(available)}")
        print(f"Comparing        : {methods[0]} vs {methods[1]} "
              f"(change with --methods)")
    reference = by_method[methods[0]]
    series = reference["dataset"]
    n_frames = reference.get("n_frames_loaded")

    print(f"Run group : {base}")
    print(f"Series    : {series}")
    print(f"Methods   : {', '.join(methods)}")
    print(f"Frames    : {n_frames} of {reference.get('n_frames_total')}")

    # The frame count must match the logged run, or traces would not
    # correspond to the detections being analysed.
    stack, regions, info = load_neurofinder(series, max_frames=n_frames)
    rate_hz = frame_rate(info)

    detections = {m: by_method[m]["matches_centroid"] for m in methods}
    for method, matches in detections.items():
        if len(matches) != len(regions):
            raise ValueError(
                f"{method} logged {len(matches)} matches but the series has "
                f"{len(regions)} regions; the runs and data disagree.")

    activity = neuron_activity(stack, regions, rate_hz)
    rows = neuron_table(regions, activity, detections)

    print("\n--- Fusion premise ---")
    summary = detection_summary(detections, len(regions))
    a, b = methods
    print(f"  labelled neurons      : {summary['n_gt']}")
    print(f"  found by both         : {summary['both']}")
    print(f"  only {a:<17}: {summary[f'only_{a}']}")
    print(f"  only {b:<17}: {summary[f'only_{b}']}")
    print(f"  found by neither      : {summary['neither']}")
    print(f"  recall {a:<15}: {summary[f'recall_{a}']:.3f}")
    print(f"  recall {b:<15}: {summary[f'recall_{b}']:.3f}")
    print(f"  union recall          : {summary['union_recall']:.3f}")
    print(f"  disjoint fraction     : {summary['disjoint_fraction']:.3f}"
          f"  <- found by exactly one method")
    print(f"  GAIN OVER BEST        : {summary['gain_over_best']:+.3f}"
          f"  <- what fusion could add over {summary['best_method']} alone")
    print(f"  unreachable           : {summary['unreachable']:.3f}"
          f"  <- no combination of these two can find these")

    print(f"\n--- Activity bias ({args.activity}) ---")
    table = stratify(rows, args.activity, methods)
    if table:
        header = f"  {'bin':>3}  {'range':>22}  {'n':>4}"
        for method in methods:
            header += f"  {method:>12}"
        print(header)
        for entry in table:
            line = f"  {entry['bin']:>3}  {entry['range']:>22}  {entry['n']:>4}"
            for method in methods:
                line += f"  {entry[method]:>12.3f}"
            print(line)
        print("  (values are the fraction of neurons in that activity bin "
              "detected by each method)")
    else:
        print("  not enough spread in this measure to form bins")

    out_dir = Path(args.output_dir) if args.output_dir else output_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"neurons_{base}.csv"
    with open(target, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-neuron table: {target}")


if __name__ == "__main__":
    main()
