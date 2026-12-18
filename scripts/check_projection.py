"""Why is Cellpose activity-biased? H3's mechanism, tested by manipulation.

H3 found Cellpose activity-biased on 15 of 18 recordings (+0.308 [0.137,
0.459]) despite reading only a time projection. The candidate explanation is
that the projection is not activity-blind: a neuron that fires more is
brighter in a time average, so a morphological detector inherits some activity
dependence through its input.

`check_visibility.py` tried to establish that by adjustment, holding
Cellpose's own probability map fixed and refitting. That test does not work,
and its own output shows why: on the six hand-drawn recordings the activity
and visibility are uncorrelated (+0.007 [-0.062, +0.072]), so there is nothing
for visibility to mediate, yet Cellpose's slope still swings by -0.902. An
adjustment cannot separate mediation from over-adjustment, because the
probability map is a common effect of activity and morphology: holding it
fixed, a more active neuron must be morphologically weaker, which manufactures
a negative coefficient whether or not any mediation exists.

So this asks the question the other way round, by changing the input instead
of conditioning on it. A maximum projection is more activity-sensitive than a
mean projection by construction: a neuron that fires rarely contributes its
peak to the maximum and almost nothing to the average. If Cellpose's bias is
inherited through its input, then

    slope(max projection) > slope(mean projection)

within each recording. That is a manipulation, paired within recording, and
nothing downstream of activity is conditioned on.

The temporal detector is the null control. The projection feeds Cellpose
alone, so the correlation detector's slope must come out the same in both
runs; whatever it does move is the floor below which a Cellpose difference
means nothing.

Needs runs at both projections on the same series; see jobs/run_projection.sh.
Offline from the per-neuron tables once they exist: no GPU, no image data.

    python scripts/check_projection.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activity import logistic_bias
from src.config import output_root, warn_if_paths_unset
from src.logger import load_runs
from src.splits import SATURATED_METRIC_SERIES, label_protocol
from scripts.analyse_hypotheses import (as_bool, bootstrap_ci,
                                        runs_for_hypothesis)

MEASURE = "n_events"
PROJECTIONS = ("mean", "max")

# The projection never reaches the temporal path, so this detector's slope is
# expected to be identical across the pair. It is carried through the whole
# analysis as the floor for what counts as a real difference.
CONTROL_METHOD = "correlation"
TEST_METHOD = "cellpose"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test whether Cellpose's activity bias is inherited from "
                    "its projection, by changing the projection")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES))
    parser.add_argument("--measure", default=MEASURE,
                        choices=("n_events", "peak_dff"))
    parser.add_argument("--neurons", default=None,
                        help="Directory of neurons_*.csv "
                             "(default: the output root)")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    # The comparison spans two experiments: the max-projection runs are
    # logged under h3, the mean-projection half comes from h1. Everything
    # else that logs a mean projection (H2a's denoised arm, H2b's motion
    # sweep) ran later on the same recordings, so without this the newest
    # table for (series, mean) is a deliberately altered movie and the
    # result is a comparison with the perturbation rather than with the
    # projection.
    parser.add_argument("--hypothesis", nargs="*", default=["h1", "h3"],
                        help="Only read runs logged under these hypotheses. "
                             "Pass nothing to pool every run, which mixes "
                             "perturbed arms into the mean-projection half")
    return parser.parse_args()


def runs_by_projection(records):
    """Map each run group to the series, projection and time it ran.

    The projection is taken from the cellpose record: it is the only stage the
    setting affects, and the correlation record leaves the column empty.
    `analyse_neurons.py` names its table after the run group, so without this
    the two projections' tables cannot be told apart, and the ordinary
    loader keeps only the newest table per series, which would silently
    discard one half of every pair.
    """
    index = {}
    for record in records:
        uid = record.get("uid", "")
        method = record.get("method", "")
        series = record.get("dataset")
        if not uid or not method or not series:
            continue
        suffix = f"-{method}"
        group = uid[:-len(suffix)] if uid.endswith(suffix) else uid
        entry = index.setdefault(group, {"series": series, "projection": "",
                                         "timestamp": ""})
        entry["timestamp"] = max(entry["timestamp"],
                                 record.get("timestamp", "") or "")
        if method == TEST_METHOD:
            entry["projection"] = (record.get("projection") or "").strip()
    return index


def tables_by_projection(records, directory, exclude):
    """Newest per-neuron table for each (series, projection) pair."""
    index = runs_by_projection(records)
    newest = {}

    for path in sorted(Path(directory).glob("neurons_*.csv")):
        entry = index.get(path.stem[len("neurons_"):])
        if entry is None or not entry["projection"]:
            continue
        series = entry["series"]
        if series in exclude:
            continue
        key = (series, entry["projection"])
        if key not in newest or entry["timestamp"] >= newest[key][0]:
            newest[key] = (entry["timestamp"], path)

    tables = {}
    for key, (_, path) in sorted(newest.items()):
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            tables[key] = rows
    return tables


def columns_from(rows, measure, method):
    activity = np.array([float(row[measure]) for row in rows], dtype=float)
    found = np.array([as_bool(row[f"detected_{method}"]) for row in rows],
                     dtype=bool)
    return activity, found


def slope_for(rows, measure, method):
    """Activity slope for one method on one recording, or NaN."""
    activity, found = columns_from(rows, measure, method)
    if found.all() or not found.any():
        # No contrast to fit: the slope is not identifiable rather than zero.
        return float("nan")
    return float(logistic_bias(activity, found)["slope"])


def found_by_half(rows, measure, method):
    """Share of the quieter and the busier half of the labelled neurons found.

    The halves are split by rank, so each holds half the neurons even when
    many share an activity of zero. This shows what a steeper slope means in
    plain terms: whether the busy neurons are found more, or the quiet ones
    less.
    """
    activity, found = columns_from(rows, measure, method)
    order = np.argsort(activity, kind="stable")
    quiet, busy = order[: len(order) // 2], order[len(order) // 2:]
    return float(found[quiet].mean()), float(found[busy].mean())


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set(args.exclude)

    directory = Path(args.neurons) if args.neurons else output_root()
    records = load_runs()
    wanted = set(args.hypothesis)
    if wanted:
        kept = runs_for_hypothesis(records, wanted)
        print(f"Reading {len(kept)} run(s) under "
              f"{', '.join(sorted(wanted))}, of {len(records)} in the log")
        records = kept
    else:
        print(f"Pooling all {len(records)} runs ACROSS HYPOTHESES. "
              "Perturbed arms are mixed in; not a reportable result.")
    tables = tables_by_projection(records, directory, exclude)
    if not tables:
        print("No per-neuron table could be matched to a projection. Run "
              "jobs/run_projection.sh, then analyse_neurons.py.",
              file=sys.stderr)
        return 1

    paired = sorted({series for series, _ in tables}
                    & {series for series, projection in tables
                       if projection == PROJECTIONS[1]}
                    & {series for series, projection in tables
                       if projection == PROJECTIONS[0]})
    if not paired:
        have = sorted({projection for _, projection in tables})
        print(f"Need both projections on the same series; found only "
              f"{', '.join(have) or 'none'}.", file=sys.stderr)
        return 1

    rows = []
    mismatched = []
    for series in paired:
        mean_rows = tables[(series, "mean")]
        max_rows = tables[(series, "max")]
        if len(mean_rows) != len(max_rows):
            mismatched.append(f"{series} ({len(mean_rows)} vs "
                              f"{len(max_rows)} neurons)")
            continue

        # The projection changes nothing upstream of the traces, so the
        # activity column must be identical in both tables. If it is not, the
        # two runs preprocessed differently and the pair is not comparable --
        # which would quietly turn a preprocessing difference into the result.
        mean_activity, _ = columns_from(mean_rows, args.measure, TEST_METHOD)
        max_activity, _ = columns_from(max_rows, args.measure, TEST_METHOD)
        if not np.allclose(mean_activity, max_activity, rtol=1e-6, atol=1e-9):
            mismatched.append(f"{series} (activity differs between runs)")
            continue

        rows.append({
            "series": series,
            "protocol": label_protocol(series),
            "n": len(mean_rows),
            "test_mean": slope_for(mean_rows, args.measure, TEST_METHOD),
            "test_max": slope_for(max_rows, args.measure, TEST_METHOD),
            "control_mean": slope_for(mean_rows, args.measure,
                                      CONTROL_METHOD),
            "control_max": slope_for(max_rows, args.measure, CONTROL_METHOD),
            "halves_mean": found_by_half(mean_rows, args.measure, TEST_METHOD),
            "halves_max": found_by_half(max_rows, args.measure, TEST_METHOD),
        })

    if mismatched:
        print(f"  Skipped {len(mismatched)}: {'; '.join(mismatched)}",
              file=sys.stderr)
    if not rows:
        print("No comparable pair survived the consistency checks.",
              file=sys.stderr)
        return 1

    for row in rows:
        row["test_change"] = row["test_max"] - row["test_mean"]
        row["control_change"] = row["control_max"] - row["control_mean"]

    print(f"\n{len(rows)} recordings with both projections")
    print(f"Activity measured as {args.measure}; slopes are log-odds per "
          f"standard deviation")

    print("\n" + "-" * 76)
    print("  Cellpose's activity slope, mean against max projection")
    print("-" * 76)
    print(f"  {'series':<8}{'protocol':<12}{'n':>5}{'mean':>9}{'max':>9}"
          f"{'change':>9}{'control':>10}")
    for row in rows:
        print(f"  {row['series']:<8}{row['protocol']:<12}{row['n']:>5}"
              f"{row['test_mean']:>9.3f}{row['test_max']:>9.3f}"
              f"{row['test_change']:>+9.3f}{row['control_change']:>+10.3f}")

    test = np.array([row["test_change"] for row in rows], dtype=float)
    control = np.array([row["control_change"] for row in rows], dtype=float)
    usable = test[np.isfinite(test)]

    print("\n" + "-" * 76)
    print("  Is the change bigger than the control's?")
    print("-" * 76)
    for label, values in (("Cellpose (projection changed)", test),
                          (f"{CONTROL_METHOD} (projection not read)",
                           control)):
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            print(f"  {label:<34} no identifiable slopes")
            continue
        mean, low, high = bootstrap_ci(finite, n=args.bootstrap,
                                       seed=args.seed)
        print(f"  {label:<34}{mean:>+8.3f}  [{low:+.3f}, {high:+.3f}]"
              f"   steeper on {int((finite > 0).sum())} of {finite.size}")

    if usable.size >= 2:
        try:
            from scipy.stats import binomtest, wilcoxon
            steeper = int((usable > 0).sum())
            print(f"\n  sign test p = "
                  f"{binomtest(steeper, usable.size, 0.5).pvalue:.2e}, "
                  f"wilcoxon p = {wilcoxon(usable).pvalue:.2e}")
        except ImportError:
            pass

    noise = control[np.isfinite(control)]
    if noise.size and usable.size:
        floor = float(np.abs(noise).max())
        print(f"\n  Largest control movement: {floor:.3f}. Cellpose changes "
              f"bigger than that\n  on "
              f"{int((np.abs(usable) > floor).sum())} of {usable.size} "
              f"recordings.")

    by_protocol = {}
    for row in rows:
        if np.isfinite(row["test_change"]):
            by_protocol.setdefault(row["protocol"], []).append(
                row["test_change"])
    if len(by_protocol) > 1:
        print("\n" + "-" * 76)
        print("  By annotation protocol")
        print("-" * 76)
        intervals = {}
        for protocol, values in sorted(by_protocol.items()):
            mean, low, high = bootstrap_ci(values, n=args.bootstrap,
                                           seed=args.seed)
            intervals[protocol] = (mean, low, high, len(values))
            print(f"  {protocol:<14}{mean:>+8.3f}  [{low:+.3f}, {high:+.3f}]"
                  f"   {len(values)} recordings")

        # Stated from the numbers rather than asserted. An earlier version
        # printed a fixed explanation for why the hand-drawn group should
        # show less, which the data then contradicted.
        if len(intervals) == 2:
            (first, a), (second, b) = sorted(intervals.items())
            overlap = a[1] <= b[2] and b[1] <= a[2]
            if overlap:
                print("\n  The intervals overlap, so the two protocols are "
                      "not distinguished\n  here. The effect is present in "
                      "both.")
            else:
                larger = first if a[0] > b[0] else second
                print(f"\n  The effect is larger in the {larger} group and "
                      f"the intervals do not\n  overlap. With "
                      f"{min(a[3], b[3])} recordings in the smaller group, "
                      f"treat that as a lead\n  rather than a result.")


    print("\n" + "-" * 76)
    print("  Share of each half found by Cellpose, averaged over recordings")
    print("-" * 76)
    for index, half in enumerate(("quieter half", "busier half")):
        on_mean = [row["halves_mean"][index] for row in rows]
        on_max = [row["halves_max"][index] for row in rows]
        change = [b - a for a, b in zip(on_mean, on_max, strict=True)]
        mean, low, high = bootstrap_ci(change, n=args.bootstrap, seed=args.seed)
        print(f"  {half:<14} mean image {np.mean(on_mean):.3f}  max image "
              f"{np.mean(on_max):.3f}  change {mean:+.3f} [{low:+.3f}, "
              f"{high:+.3f}]  lower on {sum(c < 0 for c in change)} of "
              f"{len(change)}")
    print("\n" + "=" * 76)
    print("  A positive change means the more activity-sensitive projection")
    print("  makes Cellpose more activity-biased, so the bias is inherited")
    print("  from its input. The control bounds what a null difference looks")
    print("  like. A change at or below the control floor leaves H3's")
    print("  mechanism open rather than settled.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
