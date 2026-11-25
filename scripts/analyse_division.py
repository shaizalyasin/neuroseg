"""Division of labour between the two detectors, for H1.

H1 asked whether fusing morphological and temporal evidence beats either
alone, and found that it does on only 3 of 18 recordings. Read as a test of
complementarity that is a negative result, and it invites the conclusion
that the two detectors carry the same information.

They do not. They are good at different halves of the task, and the
experiment log already says so -- it scores every run under two matching
criteria:

    f1_centroid   a prediction matches a label when their centroids fall
                  within CENTROID_THRESHOLD_PX. Asks only "is there a
                  neuron near here?"
    f1_iou50      a prediction matches when the masks overlap at IoU >= 0.5.
                  Also asks "is this the right shape?"

The ratio between them is how much of a detector's score survives once
shape counts. A detector that finds neurons in the right place but draws
them wrongly keeps a small fraction; one that delineates them keeps most of
it. `inclusion` and `exclusion` are the pixel-level version of the same
question, measured over matched pairs only:

    inclusion     fraction of a true region's pixels the prediction covers
    exclusion     fraction of a prediction's pixels inside the true region

So this script reports no new measurement. It pairs columns that every run
already wrote, which is the point: the claim has to be reproducible from
the log rather than worked out once by hand.

    python scripts/analyse_division.py

Read against H3 and H2a, which both find that the morphological detector
reads a time summary and little else. If that is what Cellpose reads, then
the shape information has to be coming from somewhere the correlation map
does not look, and this is where that shows up as a number.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import warn_if_paths_unset
from src.logger import load_runs
from src.splits import SATURATED_METRIC_SERIES, exclusion_reason
from scripts.analyse_hypotheses import (BASELINES, PRIMARY_FUSION,
                                        bootstrap_ci,
                                        latest_by_series_and_method,
                                        runs_for_hypothesis)

# Centroid matching is the lenient criterion and the denominator throughout.
LENIENT = "f1_centroid"
# IoU 0.5 is the headline. IoU 0.3 is reported beside it because 0.5 is
# strict for cells a few pixels across, and a conclusion that only holds at
# one threshold is a conclusion about the threshold.
STRICT = ("f1_iou50", "f1_iou30")
PIXEL_RATES = ("inclusion", "exclusion")

METHODS = (BASELINES[0], BASELINES[1], PRIMARY_FUSION)

# A ratio needs a denominator. Below this the lenient score is too small for
# the ratio to mean anything, and dividing by it manufactures noise that
# looks like an effect.
MIN_LENIENT = 0.05


def parse_args():
    parser = argparse.ArgumentParser(
        description="How much of each detector's score survives when shape "
                    "starts to count")
    parser.add_argument("--hypothesis", default="h1",
                        help="Which runs to read. The division of labour is "
                             "a property of the detectors, so it is read "
                             "from the unperturbed H1 runs")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    # Defaults match scripts/analyse_hypotheses.py, so both halves of H1 are
    # read off the same recordings. 03.00 matters more here than anywhere
    # else: it is excluded *because* centroid matching saturates at its
    # neuron density -- centroid F1 0.923 against IoU-50 F1 0.164 -- and
    # that ratio is the quantity this script reports. Including it would let
    # the one recording whose lenient score is known to be meaningless set
    # the scale of the effect.
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES),
                        help="Series to leave out of the pooled result")
    parser.add_argument("--include-all", action="store_true",
                        help="Pool every recording, excluding none. Shows "
                             "what the exclusions are doing")
    return parser.parse_args()


def sign_test(differences):
    """Exact two-sided sign test. Ties are dropped, as the test requires.

    Reported next to every interval because a mean with a bootstrap interval
    says how big an effect is, and this says how consistent it is. An effect
    carried by three recordings out of eighteen and one that holds on all
    eighteen can share a mean.
    """
    values = [d for d in differences if np.isfinite(d) and d != 0.0]
    if not values:
        return 0, 0, float("nan")
    n = len(values)
    negative = sum(1 for d in values if d < 0)
    k = min(negative, n - negative)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return negative, n, min(1.0, 2.0 * tail / (2 ** n))


def tables(records, hypothesis, exclude):
    """One {series: {method: value}} table per metric, newest run per pair."""
    kept = [r for r in runs_for_hypothesis(records, hypothesis)
            if r.get("dataset") not in exclude]
    return {metric: latest_by_series_and_method(kept, metric)
            for metric in (LENIENT,) + STRICT + PIXEL_RATES}


def retention(by_metric, strict, method):
    """Per recording: strict score as a fraction of the lenient one.

    Returned keyed by series so the comparison between methods can be
    paired. A recording where either score is missing, or where the lenient
    score is too small to divide by, is absent rather than zero -- it is a
    recording the question was not answerable on, not one where the answer
    was nothing.
    """
    lenient_table = by_metric[LENIENT]
    strict_table = by_metric[strict]
    out = {}
    for series, scores in lenient_table.items():
        base = scores.get(method)
        top = strict_table.get(series, {}).get(method)
        if base is None or top is None or base < MIN_LENIENT:
            continue
        out[series] = top / base
    return out


def paired(left, right):
    """(series, left - right) on recordings where both are defined."""
    shared = sorted(set(left) & set(right))
    return shared, [left[s] - right[s] for s in shared]


def report_retention(by_metric, strict, args):
    print(f"\n  {strict} as a fraction of {LENIENT}")
    print(f"  {'method':<22}{'retains':>9}{'95% CI':>20}{'n':>5}")

    per_method = {}
    for method in METHODS:
        values = retention(by_metric, strict, method)
        per_method[method] = values
        if not values:
            print(f"  {method:<22}{'--':>9}")
            continue
        mean, low, high = bootstrap_ci(list(values.values()),
                                       n=args.bootstrap, seed=args.seed)
        print(f"  {method:<22}{mean:>8.1%}  [{low:>6.1%}, {high:>6.1%}]"
              f"{len(values):>5}")

    temporal, morphological = BASELINES[1], BASELINES[0]
    _, diffs = paired(per_method.get(temporal, {}),
                      per_method.get(morphological, {}))
    if not diffs:
        return None

    mean, low, high = bootstrap_ci(diffs, n=args.bootstrap, seed=args.seed)
    negative, n, p = sign_test(diffs)
    print(f"\n  {temporal} minus {morphological}: "
          f"{mean:>+.1%}  [{low:>+.1%}, {high:>+.1%}]")
    print(f"  {negative} of {n} recordings, sign test p = {p:.2e}")
    return mean


def report_pixel_rates(by_metric, args):
    """Where the lost score goes: too little of the cell, or too much else."""
    print("\n  Pixel agreement on matched pairs")
    print(f"  {'':<22}{'inclusion':>12}{'exclusion':>12}")
    for method in METHODS:
        row = f"  {method:<22}"
        for metric in PIXEL_RATES:
            values = [scores[method]
                      for scores in by_metric[metric].values()
                      if method in scores]
            if not values:
                row += f"{'--':>12}"
                continue
            mean, _, _ = bootstrap_ci(values, n=args.bootstrap,
                                      seed=args.seed)
            row += f"{mean:>12.3f}"
        print(row)

    temporal, morphological = BASELINES[1], BASELINES[0]
    for metric in PIXEL_RATES:
        table = by_metric[metric]
        left = {s: v[temporal] for s, v in table.items() if temporal in v}
        right = {s: v[morphological] for s, v in table.items()
                 if morphological in v}
        _, diffs = paired(left, right)
        if not diffs:
            continue
        mean, low, high = bootstrap_ci(diffs, n=args.bootstrap,
                                       seed=args.seed)
        negative, n, p = sign_test(diffs)
        print(f"  {metric:<12} {temporal} minus {morphological}: "
              f"{mean:>+.3f}  [{low:>+.3f}, {high:>+.3f}]"
              f"   {negative}/{n}, p = {p:.2e}")


def verdict(gaps):
    print("\n" + "=" * 76)
    usable = [g for g in gaps if g is not None and np.isfinite(g)]
    if not usable:
        print("  Not enough paired recordings to read a division of labour.")
        return
    if max(usable) < 0:
        print("  The temporal detector keeps a smaller share of its score "
              "once shape\n  counts, at every IoU threshold tested. It "
              "locates neurons it cannot\n  delineate, and the "
              "morphological detector does both.")
        print("\n  So H1's result is not that the two detectors are "
              "redundant. They are\n  good at different halves of the task, "
              "which is why fusing them barely\n  moves an F1 that already "
              "counts a located neuron as found.")
    elif min(usable) > 0:
        print("  The temporal detector keeps the LARGER share once shape "
              "counts, which\n  is the opposite of the expected division. "
              "Report it as measured.")
    else:
        print("  The two IoU thresholds disagree on the sign, so this does "
              "not\n  separate the detectors. Report it as undecided rather "
              "than picking\n  the threshold that agrees.")


def main():
    args = parse_args()
    warn_if_paths_unset()

    exclude = set() if args.include_all else set(args.exclude)
    records = load_runs()
    by_metric = tables(records, args.hypothesis, exclude)

    series_seen = sorted(by_metric[LENIENT])
    if not series_seen:
        print(f"No {args.hypothesis} runs in the log. Rebuild it first:\n"
              "  python -c \"from src.logger import rebuild_experiments_csv "
              "as r; r()\"")
        return 1

    print("=" * 76)
    print("  Division of labour: what survives when shape starts to count")
    print("=" * 76)
    print(f"  {len(series_seen)} recordings, hypothesis {args.hypothesis}")
    for series in sorted(exclude):
        print(f"  excluding {series}: {exclusion_reason(series) or 'asked'}")

    gaps = [report_retention(by_metric, strict, args) for strict in STRICT]
    report_pixel_rates(by_metric, args)
    verdict(gaps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
