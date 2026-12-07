"""H2a: does denoising help the temporal detector and not the morphological one?

The prediction is a difference between two gains, not a gain. Denoising adds
little to a time average, because averaging already suppresses independent
noise, but it does restore a single pixel's time series, which is what the
correlation map reads and nothing else in the pipeline does. So the temporal
detector should gain and the morphological one should not, and what has to be
reported is the gap between those two gains, paired within each recording.

Reading only "denoising improved F1" would not test that. Both detectors run
on the same movie, so anything that makes the movie better helps both, and a
shared gain is a fact about the recording rather than about where each
detector's evidence comes from. The paired difference between the two gains
is the quantity with the confound removed, and it is what this reports.

The design is H3's, run the other way round. There, a more activity-sensitive
input made the morphological detector more activity-biased on 18 of 18
recordings while the temporal one moved not at all, because the projection never
reaches it. Here the manipulation reaches the temporal detector and the claim
is that the morphological one is the unmoved control. Each recording is
compared with itself; the only difference between a pair is the movie.

Reads the experiment log and the per-neuron tables. No GPU, no image data.

    python scripts/analyse_denoise.py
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

from src.config import output_root, warn_if_paths_unset
from src.logger import load_runs
from src.splits import SATURATED_METRIC_SERIES, label_protocol
from scripts.analyse_hypotheses import as_bool, bootstrap_ci

HYPOTHESIS = "h2a"
METRIC = "f1_centroid"
MEASURE = "n_events"
ARMS = ("raw", "denoised")
# The detector the manipulation is supposed to reach, and the one it is not.
TEST_METHOD = "correlation"
CONTROL_METHOD = "cellpose"
METHODS = (TEST_METHOD, CONTROL_METHOD)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read the denoising arm: does restoring a pixel's time "
                    "series help the detector that reads it?")
    parser.add_argument("--hypothesis", default=HYPOTHESIS)
    parser.add_argument("--metric", default=METRIC)
    parser.add_argument("--measure", default=MEASURE,
                        help="Activity measure for the per-neuron section")
    # `--neurons` is the name the other analyses use for this, and the
    # tables are now kept in the repository under experiments/neurons, so
    # every script in docs/reproduce.md is invoked the same way. A reproducer
    # who hits "unrecognized arguments" on the fifth of five commands has
    # been failed by the instructions, not by the code.
    parser.add_argument("--output-dir", "--neurons", dest="output_dir",
                        default=None,
                        help="Where the per-neuron tables are "
                             "(default: the output root)")
    parser.add_argument("--include-saturated", action="store_true",
                        help="Keep the recordings whose centroid matching "
                             "saturates. They are excluded by default "
                             "because a score at the ceiling cannot move")
    return parser.parse_args()


def arm_of(record):
    """Which arm a logged run belongs to, from the movie it was given.

    The two arms differ in exactly one logged field, and that is the point:
    a run with no movie source read the recording as it came. A perturbation
    that is not a movie swap is not part of this comparison at all, so it is
    neither arm rather than being folded into the raw one.
    """
    perturbation = (record.get("perturbation") or "none").strip()
    if perturbation == "none":
        return "raw"
    if perturbation == "movie" and (record.get("movie_source") or "").strip():
        return "denoised"
    return None


def scores_by_arm(records, hypothesis, metric):
    """{series: {arm: {method: score}}} for the runs under one tag."""
    scores = {}
    for record in records:
        if (record.get("hypothesis") or "").strip() != hypothesis:
            continue
        method = record.get("method")
        series = record.get("dataset")
        if method not in METHODS or not series:
            continue
        arm = arm_of(record)
        if arm is None:
            continue
        try:
            value = float(record.get(metric))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        # Later runs of the same arm replace earlier ones; a rerun of a
        # failed task is the run that counts.
        timestamp = record.get("timestamp", "") or ""
        entry = scores.setdefault(series, {}).setdefault(arm, {})
        previous = entry.get(method)
        if previous is None or timestamp >= previous[0]:
            entry[method] = (timestamp, value)
    return {series: {arm: {method: value for method, (_, value)
                           in by_method.items()}
                     for arm, by_method in by_arm.items()}
            for series, by_arm in scores.items()}


def paired(scores, exclude):
    """Recordings with both arms and both methods, in series order."""
    complete = []
    for series in sorted(scores):
        if series in exclude:
            continue
        by_arm = scores[series]
        if not all(arm in by_arm for arm in ARMS):
            continue
        if not all(method in by_arm[arm]
                   for arm in ARMS for method in METHODS):
            continue
        complete.append(series)
    return complete


def runs_by_arm(records, hypothesis):
    """Map each run group to its series, arm and time, for the tables.

    `analyse_neurons.py` names its table after the run group, so without
    this the two arms' tables cannot be told apart, and the ordinary loader
    keeps only the newest table per series, which would silently discard one
    half of every pair. The arm is read from the cellpose record because both
    records of a run carry the same movie source, and taking it from one of
    them keeps a half-logged run from counting as both arms.
    """
    index = {}
    for record in records:
        if (record.get("hypothesis") or "").strip() != hypothesis:
            continue
        uid = record.get("uid", "")
        method = record.get("method", "")
        series = record.get("dataset")
        if not uid or not method or not series:
            continue
        suffix = f"-{method}"
        group = uid[:-len(suffix)] if uid.endswith(suffix) else uid
        entry = index.setdefault(group, {"series": series, "arm": None,
                                         "timestamp": ""})
        entry["timestamp"] = max(entry["timestamp"],
                                 record.get("timestamp", "") or "")
        if method == CONTROL_METHOD:
            entry["arm"] = arm_of(record)
    return index


def tables_by_arm(records, directory, hypothesis, exclude):
    """Newest per-neuron table for each (series, arm) pair."""
    index = runs_by_arm(records, hypothesis)
    newest = {}
    for path in sorted(Path(directory).glob("neurons_*.csv")):
        entry = index.get(path.stem[len("neurons_"):])
        if entry is None or entry["arm"] is None:
            continue
        if entry["series"] in exclude:
            continue
        key = (entry["series"], entry["arm"])
        if key not in newest or entry["timestamp"] >= newest[key][0]:
            newest[key] = (entry["timestamp"], path)

    tables = {}
    for key, (_, path) in sorted(newest.items()):
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            tables[key] = rows
    return tables


def rescued(raw_rows, denoised_rows, method, measure):
    """Activity of the neurons this method found only after denoising.

    H2a's interesting case is the quiet neurons. If denoising helps the
    temporal detector, it should help it most where the time series was
    weakest, which is the population H3 showed both detectors miss. Returns
    the activity of the newly found neurons and of those still missed, so the
    two can be compared rather than only counted.
    """
    if len(raw_rows) != len(denoised_rows):
        return None
    before = np.array([as_bool(row[f"detected_{method}"])
                       for row in raw_rows], dtype=bool)
    after = np.array([as_bool(row[f"detected_{method}"])
                      for row in denoised_rows], dtype=bool)
    activity = np.array([float(row[measure]) for row in denoised_rows],
                        dtype=float)
    return {"gained": activity[~before & after],
            "lost": activity[before & ~after],
            "still_missed": activity[~before & ~after],
            "n": len(activity)}


def report_scores(scores, series_list, metric):
    print("\n" + "-" * 76)
    print(f"  {metric}: raw against denoised")
    print("-" * 76)
    print(f"  {'series':<8}{'protocol':<12}"
          f"{'corr raw':>10}{'corr dn':>9}{'gain':>8}"
          f"{'cp raw':>9}{'cp dn':>8}{'gain':>8}{'diff':>8}")

    gains = {method: [] for method in METHODS}
    differences = []
    for series in series_list:
        by_arm = scores[series]
        row = {}
        for method in METHODS:
            row[method] = {arm: by_arm[arm][method] for arm in ARMS}
            gains[method].append(row[method]["denoised"] - row[method]["raw"])
        difference = gains[TEST_METHOD][-1] - gains[CONTROL_METHOD][-1]
        differences.append(difference)
        print(f"  {series:<8}{label_protocol(series):<12}"
              f"{row[TEST_METHOD]['raw']:>10.3f}"
              f"{row[TEST_METHOD]['denoised']:>9.3f}"
              f"{gains[TEST_METHOD][-1]:>+8.3f}"
              f"{row[CONTROL_METHOD]['raw']:>9.3f}"
              f"{row[CONTROL_METHOD]['denoised']:>8.3f}"
              f"{gains[CONTROL_METHOD][-1]:>+8.3f}"
              f"{difference:>+8.3f}")
    return gains, np.array(differences, dtype=float)


def report_difference(gains, differences):
    print("\n" + "-" * 76)
    print("  Is the gain bigger for the detector that reads the time series?")
    print("-" * 76)
    n = len(differences)
    if n == 0:
        # Reading the result before the array has finished is the normal way
        # to check on it, so this says so rather than raising on an empty
        # mean and losing the tables printed above.
        print("  No recording has both arms yet, so there is nothing to")
        print("  compare. Wait for jobs/run_h2a.sh to finish and rerun.")
        return
    for method, label in ((TEST_METHOD, "correlation (reads a pixel's trace)"),
                          (CONTROL_METHOD, "cellpose (reads a time average)")):
        values = np.array(gains[method], dtype=float)
        _, low, high = bootstrap_ci(values)
        better = int((values > 0).sum())
        print(f"  {label:<38}{values.mean():>+8.3f}  "
              f"[{low:+.3f}, {high:+.3f}]   better on {better} of {n}")

    _, low, high = bootstrap_ci(differences)
    wins = int((differences > 0).sum())
    print(f"\n  {'difference of the two gains':<38}{differences.mean():>+8.3f}"
          f"  [{low:+.3f}, {high:+.3f}]   larger on {wins} of {n}")

    try:
        from scipy.stats import binomtest, wilcoxon
        sign_p = binomtest(wins, n, 0.5).pvalue
        nonzero = differences[differences != 0]
        wilcoxon_p = (wilcoxon(nonzero).pvalue if len(nonzero) >= 6
                      else float("nan"))
        print(f"\n  sign test p = {sign_p:.3g}, wilcoxon p = {wilcoxon_p:.3g}")
    except ImportError:
        pass

    print("\n  The control is not a null by construction here, unlike H3's.")
    print("  Denoising changes the movie both detectors read, so a shared")
    print("  gain is expected and is not the result. What the hypothesis")
    print("  predicts is that the temporal detector gains MORE, and the")
    print("  interval on the difference is the test of that.")
    if low <= 0 <= high:
        print("\n  The interval on the difference spans zero: the two")
        print("  detectors gained by amounts these recordings cannot tell")
        print("  apart. Whatever either of them gained, the evidence here")
        print("  does not place it in one evidence source rather than both.")
    elif low > 0:
        print("\n  The temporal detector gains more, by a margin that does")
        print("  not include zero. Denoising reaches the evidence source it")
        print("  was predicted to reach.")
    else:
        print("\n  The MORPHOLOGICAL detector gains more, which is the")
        print("  opposite of the prediction. Before reporting it, check")
        print("  whether the denoiser altered the time average; it should")
        print("  barely move, and if it did, the manipulation was not the")
        print("  one described.")


def report_rescued(tables, series_list, measure):
    usable = [s for s in series_list
              if (s, "raw") in tables and (s, "denoised") in tables]
    if not usable:
        print("\n  No per-neuron tables for either arm, so which neurons the")
        print("  gain came from cannot be read. The tables are written by")
        print("  analyse_neurons.py at the end of each task in run_h2a.sh.")
        return

    print("\n" + "-" * 76)
    print(f"  Which neurons the temporal detector gained ({measure})")
    print("-" * 76)
    print(f"  {'series':<8}{'gained':>8}{'lost':>7}"
          f"{'median activity: gained':>26}{'still missed':>15}")

    quieter = []
    for series in usable:
        outcome = rescued(tables[(series, "raw")], tables[(series, "denoised")],
                          TEST_METHOD, measure)
        if outcome is None:
            print(f"  {series:<8}  the two arms list different neuron counts")
            continue
        gained_median = (float(np.median(outcome["gained"]))
                         if outcome["gained"].size else float("nan"))
        missed_median = (float(np.median(outcome["still_missed"]))
                         if outcome["still_missed"].size else float("nan"))
        print(f"  {series:<8}{outcome['gained'].size:>8}"
              f"{outcome['lost'].size:>7}{gained_median:>26.2f}"
              f"{missed_median:>15.2f}")
        if np.isfinite(gained_median) and np.isfinite(missed_median):
            quieter.append(gained_median - missed_median)

    if quieter:
        values = np.array(quieter, dtype=float)
        _, low, high = bootstrap_ci(values)
        print("\n  Gained neurons are this much more active than the ones")
        print(f"  still missed: {values.mean():+.2f} "
              f"[{low:+.2f}, {high:+.2f}] over {len(values)} recordings.")
        if high < 0:
            print("  Negative: the gain came from the quiet neurons, which is")
            print("  where a restored time series should help most.")
        elif low > 0:
            print("  Positive: the gain came from neurons that were already")
            print("  the more active of those missed, not from the quietest.")


def main():
    args = parse_args()
    warn_if_paths_unset()

    records = load_runs()
    if not records:
        print("No logged runs found.", file=sys.stderr)
        return 1

    exclude = set() if args.include_saturated else set(SATURATED_METRIC_SERIES)
    scores = scores_by_arm(records, args.hypothesis, args.metric)
    if not scores:
        print(f"No runs logged under hypothesis {args.hypothesis!r}. Run "
              f"jobs/run_denoise.sh then jobs/run_h2a.sh, and rebuild "
              f"experiments.csv.", file=sys.stderr)
        return 1

    series_list = paired(scores, exclude)
    if not series_list:
        have = {series: sorted(by_arm) for series, by_arm in scores.items()}
        print("No recording has both arms with both methods logged.",
              file=sys.stderr)
        print(f"  found: {have}", file=sys.stderr)
        return 1

    print(f"\n{len(series_list)} recordings with both arms")
    missing = sorted(set(scores) - set(series_list) - exclude)
    if missing:
        print(f"  Incomplete and left out: {', '.join(missing)}")

    gains, differences = report_scores(scores, series_list, args.metric)
    report_difference(gains, differences)

    directory = Path(args.output_dir) if args.output_dir else output_root()
    tables = tables_by_arm(records, directory, args.hypothesis, exclude)
    report_rescued(tables, series_list, args.measure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
