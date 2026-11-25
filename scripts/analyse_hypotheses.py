"""Answer H1 and H3 from the logged runs and the per-neuron tables.

Pure analysis: it reads what the pipeline already wrote and runs no
segmentation, so it needs no GPU and no image data.

H1, information fusion. Does combining temporal and morphological evidence
detect more neurons than either alone? Reported as paired differences across
recordings with bootstrap confidence intervals, separately for the training
and held-out labs, because a mean over recordings hides which way each one
went.

H3, activity bias. Is the temporal detector biased towards active neurons
while Cellpose is not? Reported as recall stratified by activity and as the
slope of a logistic fit of detection on activity, pooled over neurons with a
bootstrap interval, plus the per-recording slopes behind the pooled number.

    python scripts/analyse_hypotheses.py
    python scripts/analyse_hypotheses.py --exclude 03.00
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
from src.splits import (HELDOUT_LABS, OFF_RATE_SERIES,
                        SATURATED_METRIC_SERIES, TRAIN_LABS,
                        exclusion_reason, lab_of)

# The fusion route under test, and the two single-source baselines it has to
# beat. Only the channel route fuses *evidence*; the other two combine
# finished decisions and are reported alongside for contrast.
PRIMARY_FUSION = "fusion_channels"
BASELINES = ("cellpose", "correlation")
OTHER_FUSIONS = ("fusion_decision", "fusion_score")

# Activity measures from the per-neuron table. Event count is the headline;
# peak amplitude is reported beside it because the two disagree for a neuron
# with a single large transient.
ACTIVITY_MEASURES = ("n_events", "peak_dff")

# Morphology and imaging properties to adjust the activity slope for.
# Both describe how visible a neuron is rather than how active it is,
# which is the confound that makes a purely morphological detector look
# activity-biased: the cells it misses are small and dim, and small dim
# cells fire less. `mean_dff` is deliberately absent -- it is itself an
# activity measure.
CONFOUNDS = ("area_px", "noise_sigma")

N_BOOTSTRAP = 10000
N_BOOTSTRAP_LOGISTIC = 2000
CONFIDENCE = 95.0
ACTIVITY_BINS = 5
MISSING = float("nan")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Answer H1 and H3 from logged runs and neuron tables")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES),
                        help="Series to leave out. Defaults to the ones whose "
                             "metric is known to be invalid, so the headline "
                             "numbers do not depend on remembering a flag")
    parser.add_argument("--include-all", action="store_true",
                        help="Pool every series, including those whose "
                             "metric is unreliable. For inspection, not for "
                             "the reported result")
    parser.add_argument("--metric", default="f1_centroid",
                        help="Metric for H1 (default f1_centroid)")
    # Without this, "newest run per (series, method)" silently reaches into
    # another experiment. H2a and H2b run the same methods on the same
    # recordings and log later, so H1's baselines were being replaced by
    # scores from deliberately altered movies while fusion kept its own --
    # which inverted the headline result with nothing in the output to say
    # so. The same mistake cost 02.00 its max-projection table once already.
    parser.add_argument("--hypothesis", default="h1",
                        help="Only read runs logged under this hypothesis. "
                             "Pass an empty string to pool every run, which "
                             "mixes perturbed and unperturbed arms")
    parser.add_argument("--neurons", default=None,
                        help="Directory of neurons_<series>.csv "
                             "(default: the output root)")
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def bootstrap_ci(values, n=N_BOOTSTRAP, seed=0, confidence=CONFIDENCE):
    """Percentile bootstrap interval for the mean of `values`.

    Resamples the recordings, not the pixels: the claim is that an effect
    holds across recordings, so a recording is the unit that varies.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return MISSING, MISSING, MISSING
    if values.size < 2:
        # One recording still has a mean; it has no spread to resample, and
        # an interval of zero width would read as certainty.
        return float(values.mean()), MISSING, MISSING
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n, values.size))
    estimates = values[draws].mean(axis=1)
    half = (100.0 - confidence) / 2.0
    return (float(values.mean()),
            float(np.percentile(estimates, half)),
            float(np.percentile(estimates, 100.0 - half)))


def describe(label, values, args, width=34):
    mean, low, high = bootstrap_ci(values, n=args.bootstrap, seed=args.seed)
    print(f"  {label:<{width}} {mean:>7.3f}  [{low:>6.3f}, {high:>6.3f}]"
          f"  n={len(values)}")


def runs_for_hypothesis(records, hypothesis):
    """The subset of the log belonging to one experiment.

    `latest_by_series_and_method` below keeps the newest run per series, so
    anything reaching it must already be narrowed to one experiment. Without
    that, H2a's deliberately degraded arms are simply the most recent runs
    for their recordings and silently become the baselines -- which inverted
    H1's headline result once, with nothing in the output to say so.

    An empty or absent `hypothesis` pools everything, which only an explicit
    flag should ask for.
    """
    if not hypothesis:
        return list(records)
    wanted = {hypothesis} if isinstance(hypothesis, str) else set(hypothesis)
    return [r for r in records if (r.get("hypothesis") or "") in wanted]


def latest_by_series_and_method(records, metric):
    """The newest run per (series, method).

    Runs accumulate: a series reappears each time the pipeline changed, and
    only the newest is current. `load_runs` is ordered oldest first, so later
    entries overwrite earlier ones.
    """
    table = {}
    for record in records:
        series = record.get("dataset")
        method = record.get("method")
        if series is None or method is None:
            continue
        if record.get(metric) in (None, ""):
            continue
        try:
            value = float(record[metric])
        except (TypeError, ValueError):
            continue
        table.setdefault(series, {})[method] = value
    return table


def split_of(series):
    if lab_of(series) in TRAIN_LABS:
        return "train"
    if lab_of(series) in HELDOUT_LABS:
        return "heldout"
    return "other"


def grouped(series_list):
    """The three ways H1 is reported, so a mean never hides the split."""
    return (("all recordings", list(series_list)),
            ("training labs", [s for s in series_list
                               if split_of(s) == "train"]),
            ("held-out labs", [s for s in series_list
                               if split_of(s) == "heldout"]))


def paired_differences(table, series_list, method, against):
    """Fusion minus a baseline, on recordings where both ran."""
    diffs = []
    for series in series_list:
        scores = table.get(series, {})
        if method in scores and against in scores:
            diffs.append(scores[method] - scores[against])
    return diffs


def best_single(scores):
    present = [scores[b] for b in BASELINES if b in scores]
    return max(present) if present else None


def report_h1(table, args):
    print("\n" + "=" * 72)
    print("  H1  Does fusing temporal and morphological evidence detect more?")
    print("=" * 72)

    everything = sorted(table)

    for name, series_list in grouped(everything):
        if not series_list:
            continue
        print(f"\n{name} ({len(series_list)})")
        print(f"  {'condition':<34} {'mean':>7}  {'95% CI':>16}")
        for method in BASELINES + (PRIMARY_FUSION,) + OTHER_FUSIONS:
            values = [table[s][method] for s in series_list
                      if method in table[s]]
            if values:
                describe(method, values, args)

    print("\n" + "-" * 72)
    print("  Paired differences, per recording")
    print("-" * 72)
    for name, series_list in grouped(everything):
        if not series_list:
            continue
        print(f"\n{name}")
        for baseline in BASELINES:
            diffs = paired_differences(table, series_list,
                                       PRIMARY_FUSION, baseline)
            if diffs:
                describe(f"{PRIMARY_FUSION} - {baseline}", diffs, args)
                print(f"  {'':<34} better on "
                      f"{sum(d > 0 for d in diffs)} of {len(diffs)}")

        # The honest test: fusion against whichever single method was better
        # on that recording, not against their average.
        diffs = []
        for series in series_list:
            scores = table.get(series, {})
            best = best_single(scores)
            if PRIMARY_FUSION in scores and best is not None:
                diffs.append(scores[PRIMARY_FUSION] - best)
        if diffs:
            describe(f"{PRIMARY_FUSION} - best single", diffs, args)
            print(f"  {'':<34} better on "
                  f"{sum(d > 0 for d in diffs)} of {len(diffs)}")

    print("\n" + "-" * 72)
    print("  Per recording")
    print("-" * 72)
    print(f"  {'series':<8}{'lab':<10}{'split':<9}"
          f"{'cellpose':>9}{'corr':>8}{'fusion':>8}{'gain':>8}")
    for series in everything:
        scores = table[series]
        if PRIMARY_FUSION not in scores:
            continue
        best = best_single(scores)
        gain = scores[PRIMARY_FUSION] - best if best is not None else MISSING
        print(f"  {series:<8}{lab_of(series):<10}{split_of(series):<9}"
              f"{scores.get('cellpose', MISSING):>9.3f}"
              f"{scores.get('correlation', MISSING):>8.3f}"
              f"{scores[PRIMARY_FUSION]:>8.3f}{gain:>+8.3f}")


def series_by_run(records):
    """Map each run group to the series it scored, and when it ran.

    `analyse_neurons.py` names its table after the run group -- the uid with
    the method suffix removed -- so the filename carries no series. Without
    this mapping the tables cannot be deduplicated or excluded by series,
    and tables from different pipeline versions get pooled together.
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
        index[group] = (series, record.get("timestamp", ""))
    return index


def load_neuron_tables(directory, exclude, records, all_records=None):
    """Newest per-neuron table per series.

    Tables accumulate: every run of every pipeline version leaves one behind,
    named by run group. Pooling all of them averages a recording's old
    numbers with its current ones, so only the newest table for each series
    is kept.

    `records` is already narrowed to one hypothesis, so most of the tables
    skipped here belong to the others and are skipped on purpose. Pass
    `all_records` to tell those apart from a table whose run is missing from
    the log entirely, which is the only case worth warning about.
    """
    index = series_by_run(records)
    other = series_by_run(all_records) if all_records else {}
    newest = {}
    elsewhere = 0
    orphaned = []

    for path in sorted(Path(directory).glob("neurons_*.csv")):
        group = path.stem[len("neurons_"):]
        if group in index:
            series, timestamp = index[group]
        elif group in exclude or group.count(".") == 1:
            # A table named directly after a series, from an older naming.
            series, timestamp = group, ""
        elif group in other:
            elsewhere += 1
            continue
        else:
            orphaned.append(path.name)
            continue
        if series in exclude:
            continue
        if series not in newest or timestamp >= newest[series][0]:
            newest[series] = (timestamp, path)

    if elsewhere:
        print(f"  Skipping {elsewhere} table(s) belonging to runs under "
              f"another hypothesis")
    if orphaned:
        print(f"  WARNING: {len(orphaned)} table(s) have no logged run at "
              f"all: {', '.join(orphaned[:3])}"
              f"{' ...' if len(orphaned) > 3 else ''}")

    tables = {}
    for series, (_, path) in sorted(newest.items()):
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            tables[series] = rows
    return tables


def detected_methods(rows):
    prefix = "detected_"
    return sorted(key[len(prefix):] for key in rows[0]
                  if key.startswith(prefix))


def as_bool(text):
    return str(text).strip().lower() in ("true", "1", "yes")


def confound_matrix(rows, names=CONFOUNDS):
    """Nuisance columns from the per-neuron table, skipping absent ones."""
    present = [name for name in names if name in rows[0]]
    if not present:
        return None, []
    matrix = np.column_stack([[float(row[name]) for row in rows]
                              for name in present])
    return matrix, present


def columns(rows, measure, method):
    """Activity scores and detection flags for one recording and method."""
    activity = np.array([float(row[measure]) for row in rows], dtype=float)
    found = np.array([as_bool(row[f"detected_{method}"]) for row in rows],
                     dtype=bool)
    return activity, found


def pooled_confounds(tables, methods):
    """Nuisance columns stacked in the pooled activity's own order."""
    blocks, names = [], []
    for rows in tables.values():
        if not any(f"detected_{m}" in rows[0] for m in methods):
            continue
        matrix, names = confound_matrix(rows)
        if matrix is None:
            return None, []
        blocks.append(matrix)
    if not blocks:
        return None, []
    return np.vstack(blocks), names


def bootstrap_slope(activity, found, n, seed, covariates=None):
    """Bootstrap interval for a logistic slope, resampling neurons.

    Draws that fail to converge are dropped rather than counted as zero: a
    resample where every neuron was detected has no finite slope, and
    treating that as no bias would pull the interval towards zero.
    """
    if activity.size < 3:
        return MISSING, MISSING
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, activity.size, size=(n, activity.size))
    slopes = [fit["slope"] for fit in
              (logistic_bias(activity[draw], found[draw],
                             covariates=None if covariates is None
                             else covariates[draw])
               for draw in draws)
              if fit["converged"]]
    if len(slopes) < n // 10:
        return MISSING, MISSING
    half = (100.0 - CONFIDENCE) / 2.0
    return (float(np.percentile(slopes, half)),
            float(np.percentile(slopes, 100.0 - half)))


def recall_by_activity(tables, methods, measure):
    """Recall per activity bin, pooled over recordings.

    Bin edges come from the activity distribution itself, so every bin is
    populated; fixed edges leave bins empty on recordings whose activity
    range is narrow.
    """
    pooled = {}
    for method in methods:
        activity, found = [], []
        for rows in tables.values():
            if f"detected_{method}" not in rows[0]:
                continue
            a, f = columns(rows, measure, method)
            activity.append(a)
            found.append(f)
        if activity:
            pooled[method] = (np.concatenate(activity), np.concatenate(found))

    if not pooled:
        return {}, np.array([])

    reference = next(iter(pooled.values()))[0]
    edges = np.unique(np.percentile(
        reference, np.linspace(0, 100, ACTIVITY_BINS + 1)))
    return pooled, edges


def report_paired_slopes(per_method, args):
    """Compare the two methods recording by recording.

    The primary test for H3, in preference to the pooled slope. Pooling all
    neurons mixes between-recording differences into the fit: recordings
    differ in both average activity and average detection rate, and that
    alone bends the pooled slope -- Cellpose pools to 0.71 where the mean of
    its per-recording slopes is 0.31. Here each recording contributes one
    slope per method, fitted within that recording, and the two are compared
    as a pair, so recording-level differences cancel.
    """
    temporal, morphological = "correlation", "cellpose"
    if not all(per_method.get(name) for name in (temporal, morphological)):
        return
    if len(per_method[temporal]) != len(per_method[morphological]):
        print()
        print("  (slopes not paired: a method was unidentifiable on some "
              "recording)")
        return

    first = np.asarray(per_method[temporal], dtype=float)
    second = np.asarray(per_method[morphological], dtype=float)
    diff = first - second
    steeper = int((diff > 0).sum())

    print()
    describe(f"{temporal} - {morphological}, paired", diff, args)
    print(f"  {'':<34} steeper for {temporal} on "
          f"{steeper} of {len(diff)} recordings")
    try:
        from scipy.stats import binomtest, wilcoxon
        print(f"  {'':<34} sign test p = "
              f"{binomtest(steeper, len(diff), 0.5).pvalue:.2e}, "
              f"wilcoxon p = {wilcoxon(diff).pvalue:.2e}")
    except (ImportError, ValueError):
        pass
    for name, values in ((temporal, first), (morphological, second)):
        print(f"  {'':<34} {name} positive on "
              f"{int((values > 0).sum())} of {len(values)}")


def report_h3(tables, args):
    print("\n" + "=" * 72)
    print("  H3  Is the temporal detector biased towards active neurons?")
    print("=" * 72)

    if not tables:
        print("\n  No per-neuron tables found. They are written by "
              "scripts/analyse_neurons.py,\n  which jobs/run_all.sh runs "
              "after each series.")
        return

    methods = detected_methods(next(iter(tables.values())))
    print(f"\n{len(tables)} recording(s), methods: {', '.join(methods)}")
    total = sum(len(rows) for rows in tables.values())
    print(f"{total} labelled neurons in total")

    for measure in ACTIVITY_MEASURES:
        print("\n" + "-" * 72)
        print(f"  Activity measured as {measure}")
        print("-" * 72)

        pooled, edges = recall_by_activity(tables, methods, measure)
        if edges.size < 3:
            print("  Activity does not vary enough to stratify.")
        else:
            header = "".join(
                f"{f'{edges[i]:.3g}-{edges[i + 1]:.3g}':>13}"
                for i in range(edges.size - 1))
            print(f"  {'recall by bin':<18}{header}")
            for method in methods:
                activity, found = pooled[method]
                cells = []
                for i in range(edges.size - 1):
                    last = i == edges.size - 2
                    inside = ((activity >= edges[i]) &
                              (activity <= edges[i + 1] if last
                               else activity < edges[i + 1]))
                    cells.append(f"{found[inside].mean():>13.3f}"
                                 if inside.any() else f"{'-':>13}")
                print(f"  {method:<18}{''.join(cells)}")

        print(f"\n  {'logistic slope, pooled neurons':<34} "
              f"{'slope':>7}  {'95% CI':>16}")
        for method in methods:
            activity, found = pooled[method]
            fit = logistic_bias(activity, found)
            low, high = bootstrap_slope(
                activity, found,
                min(args.bootstrap, N_BOOTSTRAP_LOGISTIC), args.seed)
            flag = "" if fit["converged"] else "   (not identifiable)"
            print(f"  {method:<34} {fit['slope']:>7.3f}  "
                  f"[{low:>6.3f}, {high:>6.3f}]  n={fit['n']}"
                  f"  rate={fit['detection_rate']:.3f}{flag}")

        confounds, names = pooled_confounds(tables, methods)
        if confounds is not None:
            label = "same slope, adjusted for " + " + ".join(names)
            print(f"\n  {label:<34} "
                  f"{'slope':>7}  {'95% CI':>16}")
            for method in methods:
                activity, found = pooled[method]
                fit = logistic_bias(activity, found,
                                    covariates=confounds)
                low, high = bootstrap_slope(
                    activity, found,
                    min(args.bootstrap, N_BOOTSTRAP_LOGISTIC), args.seed,
                    covariates=confounds)
                flag = "" if fit["converged"] else "   (not identifiable)"
                print(f"  {method:<34} {fit['slope']:>7.3f}  "
                      f"[{low:>6.3f}, {high:>6.3f}]  n={fit['n']}{flag}")
            print("  (a slope surviving adjustment is a dependence on "
                  "activity itself,")
            print("   not on how visible the neuron is)")

        print(f"\n  per-recording slopes")
        print(f"  {'series':<8}" + "".join(f"{m:>18}" for m in methods))
        per_method = {m: [] for m in methods}
        for series, rows in sorted(tables.items()):
            cells = []
            for method in methods:
                if f"detected_{method}" not in rows[0]:
                    cells.append(f"{'-':>18}")
                    continue
                fit = logistic_bias(*columns(rows, measure, method))
                if fit["converged"]:
                    per_method[method].append(fit["slope"])
                    cells.append(f"{fit['slope']:>18.3f}")
                else:
                    cells.append(f"{'n/a':>18}")
            print(f"  {series:<8}" + "".join(cells))

        print(f"\n  {'mean slope across recordings':<34} "
              f"{'mean':>7}  {'95% CI':>16}")
        for method in methods:
            if per_method[method]:
                describe(method, per_method[method], args)

        report_paired_slopes(per_method, args)


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set() if args.include_all else set(args.exclude)

    records = load_runs()
    if not records:
        print("No logged runs found under experiments/metrics.",
              file=sys.stderr)
        return 1

    all_records = records
    pooled = len(records)
    if args.hypothesis:
        records = runs_for_hypothesis(records, args.hypothesis)
        if not records:
            print(f"No runs logged under hypothesis {args.hypothesis!r}. "
                  f"The log holds "
                  + ", ".join(sorted({(r.get("hypothesis") or "?")
                                      for r in all_records})),
                  file=sys.stderr)
            return 1

    table = latest_by_series_and_method(records, args.metric)
    for series in exclude:
        table.pop(series, None)

    print(f"Metric for H1: {args.metric}")
    if args.hypothesis:
        print(f"{len(records)} run(s) under hypothesis {args.hypothesis!r}, "
              f"of {pooled} in the log; {len(table)} series with scores")
    else:
        print(f"{pooled} logged run(s) POOLED ACROSS HYPOTHESES, "
              f"{len(table)} series with scores")
        print("  Perturbed and unperturbed arms are mixed. Not a reportable "
              "result.")
    for series in sorted(exclude):
        reason = exclusion_reason(series)
        print(f"Excluding {series}"
              + (f": {reason}" if reason else " (requested)"))
    if args.include_all:
        print("Including every series, metric reliability aside")

    # Present but not excluded: valid numbers from a different regime, which
    # a reader should know about rather than discover in the per-series list.
    present = sorted(set(table) & set(OFF_RATE_SERIES))
    for series in present:
        print(f"Note: {series} is pooled but {exclusion_reason(series)}")

    report_h1(table, args)

    directory = Path(args.neurons) if args.neurons else output_root()
    report_h3(load_neuron_tables(directory, exclude, records, all_records),
              args)

    print("\n" + "=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
