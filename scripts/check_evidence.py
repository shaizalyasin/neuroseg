"""Does observed calcium activity predict how useful the temporal channel is?

The premise behind replacing the motion hypothesis. H1 found that the gain
from fusing the two detectors is predicted by the temporal detector's
strength relative to Cellpose (r = 0.83), but not what makes that strength
vary. The candidate answer is the amount of temporal evidence available:
how many calcium events are actually observed per neuron, which is duration
times event rate rather than duration alone.

That matters because duration alone demonstrably does not explain it. 01.00
is about 2250 frames and the temporal detector scores 0.591 on it, while the
3000-frame 00.xx recordings score 0.13 to 0.36.

Reads the per-neuron tables and the experiment log. No GPU, no image data,
no new runs: if the premise fails here, the hypothesis is not worth building.

    python scripts/check_evidence.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# Running "python scripts/<name>.py" puts this directory on sys.path, not the
# repository root, so make the project importable regardless of how it is
# invoked or what the working directory is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import output_root, warn_if_paths_unset
from src.logger import load_runs
from src.splits import SATURATED_METRIC_SERIES, lab_of, label_protocol
from scripts.analyse_hypotheses import (BASELINES, PRIMARY_FUSION, as_bool,
                                        best_single, bootstrap_ci,
                                        latest_by_series_and_method,
                                        load_neuron_tables,
                                        runs_for_hypothesis)

# Candidate predictors of temporal-channel strength, each computable from a
# recording without its labels except where noted.
PREDICTORS = (
    ("events_per_neuron", "mean calcium events per labelled neuron"),
    ("events_per_neuron_per_1000f", "the same, per 1000 frames"),
    ("n_frames", "recording length in frames"),
    ("duration_s", "recording length in seconds"),
    ("median_peak_dff", "median peak dF/F across neurons"),
    ("fraction_silent", "fraction of neurons with no detected event"),
    ("median_noise_sigma", "median trace noise, a signal-quality control"),
)

# The confound. A recording with poor signal quality has both few detectable
# events and a poor temporal detector, so an activity measure can be standing
# in for noise. If the activity predictors survive partialling noise out, the
# hypothesis is about activity; if they collapse, it is about signal quality
# and should say so.
NOISE_CONTROL = "median_noise_sigma"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check whether observed activity predicts the temporal "
                    "channel's usefulness")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES))
    # Without this the log's newest run for a series wins regardless of which
    # experiment produced it, so H2a's denoised arms stand in for H1's
    # baselines and every correlation below is computed on the wrong scores.
    parser.add_argument("--hypothesis", default="h1",
                        help="Only read runs logged under this hypothesis. "
                             "Pass an empty string to pool every run, which "
                             "mixes perturbed and unperturbed arms")
    parser.add_argument("--neurons", default=None)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def activity_features(rows, n_frames, rate_hz):
    """Per-recording summary of how much temporal evidence there was."""
    events = np.array([float(r["n_events"]) for r in rows])
    peaks = np.array([float(r["peak_dff"]) for r in rows])

    noise = np.array([float(r["noise_sigma"]) for r in rows
                      if "noise_sigma" in r])

    features = {
        "events_per_neuron": float(events.mean()),
        "fraction_silent": float((events == 0).mean()),
        "median_peak_dff": float(np.median(peaks)),
        "median_noise_sigma": (float(np.median(noise)) if noise.size
                               else float("nan")),
        "n_frames": float(n_frames) if n_frames else float("nan"),
        "duration_s": (float(n_frames) / rate_hz
                       if n_frames and rate_hz else float("nan")),
    }
    features["events_per_neuron_per_1000f"] = (
        features["events_per_neuron"] / n_frames * 1000.0
        if n_frames else float("nan"))

    # Recall of the temporal detector on neurons that showed no event at all.
    # If temporal evidence is what the method uses, these should be the ones
    # it misses, and a method that still finds them is finding them by
    # something other than activity.
    silent = events == 0
    if silent.any() and "detected_correlation" in rows[0]:
        found = np.array([as_bool(r["detected_correlation"]) for r in rows])
        features["recall_on_silent"] = float(found[silent].mean())
    return features


def frames_and_rate(records, series):
    """Frame count and rate for a series, from its newest logged run."""
    best = None
    for record in records:
        if record.get("dataset") != series:
            continue
        if best is None or record.get("timestamp", "") >= best.get(
                "timestamp", ""):
            best = record
    if best is None:
        return None, None
    frames = best.get("n_frames_loaded") or best.get("n_frames_total")
    try:
        return int(frames), float(best.get("rate_hz") or 0) or None
    except (TypeError, ValueError):
        return None, None


def pearson(x, y):
    """Correlation and a two-sided p-value, without a scipy dependency."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan"), int(x.size)
    r = float(np.corrcoef(x, y)[0, 1])
    try:
        from scipy.stats import pearsonr
        return r, float(pearsonr(x, y).pvalue), int(x.size)
    except ImportError:
        return r, float("nan"), int(x.size)


def residualise(y, x):
    """`y` with its linear dependence on `x` removed."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.ptp(x[keep]) == 0:
        return None, None
    design = np.column_stack([np.ones(keep.sum()), x[keep]])
    beta, *_ = np.linalg.lstsq(design, y[keep], rcond=None)
    return y[keep] - design @ beta, keep


def partial(x, y, control):
    """Correlation of x and y with `control` partialled out of both."""
    x_resid, keep_x = residualise(x, control)
    y_resid, keep_y = residualise(y, control)
    if x_resid is None or y_resid is None or keep_x.sum() != keep_y.sum():
        return float("nan"), float("nan"), 0
    return pearson(x_resid, y_resid)


def report_noise_control(rows, target, label):
    """The activity predictors, before and after partialling noise out."""
    control = [entry.get(NOISE_CONTROL, float("nan"))
               for entry in rows.values()]
    if not np.isfinite(np.asarray(control, dtype=float)).any():
        return

    outcome = [entry[target] for entry in rows.values()]
    print("\n" + "-" * 68)
    print(f"  {label}, controlling for trace noise")
    print("-" * 68)
    print(f"  {'predictor':<30}{'r':>8}{'partial r':>11}{'p':>10}")
    for name in ("events_per_neuron_per_1000f", "fraction_silent",
                 "median_peak_dff"):
        values = [entry[name] for entry in rows.values()]
        plain, _, _ = pearson(values, outcome)
        adjusted, p_adjusted, _ = partial(values, outcome, control)
        print(f"  {name:<30}{plain:>8.3f}{adjusted:>11.3f}"
              f"{p_adjusted:>10.4f}")
    print("  (a predictor that survives is about activity; one that "
          "collapses was\n   standing in for signal quality)")


def report_protocol_regression(rows):
    """Is the fusion gain about activity evidence, or about who drew the labels?

    All four held-out recordings carry hand-drawn labels, so a held-out gain
    could come from the labels rather than from the activity evidence. Fitting
    the gain on both at once, by least squares, separates the two: each t is a
    coefficient over its standard error.
    """
    from scipy import stats

    series = [s for s, e in rows.items() if np.isfinite(e["gain"])]
    gain = np.array([rows[s]["gain"] for s in series])
    ratio = np.array([rows[s]["ratio"] for s in series])
    hand = np.array([label_protocol(s) != "anatomical" for s in series], float)
    design = np.column_stack([np.ones_like(ratio), ratio, hand])
    beta, *_ = np.linalg.lstsq(design, gain, rcond=None)
    dof = len(gain) - design.shape[1]
    residual = gain - design @ beta
    variance = float(residual @ residual) / dof
    se = np.sqrt(np.diag(variance * np.linalg.inv(design.T @ design)))
    print("\n" + "-" * 68)
    print("  Fusion gain on activity strength and label protocol together")
    print("-" * 68)
    for name, b, s in (("correlation F1 / Cellpose F1", beta[1], se[1]),
                       ("hand-drawn labels (0 or 1)", beta[2], se[2])):
        t_value = b / s
        p_value = 2 * stats.t.sf(abs(t_value), dof)
        print(f"  {name:<30} coef {b:+.3f}  t = {t_value:+.2f}  p = {p_value:.4f}")
    print(f"  n = {len(gain)} recordings, {dof} degrees of freedom")


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set(args.exclude)

    records = load_runs()
    if not records:
        print("No logged runs found.", file=sys.stderr)
        return 1

    all_records = records
    if args.hypothesis:
        records = runs_for_hypothesis(records, args.hypothesis)
        if not records:
            print(f"No runs logged under hypothesis {args.hypothesis!r}. "
                  f"The log holds "
                  + ", ".join(sorted({(r.get("hypothesis") or "?")
                                      for r in all_records})),
                  file=sys.stderr)
            return 1
        print(f"Reading {len(records)} run(s) under {args.hypothesis}, "
              f"of {len(all_records)} in the log")

    scores = latest_by_series_and_method(records, "f1_centroid")
    directory = Path(args.neurons) if args.neurons else output_root()
    tables = load_neuron_tables(directory, exclude, records, all_records)
    if not tables:
        print("No per-neuron tables found.", file=sys.stderr)
        return 1

    rows = {}
    for series, neurons in sorted(tables.items()):
        if series in exclude or series not in scores:
            continue
        found = scores[series]
        if not all(m in found for m in BASELINES):
            continue
        n_frames, rate_hz = frames_and_rate(records, series)
        entry = activity_features(neurons, n_frames, rate_hz)
        entry["ratio"] = found["correlation"] / found["cellpose"]
        entry["correlation_f1"] = found["correlation"]
        entry["cellpose_f1"] = found["cellpose"]
        best = best_single(found)
        entry["gain"] = (found[PRIMARY_FUSION] - best
                         if PRIMARY_FUSION in found and best else float("nan"))
        rows[series] = entry

    if len(rows) < 3:
        print(f"Only {len(rows)} recording(s) with both tables and scores.",
              file=sys.stderr)
        return 1

    print(f"{len(rows)} recordings with per-neuron tables and scores")
    print(f"\n{'series':<8}{'lab':<10}{'frames':>8}{'ev/neuron':>11}"
          f"{'silent':>8}{'corr F1':>9}{'ratio':>7}{'gain':>8}")
    for series, entry in rows.items():
        print(f"  {series:<6}{lab_of(series):<10}"
              f"{entry['n_frames']:>8.0f}{entry['events_per_neuron']:>11.2f}"
              f"{entry['fraction_silent']:>8.2f}"
              f"{entry['correlation_f1']:>9.3f}{entry['ratio']:>7.2f}"
              f"{entry['gain']:>+8.3f}")

    for target, label in (("correlation_f1", "temporal detector F1"),
                          ("ratio", "temporal strength relative to Cellpose"),
                          ("gain", "fusion gain over the best single method")):
        print("\n" + "-" * 68)
        print(f"  Predicting {label}")
        print("-" * 68)
        print(f"  {'predictor':<30}{'r':>8}{'p':>10}{'n':>5}")
        outcome = [entry[target] for entry in rows.values()]
        ranked = []
        for name, _description in PREDICTORS:
            r, p, n = pearson([entry[name] for entry in rows.values()],
                              outcome)
            ranked.append((abs(r) if np.isfinite(r) else -1, name, r, p, n))
            print(f"  {name:<30}{r:>8.3f}{p:>10.4f}{n:>5}")
        ranked.sort(reverse=True)
        if ranked and ranked[0][0] >= 0:
            _, name, r, p, _ = ranked[0]
            print(f"  strongest: {name} (r = {r:+.3f}, p = {p:.4f})")
        report_noise_control(rows, target, f"Predicting {label}")

    report_protocol_regression(rows)

    silent = [entry["recall_on_silent"] for entry in rows.values()
              if "recall_on_silent" in entry]
    if silent:
        print("\n" + "-" * 68)
        print("  Temporal detector's recall on neurons with no detected event")
        print("-" * 68)
        mean, low, high = bootstrap_ci(silent, n=args.bootstrap,
                                       seed=args.seed)
        print(f"  mean {mean:.3f}  [{low:.3f}, {high:.3f}]  "
              f"over {len(silent)} recordings")
        print("  (a detector reading temporal evidence should miss these; "
              "whatever\n   it still finds, it is not finding by activity)")

    print("\n" + "=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
