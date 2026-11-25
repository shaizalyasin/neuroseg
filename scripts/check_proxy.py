"""Can we tell, without labels, whether fusion will help? H1's one open item.

H1 holds in a conditional form: channel fusion beats the better single
detector when the temporal channel is strong relative to Cellpose, and hurts
when it is not (r = 0.83, break-even ratio about 0.59). But that ratio is
computed from two F1 scores, so it needs ground truth. As a rule it is
therefore circular: you must already know the answer to apply it.

This tests whether any quantity computable from a recording *without* labels
predicts the same thing. All candidates come from the saved correlation map,
and one from Cellpose's probability map, so nothing here needs image data,
ground truth or a GPU.

If one of them predicts fusion gain, H1 becomes an actionable rule: measure
the proxy on a new recording and decide whether to include the temporal
channel. If none does, H1 stays a descriptive finding and the report says so.

    python scripts/check_proxy.py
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
from src.segment.correlation import (QUANTILE_PERCENTILE, quantile_threshold,
                                     segment_correlation)
from src.splits import SATURATED_METRIC_SERIES, lab_of
from scripts.analyse_hypotheses import (BASELINES, PRIMARY_FUSION, best_single,
                                        latest_by_series_and_method,
                                        runs_for_hypothesis)
from scripts.check_evidence import pearson

# Each proxy is computable from a recording alone. Named so the sign of the
# expected relationship is obvious: all are meant to increase with temporal
# evidence quality.
PROXIES = (
    ("n_candidates", "candidate regions surviving threshold and area filter"),
    ("candidate_area_median", "median candidate area in pixels"),
    ("candidate_pixel_fraction", "fraction of the field inside candidates"),
    ("contrast", "mean correlation inside candidates minus map median"),
    ("contrast_normalised", "the same, divided by the map's IQR"),
    ("peakedness", "(p99 - median) / IQR of the correlation map"),
    ("skewness", "skewness of the correlation map"),
    ("morphology_disagreement",
     "fraction of candidates Cellpose's probability map does not favour"),
)

MIN_AREA = 20
MAX_AREA = 500


def parse_args():
    parser = argparse.ArgumentParser(
        description="Look for a label-free predictor of fusion gain")
    parser.add_argument("--exclude", nargs="*",
                        default=list(SATURATED_METRIC_SERIES))
    # Without this the newest run for a series wins whichever experiment
    # produced it, so a perturbed arm can stand in for the baseline.
    parser.add_argument("--hypothesis", default="h1",
                        help="Only read runs logged under this hypothesis. "
                             "Pass an empty string to pool every run, which "
                             "mixes perturbed and unperturbed arms")
    parser.add_argument("--maps", default=None)
    parser.add_argument("--percentile", type=float,
                        default=QUANTILE_PERCENTILE)
    parser.add_argument("--metric", default="f1_centroid")
    return parser.parse_args()


def map_shape_statistics(corr_map):
    """Scale-free descriptions of the correlation map's distribution.

    A recording with real temporal structure should have a right-skewed,
    heavy-topped correlation map: most of the field near the noise level with
    a minority of strongly correlated pixels. One with none should look
    closer to symmetric. These are normalised by spread so they do not simply
    track dF/F scale, which differs tenfold across recordings.
    """
    finite = corr_map[np.isfinite(corr_map)]
    median = float(np.median(finite))
    q25, q75 = np.percentile(finite, [25, 75])
    iqr = float(q75 - q25)
    p99 = float(np.percentile(finite, 99))

    centred = finite - finite.mean()
    spread = finite.std()
    skewness = (float((centred ** 3).mean() / spread ** 3)
                if spread > 0 else float("nan"))

    return {
        "median": median,
        "iqr": iqr,
        "peakedness": (p99 - median) / iqr if iqr > 0 else float("nan"),
        "skewness": skewness,
    }


def candidate_statistics(corr_map, labels, stats):
    """What the temporal detector's own candidates look like."""
    inside = labels > 0
    n_candidates = int(labels.max())
    if n_candidates == 0:
        return {"n_candidates": 0,
                "candidate_area_median": 0.0,
                "candidate_pixel_fraction": 0.0,
                "contrast": 0.0,
                "contrast_normalised": 0.0}

    areas = np.bincount(labels.ravel())[1:]
    contrast = float(corr_map[inside].mean() - stats["median"])
    return {
        "n_candidates": float(n_candidates),
        "candidate_area_median": float(np.median(areas)),
        "candidate_pixel_fraction": float(inside.mean()),
        "contrast": contrast,
        "contrast_normalised": (contrast / stats["iqr"]
                                if stats["iqr"] > 0 else float("nan")),
    }


def morphology_disagreement(labels, probability):
    """Fraction of temporal candidates that Cellpose's map does not favour.

    The label-free stand-in for complementarity. A temporal candidate sitting
    where Cellpose already sees a cell adds nothing; one sitting where it does
    not is either a neuron Cellpose missed or a false positive, and fusion can
    only gain from the first kind. Measured against the probability map's own
    median so it does not depend on that map's absolute scale.
    """
    if probability is None or labels.max() == 0:
        return float("nan")
    if probability.shape != labels.shape:
        return float("nan")

    threshold = float(np.median(probability))
    low = 0
    for index in range(1, int(labels.max()) + 1):
        mask = labels == index
        if not mask.any():
            continue
        if float(probability[mask].mean()) <= threshold:
            low += 1
    return low / float(labels.max())


def proxies_for(directory, series, percentile):
    corr_path = Path(directory) / f"corr_map_{series}.npy"
    if not corr_path.exists():
        return None
    corr_map = np.load(corr_path)

    prob_path = Path(directory) / f"cellprob_{series}.npy"
    probability = np.load(prob_path) if prob_path.exists() else None

    stats = map_shape_statistics(corr_map)
    threshold = quantile_threshold(corr_map, percentile)
    labels = segment_correlation(corr_map, threshold=threshold,
                                 min_area=MIN_AREA, max_area=MAX_AREA)

    values = {"peakedness": stats["peakedness"],
              "skewness": stats["skewness"]}
    values.update(candidate_statistics(corr_map, labels, stats))
    values["morphology_disagreement"] = morphology_disagreement(labels,
                                                                probability)
    return values


def main():
    args = parse_args()
    warn_if_paths_unset()
    exclude = set(args.exclude)

    directory = Path(args.maps) if args.maps else output_root() / "maps"
    records = runs_for_hypothesis(load_runs(), args.hypothesis)
    if not records:
        print(f"No runs logged under hypothesis {args.hypothesis!r}.",
              file=sys.stderr)
        return 1
    scores = latest_by_series_and_method(records, args.metric)

    rows = {}
    for series in sorted(scores):
        if series in exclude:
            continue
        found = scores[series]
        if not all(m in found for m in BASELINES) or \
                PRIMARY_FUSION not in found:
            continue
        values = proxies_for(directory, series, args.percentile)
        if values is None:
            continue
        best = best_single(found)
        values["ratio"] = found["correlation"] / found["cellpose"]
        values["gain"] = found[PRIMARY_FUSION] - best
        values["correlation_f1"] = found["correlation"]
        rows[series] = values

    if len(rows) < 4:
        print(f"Only {len(rows)} recording(s) with maps and scores.",
              file=sys.stderr)
        return 1

    print(f"\n{len(rows)} recordings, threshold percentile "
          f"{args.percentile:g}")
    print(f"\n{'series':<8}{'lab':<10}{'n_cand':>8}{'contrast':>10}"
          f"{'peaked':>8}{'disagree':>10}{'ratio':>7}{'gain':>8}")
    for series, values in rows.items():
        print(f"{series:<8}{lab_of(series):<10}"
              f"{values['n_candidates']:>8.0f}{values['contrast']:>10.3f}"
              f"{values['peakedness']:>8.2f}"
              f"{values['morphology_disagreement']:>10.2f}"
              f"{values['ratio']:>7.2f}{values['gain']:>+8.3f}")

    for target, label in (("correlation_f1", "temporal detector F1"),
                          ("ratio", "temporal strength relative to Cellpose"),
                          ("gain", "fusion gain over the best single method")):
        outcome = [values[target] for values in rows.values()]
        print("\n" + "-" * 68)
        print(f"  Label-free proxies against {label}")
        print("-" * 68)
        print(f"  {'proxy':<28}{'r':>8}{'p':>10}{'n':>5}")
        ranked = []
        for name, _ in PROXIES:
            r, p, n = pearson([values[name] for values in rows.values()],
                              outcome)
            ranked.append((abs(r) if np.isfinite(r) else -1.0, name, r, p))
            print(f"  {name:<28}{r:>8.3f}{p:>10.4f}{n:>5}")
        ranked.sort(reverse=True)
        if ranked and ranked[0][0] >= 0:
            _, name, r, p = ranked[0]
            verdict = ("usable as a rule" if p < 0.05 and abs(r) > 0.6
                       else "too weak to act on")
            print(f"  strongest: {name} (r = {r:+.3f}, p = {p:.4f}) "
                  f"-- {verdict}")

    print("\n" + "=" * 68)
    print("  A proxy predicting fusion gain at p < 0.05 and |r| > 0.6 makes")
    print("  H1 actionable without labels. Otherwise H1 stays descriptive.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
