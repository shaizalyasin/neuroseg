"""Figures for the report and the README, drawn from the experiment log.

Two groups, with very different costs.

The hypothesis figures read `experiments/` only. No raw data, no GPU, a few
seconds. They import their numbers from the analysis scripts rather than
recomputing them, so a figure and the table it illustrates cannot drift
apart.

The overview figure is the exception: it shows pixels, and pixels are not in
the log. It runs the real detectors over one recording and needs the data.
See `--overview`.

    python scripts/make_figures.py                 # hypothesis figures
    python scripts/make_figures.py --overview      # the qualitative panel
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyse_hypotheses import (BASELINES, PRIMARY_FUSION,
                                        best_single, bootstrap_ci,
                                        latest_by_series_and_method,
                                        load_neuron_tables,
                                        runs_for_hypothesis, split_of)
from src.config import warn_if_paths_unset
from src.logger import load_runs
from src.splits import SATURATED_METRIC_SERIES

# One palette for every figure, so a colour means the same thing throughout.
COLOURS = {
    "cellpose": "#2d6a9f",      # morphological evidence
    "correlation": "#c2622d",   # temporal evidence
    "fusion_channels": "#4f8f4a",
    "train": "#6b7b8c",
    "heldout": "#c2622d",
    "gt": "#d4d4d4",
}
LABELS = {
    "cellpose": "Cellpose (morphological)",
    "correlation": "Correlation (temporal)",
    "fusion_channels": "Fusion (input level)",
}

# One directory, used by both the README at the repository root and the
# report, which points \graphicspath at it. Committed, because the README
# cannot render a figure that is not in the repository.
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="directory for the figures")
    parser.add_argument("--neurons", type=Path,
                        default=Path("experiments/neurons"),
                        help="per-neuron tables, for the activity figures")
    parser.add_argument("--overview", action="store_true",
                        help="also draw the qualitative panel. Needs the raw "
                             "data and takes minutes rather than seconds")
    parser.add_argument("--series", default="02.00",
                        help="recording for the overview panel")
    parser.add_argument("--hypothesis", default="h1",
                        help="experiment group the ranked figures read. The "
                             "log holds four experiments running the same "
                             "methods on the same recordings, so this must "
                             "be set before runs are ranked")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse the cached arrays from a previous "
                             "--overview run, for tuning the layout without "
                             "recomputing the pipeline")
    parser.add_argument("--crop", type=int, default=256,
                        help="edge of the square crop for the overview panel. "
                             "0 uses the whole field, which needs about 17 GB")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def save(fig, out_dir, name):
    """Write both formats: PDF for LaTeX, PNG for the README."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = out_dir / f"{name}.{suffix}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_dir / name}.pdf and .png")


def h1_table(records, metric="f1_centroid", hypothesis="h1"):
    """The same selection H1 reports on: newest run per series, 03.00 out.

    `hypothesis` is not decoration. `latest_by_series_and_method` keeps the
    newest run per (series, method) and knows nothing about which experiment
    it came from, so without filtering first, H2a's deliberately degraded
    arms are simply the most recent runs and become H1's baselines.
    """
    table = latest_by_series_and_method(
        runs_for_hypothesis(records, hypothesis), metric)
    for series in SATURATED_METRIC_SERIES:
        table.pop(series, None)
    return table


# --------------------------------------------------------------------------
#  H1: the fusion gain, per recording
# --------------------------------------------------------------------------

def figure_fusion_gain(records, args):
    table = h1_table(records, hypothesis=args.hypothesis)
    rows = []
    # Sorted, because the analysis script walks the recordings in sorted
    # order and the bootstrap draws positions, not recordings.
    for series, scores in sorted(table.items()):
        base = best_single(scores)
        if base is None or PRIMARY_FUSION not in scores:
            continue
        rows.append((series, scores[PRIMARY_FUSION] - base, split_of(series)))

    # The interval is taken in the analysis script's order, before sorting for
    # display. A seeded bootstrap draws indices, so reordering the values
    # changes the interval in the third decimal and the figure would then
    # disagree with the table it illustrates.
    mean, low, high = bootstrap_ci([r[1] for r in rows],
                                   n=args.bootstrap, seed=args.seed)
    rows.sort(key=lambda r: r[1])
    gains = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    positions = np.arange(len(rows))
    ax.bar(positions, gains,
           color=[COLOURS[r[2]] for r in rows], width=0.75)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(low, high, color="#999999", alpha=0.18, zorder=0)
    ax.axhline(mean, color="#333333", lw=1.0, ls="--", zorder=1)

    ax.set_xticks(positions)
    ax.set_xticklabels([r[0] for r in rows], rotation=90, fontsize=8)
    ax.set_ylabel("F1 gain over the better\nsingle detector")
    ax.set_title("Fusion helps where the temporal channel has something to add",
                 fontsize=10)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS["train"]),
               plt.Rectangle((0, 0), 1, 1, color=COLOURS["heldout"])]
    ax.legend(handles, ["training labs", "held-out labs"],
              fontsize=8, frameon=False, loc="upper left")
    ax.text(0.99, 0.04,
            f"mean {mean:+.3f}  [{low:+.3f}, {high:+.3f}]",
            transform=ax.transAxes, ha="right", fontsize=8, color="#333333")
    save(fig, args.out, "fusion_gain")


# --------------------------------------------------------------------------
#  H1: the division of labour
# --------------------------------------------------------------------------

def figure_division(records, args):
    centroid = h1_table(records, "f1_centroid", args.hypothesis)
    methods = (*BASELINES, PRIMARY_FUSION)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.36
    for offset, (strict, hatch) in enumerate(((("f1_iou50"), ""),
                                              (("f1_iou30"), "//"))):
        table = h1_table(records, strict, args.hypothesis)
        for index, method in enumerate(methods):
            shares = []
            for series, scores in centroid.items():
                base = scores.get(method)
                keep = table.get(series, {}).get(method)
                if base and keep is not None and base > 0:
                    shares.append(100.0 * keep / base)
            mean, low, high = bootstrap_ci(shares, n=args.bootstrap,
                                           seed=args.seed)
            ax.bar(index + (offset - 0.5) * width, mean, width * 0.92,
                   color=COLOURS[method], alpha=1.0 if offset == 0 else 0.45,
                   hatch=hatch, edgecolor="white",
                   yerr=[[mean - low], [high - mean]],
                   error_kw={"lw": 1.0, "capsize": 3, "ecolor": "#333333"})

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LABELS[m].replace(" (", "\n(") for m in methods],
                       fontsize=9)
    ax.set_ylabel("Centroid F1 retained\nunder overlap matching (%)")
    ax.set_ylim(0, 105)
    ax.axhline(100, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_title("Temporal evidence locates neurons it cannot delineate",
                 fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#777777"),
               plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.45,
                             hatch="//")]
    ax.legend(handles, ["IoU-50", "IoU-30"], fontsize=8, frameon=False,
              loc="lower left")
    save(fig, args.out, "division")


# --------------------------------------------------------------------------
#  H1: what predicts the temporal detector's value
# --------------------------------------------------------------------------

def figure_evidence(records, tables, args):
    table = h1_table(records, hypothesis=args.hypothesis)
    points = []
    for series, rows in tables.items():
        scores = table.get(series)
        if not scores or "correlation" not in scores:
            continue
        events = np.array([float(r["n_events"]) for r in rows])
        frames = _frames_for(records, series)
        if frames is None:
            continue
        rate = 1000.0 * events.mean() / frames
        base = best_single(scores)
        gain = (scores[PRIMARY_FUSION] - base
                if base is not None and PRIMARY_FUSION in scores else np.nan)
        silent = float(np.mean(events == 0))
        points.append((series, rate, scores["correlation"], gain, silent,
                       split_of(series)))

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), layout="constrained")
    _scatter(axes[0], [p[1] for p in points], [p[2] for p in points], points,
             "Events per neuron per 1000 frames",
             "Temporal detector F1")
    _scatter(axes[1], [p[4] for p in points], [p[3] for p in points], points,
             "Fraction of labelled neurons silent",
             "Fusion gain over better single")
    axes[1].axhline(0, color="black", lw=0.8)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOURS["train"]),
               plt.Line2D([], [], marker="o", ls="", color=COLOURS["heldout"])]
    axes[0].legend(handles, ["training labs", "held-out labs"],
                   fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Temporal evidence is worth reading when there are events to read",
                 fontsize=10)
    save(fig, args.out, "evidence")


def _scatter(ax, xs, ys, points, xlabel, ylabel):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    good = np.isfinite(xs) & np.isfinite(ys)
    for point, x, y, keep in zip(points, xs, ys, good, strict=True):
        if not keep:
            continue
        ax.scatter(x, y, s=26, color=COLOURS[point[-1]], zorder=3)
    if good.sum() > 2:
        slope, intercept = np.polyfit(xs[good], ys[good], 1)
        span = np.linspace(xs[good].min(), xs[good].max(), 10)
        ax.plot(span, slope * span + intercept, color="#333333", lw=1.0,
                ls="--", zorder=2)
        r = np.corrcoef(xs[good], ys[good])[0, 1]
        ax.text(0.04, 0.93, f"r = {r:+.2f}", transform=ax.transAxes,
                fontsize=9, va="top")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)


def _frames_for(records, series):
    for record in reversed(records):
        if record.get("dataset") == series:
            value = record.get("n_frames_total") or record.get("n_frames_loaded")
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


# --------------------------------------------------------------------------
#  H3: where the morphological detector's activity bias comes from
# --------------------------------------------------------------------------

def figure_projection(records, args):
    """Activity slope under each projection, paired within recording.

    The slopes come from `check_projection.py`'s own helpers, so the lines
    are the numbers that script prints rather than a second estimate of them.
    """
    from scripts.check_projection import slope_for, tables_by_projection

    tables = tables_by_projection(runs_for_hypothesis(records, ("h1", "h3")),
                                  args.neurons, SATURATED_METRIC_SERIES)
    series_list = sorted({series for series, _ in tables}
                         if tables else set())
    paired = {}
    for series in series_list:
        rows = {p: tables.get((series, p)) for p in ("mean", "max")}
        if not all(rows.values()):
            continue
        paired[series] = {
            method: [slope_for(rows[p], "n_events", method)
                     for p in ("mean", "max")]
            for method in BASELINES
        }
    if not paired:
        print("  skipping projection figure: no recording has both arms")
        return
    print(f"  projection figure: {len(paired)} recordings with both arms")

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for method in ("correlation", "cellpose"):
        changes = []
        for values in paired.values():
            low, high = values[method]
            if not (np.isfinite(low) and np.isfinite(high)):
                continue
            ax.plot([0, 1], [low, high], color=COLOURS[method], lw=1.0,
                    alpha=0.55, marker="o", ms=3.5)
            changes.append(high - low)
        mean, low_ci, high_ci = bootstrap_ci(changes, n=args.bootstrap,
                                             seed=args.seed)
        print(f"    {method:12s} change {mean:+.3f} "
              f"[{low_ci:+.3f}, {high_ci:+.3f}] on {len(changes)} recordings")

    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["mean projection", "maximum projection"])
    ax.set_ylabel("Activity slope\n(log-odds of detection per SD)")
    ax.axhline(0, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_title("Cellpose's activity bias is inherited from its input",
                 fontsize=10)
    handles = [plt.Line2D([], [], color=COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=COLOURS["correlation"], lw=2)]
    ax.legend(handles,
              ["Cellpose (reads the projection)",
               "Correlation (does not, so flat)"],
              fontsize=8, frameon=False, loc="upper left")
    save(fig, args.out, "projection_slopes")


# --------------------------------------------------------------------------
#  H2b: how motion damages each kind of evidence
# --------------------------------------------------------------------------

def figure_motion(records, args):
    """Each arm beside its own round-trip control.

    The control is the point of the figure. It applies the same displacement
    and then undoes it, so it leaves no motion in the stack while charging
    the same resampling cost. Where the dashed line falls, the solid line
    above it is not measuring motion.
    """
    from scripts.analyse_perturbation import METHODS, load_sweep

    points, _recovery, _parts, _by_seed, _seen = load_sweep(
        records, "h2b", args.series, "f1_centroid")
    if not points:
        print("  skipping motion figure: no h2b runs in the log")
        return

    def retention(component):
        """Score at each amplitude as a share of the zero-amplitude score."""
        table = points.get(component, {})
        curves = {}
        for method in METHODS:
            base = table.get((0.0, method))
            if not base:
                continue
            start = float(np.mean(base))
            if start <= 0:
                continue
            amplitudes = sorted({a for a, m in table if m == method and a > 0})
            curves[method] = (
                amplitudes,
                [100.0 * float(np.mean(table[(a, method)])) / start
                 for a in amplitudes])
        return curves

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5), sharey=True,
                             layout="constrained")
    for ax, arm, control in ((axes[0], "jitter", "roundtrip_jitter"),
                             (axes[1], "drift", "roundtrip_drift")):
        for method, (xs, ys) in retention(arm).items():
            ax.plot(xs, ys, marker="o", ms=4, lw=1.4, color=COLOURS[method],
                    label=f"{LABELS[method].split(' (')[0]}, motion")
        for method, (xs, ys) in retention(control).items():
            ax.plot(xs, ys, marker="s", ms=3.5, lw=1.2, ls="--",
                    color=COLOURS[method], alpha=0.75,
                    label=f"{LABELS[method].split(' (')[0]}, control")
        ax.axhline(100, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Injected amplitude (px)", fontsize=9)
        ax.set_title(arm.capitalize(), fontsize=10)
    axes[0].set_ylabel("F1 retained against\nno injected motion (%)",
                       fontsize=9)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Motion costs the temporal detector more, "
                 "but so does the control that removes it", fontsize=10)
    save(fig, args.out, "motion")


# --------------------------------------------------------------------------
#  H2a: denoising
# --------------------------------------------------------------------------

def figure_denoise(records, args):
    from scripts.analyse_denoise import paired, scores_by_arm

    scores = scores_by_arm(records, "h2a", "f1_centroid")
    series_list = paired(scores, SATURATED_METRIC_SERIES)
    if not series_list:
        print("  skipping denoise figure: no recording has both arms")
        return
    print(f"  denoise figure: {len(series_list)} recordings with both arms")

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    changes = {}
    for method in ("cellpose", "correlation"):
        deltas = []
        for series in series_list:
            low = scores[series]["raw"][method]
            high = scores[series]["denoised"][method]
            ax.plot([0, 1], [low, high], color=COLOURS[method], lw=1.0,
                    alpha=0.55, marker="o", ms=3.5)
            deltas.append(high - low)
        changes[method] = bootstrap_ci(deltas, n=args.bootstrap,
                                       seed=args.seed)
        print(f"    {method:12s} change {changes[method][0]:+.3f} "
              f"[{changes[method][1]:+.3f}, {changes[method][2]:+.3f}]")

    difference = [
        (scores[s]["denoised"]["correlation"] - scores[s]["raw"]["correlation"])
        - (scores[s]["denoised"]["cellpose"] - scores[s]["raw"]["cellpose"])
        for s in series_list]
    mean, low, high = bootstrap_ci(difference, n=args.bootstrap,
                                   seed=args.seed)
    print(f"    difference of the two {mean:+.3f} [{low:+.3f}, {high:+.3f}]")

    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["raw", "denoised"])
    ax.set_ylabel("Centroid-matched F1")
    ax.set_title("Both detectors collapse, and the difference\n"
                 "between them is not resolvable", fontsize=10)
    ax.set_xlabel(
        f"difference of the two changes {mean:+.3f} "
        f"[{low:+.3f}, {high:+.3f}]", fontsize=8, color="#333333")
    handles = [plt.Line2D([], [], color=COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=COLOURS["correlation"], lw=2)]
    ax.legend(handles,
              ["Cellpose (reads a time average)",
               "Correlation (reads a pixel's trace)"],
              fontsize=8, frameon=False, loc="upper right")
    save(fig, args.out, "denoise")


# --------------------------------------------------------------------------
#  The pipeline, as a diagram
# --------------------------------------------------------------------------

def figure_pipeline(args):
    """One figure for Methods: where each detector's input comes from.

    Drawn rather than photographed, so the order of the stages is the order
    in the code. The branch point is the thing worth seeing: both detectors
    consume the same motion-corrected stack, and they diverge only after it.
    """
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, text, colour="#eef2f6", edge="#5b6b7b", size=8):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour,
                                   edgecolor=edge, lw=1.0,
                                   joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, color="#1f2a35", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": "#5b6b7b",
                                "lw": 1.0, "shrinkA": 1, "shrinkB": 1})

    box(0.1, 1.75, 1.5, 0.9, "raw stack\n$(T, H, W)$", colour="#ffffff")
    box(1.9, 1.75, 1.7, 0.9, "motion\ncorrection", colour="#ffffff")
    arrow(1.6, 2.2, 1.9, 2.2)

    # Morphological path.
    box(4.2, 3.05, 1.9, 0.85, "mean and std\nprojections",
        colour=COLOURS["cellpose"] + "22", edge=COLOURS["cellpose"])
    box(6.5, 3.05, 1.6, 0.85, "Cellpose",
        colour=COLOURS["cellpose"] + "22", edge=COLOURS["cellpose"])
    arrow(3.6, 2.4, 4.2, 3.4)
    arrow(6.1, 3.47, 6.5, 3.47)

    # Temporal path.
    box(4.2, 0.45, 1.9, 0.85, "$\\Delta F/F$, then\nbackground",
        colour=COLOURS["correlation"] + "22", edge=COLOURS["correlation"])
    box(6.5, 0.45, 1.6, 0.85, "correlation\nmap",
        colour=COLOURS["correlation"] + "22", edge=COLOURS["correlation"])
    arrow(3.6, 2.0, 4.2, 1.0)
    arrow(6.1, 0.87, 6.5, 0.87)

    box(8.4, 1.75, 1.5, 0.9, "fusion,\nthen scoring", colour="#eaf2e9",
        edge=COLOURS["fusion_channels"])
    arrow(8.1, 3.47, 9.15, 2.65)
    arrow(8.1, 0.87, 9.15, 1.75)

    ax.text(5.15, 4.12, "morphological evidence", ha="center", fontsize=8,
            color=COLOURS["cellpose"])
    ax.text(5.15, 0.12, "temporal evidence", ha="center", fontsize=8,
            color=COLOURS["correlation"])
    ax.text(5.3, 2.2, "both paths read the same\nmotion-corrected stack, so a\n"
                      "comparison is the detector alone",
            ha="center", va="center", fontsize=7.5, color="#6b7b8c",
            style="italic")
    save(fig, args.out, "pipeline")


# --------------------------------------------------------------------------

def main():
    args = parse_args()
    warn_if_paths_unset()
    records = load_runs()
    print(f"{len(records)} logged runs")

    args.out.mkdir(parents=True, exist_ok=True)
    figure_fusion_gain(records, args)
    figure_division(records, args)

    tables = load_neuron_tables(args.neurons, SATURATED_METRIC_SERIES,
                                runs_for_hypothesis(records, args.hypothesis), records)
    figure_evidence(records, tables, args)
    figure_projection(records, args)
    figure_motion(records, args)
    figure_denoise(records, args)
    figure_pipeline(args)

    if args.overview:
        from scripts.overview_figure import draw_overview
        draw_overview(args)

    print(f"\nFigures are in {args.out}")


if __name__ == "__main__":
    main()
