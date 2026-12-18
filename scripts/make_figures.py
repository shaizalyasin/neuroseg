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
# The three methods are categorical and checked for colour-blind separation.
# The labs are a different variable, so they get their own colours: a
# neutral grey for the tuning lab and one accent for the held-out labs,
# never a method's colour.
COLOURS = {
    "cellpose": "#257de0",
    "correlation": "#f47230",
    "fusion_channels": "#00b894",
    "train": "#9a9a9a",
    "heldout": "#6a4ce2",
    "gt": "#d4d4d4",
}
LABELS = {
    "cellpose": "Cellpose",
    "correlation": "Correlation",
    "fusion_channels": "Fusion",
}
SPLIT_LABELS = {
    "train": "Svoboda lab, tuning",
    "heldout": "Hausser and Harvey labs, held out",
}
INK = "#333333"

# Sized for the report's 6 inch text width, so 8 pt here prints as 8 pt.
FULL_WIDTH = 6.2
HALF_WIDTH = 3.0
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False})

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
    parser.add_argument("--crop", type=int, default=160,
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

    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.5))
    positions = np.arange(len(rows))
    ax.bar(positions, gains,
           color=[COLOURS[r[2]] for r in rows], width=0.72)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(low, high, color="#999999", alpha=0.18, lw=0, zorder=0)
    ax.axhline(mean, color=INK, lw=1.0, ls="--", zorder=1)

    # Recordings are not named: the bars are sorted by gain and coloured by
    # lab, which is what the reader needs to see.
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(f"The {len(rows)} recordings, sorted by gain")
    ax.set_ylabel("F1 gain over the\nbetter single method")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS["train"]),
               plt.Rectangle((0, 0), 1, 1, color=COLOURS["heldout"]),
               plt.Line2D([], [], color=INK, lw=1.0, ls="--"),
               plt.Rectangle((0, 0), 1, 1, color="#999999", alpha=0.18)]
    ax.legend(handles,
              [SPLIT_LABELS["train"], SPLIT_LABELS["heldout"],
               f"Mean, {mean:+.3f}",
               f"95% interval, {low:+.3f} to {high:+.3f}"],
              frameon=False, loc="upper left")
    save(fig, args.out, "fusion_gain")


# --------------------------------------------------------------------------
#  H1: the division of labour
# --------------------------------------------------------------------------

def figure_division(records, args):
    centroid = h1_table(records, "f1_centroid", args.hypothesis)
    methods = (*BASELINES, PRIMARY_FUSION)

    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.4))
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
    ax.set_xticklabels([LABELS[m] for m in methods])
    ax.set_ylabel("Share of centre-rule\nF1 kept (%)")
    ax.set_ylim(0, 105)
    ax.axhline(100, color="#bbbbbb", lw=0.8, ls=":")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#777777"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#777777", alpha=0.45,
                             hatch="//", edgecolor="white")]
    # Above the axes, where no bar can run into it.
    ax.legend(handles, ["Overlap rule, IoU 0.5", "Overlap rule, IoU 0.3"],
              frameon=False, ncol=1, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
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

    # Left: the gain against how strong correlation is next to Cellpose on
    # the same recording. Rank correlation, because the claim is about
    # order (stronger correlation, more gain), not about a straight line.
    # Right: what makes correlation strong in the first place.
    from scipy.stats import spearmanr

    ratio = [table[p[0]]["correlation"] / table[p[0]]["cellpose"]
             for p in points]
    gains = [p[3] for p in points]
    rho = spearmanr(ratio, gains).statistic

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.6),
                             layout="constrained")
    for point, x, y in zip(points, ratio, gains, strict=True):
        axes[0].scatter(x, y, s=22, color=COLOURS[point[-1]], zorder=3)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].text(0.04, 0.95, f"Spearman $\\rho$ = {rho:+.2f}",
                 transform=axes[0].transAxes, va="top")
    axes[0].set_xlabel("Correlation F1 / Cellpose F1")
    axes[0].set_ylabel("Fusion gain over the\nbetter single method")

    _scatter(axes[1], [p[1] for p in points], [p[2] for p in points], points,
             "Events per neuron per 1000 frames", "Correlation F1")

    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOURS["train"]),
               plt.Line2D([], [], marker="o", ls="", color=COLOURS["heldout"])]
    fig.legend(handles, [SPLIT_LABELS["train"], SPLIT_LABELS["heldout"]],
               frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    print(f"    fusion gain against correlation/Cellpose: Spearman {rho:+.3f}")
    save(fig, args.out, "fusion_why")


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
        ax.text(0.96, 0.05, f"Pearson r = {r:+.2f}", transform=ax.transAxes,
                ha="right", va="bottom")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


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

    fig, ax = plt.subplots(figsize=(2.3, 2.6))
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

    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Mean\nimage", "Max\nimage"])
    ax.set_ylabel("Activity slope $b$")
    ax.axhline(0, color="#bbbbbb", lw=0.8, ls=":")
    handles = [plt.Line2D([], [], color=COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=COLOURS["correlation"], lw=2)]
    ax.legend(handles, [LABELS["cellpose"], LABELS["correlation"]],
              frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.2,
              columnspacing=1.0)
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

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.5), sharey=True,
                             layout="constrained")
    for ax, arm, control in ((axes[0], "jitter", "roundtrip_jitter"),
                             (axes[1], "drift", "roundtrip_drift")):
        # The amplitude the result is read at: the only one with a control
        # where the control's own cost is small and the seeds agree.
        ax.axvline(4, color="#bbbbbb", lw=4, alpha=0.5, zorder=0)
        for method, (xs, ys) in retention(arm).items():
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.3, color=COLOURS[method],
                    label=f"{LABELS[method]}, motion")
        for method, (xs, ys) in retention(control).items():
            ax.plot(xs, ys, marker="s", ms=3, lw=1.1, ls="--",
                    color=COLOURS[method], alpha=0.8,
                    label=f"{LABELS[method]}, control")
        ax.axhline(100, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ticks = sorted({x for curve in retention(arm).values()
                        for x in curve[0]})
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Shift added (px)")
        ax.set_title(arm.capitalize())
    axes[0].set_ylabel("Share of F1 kept (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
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

    fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.5))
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

    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Raw movie", "Denoised movie"])
    ax.set_ylabel("F1, centre rule")
    handles = [plt.Line2D([], [], color=COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=COLOURS["correlation"], lw=2)]
    ax.legend(handles, [LABELS["cellpose"], LABELS["correlation"]],
              frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    save(fig, args.out, "denoise")


# --------------------------------------------------------------------------
#  The pipeline, as a diagram
# --------------------------------------------------------------------------

def figure_pipeline(args):
    """One figure for Methods: the pipeline, and where each hypothesis
    changes it.

    Drawn rather than photographed, so the order of the stages is the order
    in the code. Both methods read the same motion-corrected movie and part
    only after it, which is what makes each comparison a change of one thing.
    """
    # The axes fill the whole figure, so the drawing spans the text width
    # at its natural size instead of sitting inside default margins.
    fig, ax = plt.subplots(figsize=(5.85, 2.0))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 10)
    ax.set_ylim(0.65, 4.75)
    ax.axis("off")

    def box(x, y, w, h, text, colour="#ffffff", edge="#5b6b7b"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=colour,
                                   edgecolor=edge, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color="#1f2a35", linespacing=1.3)

    def tag(x, name, what, ha="center"):
        """A hypothesis, marked where its one change enters the pipeline.

        All tags sit on one row above the diagram, name over what changes.
        """
        bold = name.replace(" ", "\\ ")
        ax.text(x, 4.38, f"$\\bf{{{bold}}}$\n{what}", ha=ha,
                va="center", multialignment="center", fontsize=7.5,
                color=INK, linespacing=1.25,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fdf6e3",
                      "edgecolor": "#c9a227", "lw": 0.8})

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": "#5b6b7b",
                                "lw": 1.0, "shrinkA": 1, "shrinkB": 1})

    cp, co = COLOURS["cellpose"], COLOURS["correlation"]
    box(0.02, 1.7, 1.38, 0.9, "Raw movie")
    box(1.75, 1.7, 1.5, 0.9, "Motion\ncorrection")
    arrow(1.4, 2.15, 1.75, 2.15)

    # Shape path: one image, then Cellpose.
    box(3.8, 2.75, 1.9, 0.9, "Mean image", colour=cp + "22", edge=cp)
    box(6.05, 2.75, 1.5, 0.9, "Cellpose", colour=cp + "22", edge=cp)
    arrow(3.25, 2.4, 3.8, 3.2)
    arrow(5.7, 3.2, 6.05, 3.2)

    # Activity path: every frame, then the correlation map.
    box(3.8, 0.7, 1.9, 0.9, "$\\Delta F/F$,\nbackground\nremoved",
        colour=co + "22", edge=co)
    box(6.05, 0.7, 1.5, 0.9, "Correlation\nmap", colour=co + "22", edge=co)
    arrow(3.25, 1.9, 3.8, 1.15)
    arrow(5.7, 1.15, 6.05, 1.15)

    box(7.95, 1.7, 2.03, 0.9, "Outlines,\nscored against\nexpert labels",
        colour="#e6f7f2", edge=COLOURS["fusion_channels"])
    arrow(7.55, 3.2, 8.5, 2.6)
    arrow(7.55, 1.15, 8.5, 1.7)

    tag(0.08, "Denoising and Motion", "change the movie", ha="left")
    arrow(0.71, 4.02, 0.71, 2.6)
    tag(4.75, "Activity bias", "mean or max image")
    arrow(4.75, 4.02, 4.75, 3.65)
    tag(8.96, "Fusion", "three routes")
    arrow(8.96, 4.02, 8.96, 2.6)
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
