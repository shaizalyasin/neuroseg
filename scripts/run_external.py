"""Run both detectors on a recording from outside Neurofinder.

Everything else in this project is measured on Neurofinder: mouse cortex,
one benchmark, one annotation convention. The question this answers is
whether the findings survive a recording that shares none of that.

Two modes, decided by whether labels are given:

  Labelled.    Scored by `src.evaluate`, the same matcher and the same 5 px
               radius as every Neurofinder number, so the figures are
               directly comparable. This is the real test of H1's held-out
               result, which was four recordings from three labs but still
               one benchmark and one annotation protocol.

  Unlabelled.  No F1 exists, so the run reports what can be measured
               without truth: how many regions each detector found, their
               size distribution, the trace SNR of what they found, and how
               far the two detectors agree with each other. Two detectors
               reading independent evidence that agree are more likely both
               right than either alone; where they diverge is the finding.

The detection stages are imported from `src`, not reimplemented, so an
external run and a Neurofinder run differ only in what is loaded.

    python scripts/run_external.py --movie data/6s.tif --name 6s
    python scripts/run_external.py --movie <fish>.tif --rois <Cell_ROIs> \
        --name fish1 --rate-hz 2.0

Frame rate has to be supplied. Neurofinder carries it in info.json; a bare
TIFF does not, and dF/F baseline smoothing is defined in seconds, so a
wrong rate silently changes the window every trace is normalised by.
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
from src.data_loading import load_data
from src.data_preprocessing import (BACKGROUND_STAGE, DFF_WINDOW_SECONDS,
                                    motion_correct, preprocess)
from src.evaluate import CENTROID_THRESHOLD_PX, score
from src.fuse import fusion_channels, projections
from src.imagej_roi import read_roi_folder
from src.logger import snr_summary
from src.regions import labels_to_regions, region_centroids
from src.segment.cellpose import DEFAULT_MODEL, segment_cellpose
from src.segment.correlation import (QUANTILE_PERCENTILE,
                                     compute_correlation_map,
                                     quantile_threshold, segment_correlation)
from src.traces import compute_snr, extract_traces, trace_dff

# Below this many frames the correlation map is being estimated from too
# few samples to mean much, and a weak temporal result says more about
# the recording's length than about the detector. Neurofinder runs at
# roughly 3000.
SHORT_RECORDING_FRAMES = 500

# How far to look when checking that labels describe the recording they are
# being scored against. A dataset often ships several processed copies of
# one field -- registered differently, cropped differently -- and the labels
# belong to exactly one of them. Scoring against the wrong copy does not
# fail: it quietly returns almost zero, which reads as a detector that does
# not generalise. Measured here: labels from this project's zebrafish set
# sit 8.9 px off one of the two supplied copies, and 9 px of offset takes
# F1 from 1.0 to 0.005 because neighbouring cells are 16.7 px apart.
ALIGNMENT_SEARCH_PX = 12
ALIGNMENT_TOLERANCE_PX = 2.0
ALIGNMENT_GAIN = 1.05

# Trace SNR above this is not a bright neuron, it is a collapsed dF/F
# baseline. The baseline is a per-pixel low percentile, so a recording whose
# background is exactly zero -- true black, as 8-bit exports often are --
# divides by almost nothing and the traces explode. Measured here: one lab
# recording floored 99.5% of its pixels and reported SNR around 1e32.
# Reported as unavailable rather than printed, because a number that large
# invites being read as a very good result.
SNR_IMPLAUSIBLE = 1000.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run both detectors on a recording outside Neurofinder")
    parser.add_argument("--movie", required=True,
                        help="Recording: .tif, .tiff, .avi or .npy")
    parser.add_argument("--rois", default=None,
                        help="Folder of ImageJ .roi files. Without it the "
                             "run reports label-free measures only")
    parser.add_argument("--name", default=None,
                        help="Name for the outputs (default: the filename)")
    parser.add_argument("--rate-hz", type=float, default=None,
                        help="Acquisition rate. Required: dF/F smoothing is "
                             "defined in seconds")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--method", default="both",
                        choices=["both", "correlation", "cellpose"])
    parser.add_argument("--fusion", action="store_true",
                        help="Also run the channel-stack fusion")
    parser.add_argument("--projection", default="mean",
                        choices=["mean", "max", "std"])
    parser.add_argument("--no-motion-correct", action="store_true")
    parser.add_argument("--background-stage", default=BACKGROUND_STAGE)
    parser.add_argument("--dff-baseline", default="smoothed")
    parser.add_argument("--dff-window-seconds", type=float,
                        default=DFF_WINDOW_SECONDS)
    parser.add_argument("--corr-threshold",
                        default=f"q{QUANTILE_PERCENTILE:g}")
    parser.add_argument("--corr-min-area", type=int, default=20)
    parser.add_argument("--corr-max-area", type=int, default=500)
    parser.add_argument("--cp-model", default=DEFAULT_MODEL)
    parser.add_argument("--cp-diameter", type=float, default=None)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def label_alignment(projection, regions, search=ALIGNMENT_SEARCH_PX):
    """The shift that best explains the labels, and what it buys.

    Labels mark cells, so they should sit on brighter pixels than their
    surroundings. Displacing them and seeing the mean brightness underneath
    rise says they describe a differently registered copy of the field.

    Returns (dy, dx, gain), where `gain` is the brightness at the best shift
    divided by the brightness as given. A correctly matched pair gives
    (0, 0, 1.0).
    """
    if not regions:
        return 0, 0, 1.0
    pixels = np.vstack(regions)
    height, width = projection.shape
    here = None
    best = (-np.inf, 0, 0)
    for dy in range(-search, search + 1, 2):
        for dx in range(-search, search + 1, 2):
            rows, cols = pixels[:, 0] + dy, pixels[:, 1] + dx
            inside = ((rows >= 0) & (rows < height)
                      & (cols >= 0) & (cols < width))
            if not inside.any():
                continue
            value = float(projection[rows[inside], cols[inside]].mean())
            if dy == 0 and dx == 0:
                here = value
            if value > best[0]:
                best = (value, dy, dx)
    if not here:
        return 0, 0, 1.0
    return best[1], best[2], best[0] / here


def warn_if_misaligned(projection, regions) -> bool:
    """Say so, loudly, when the labels look like another copy's."""
    dy, dx, gain = label_alignment(projection, regions)
    offset = float(np.hypot(dy, dx))
    if offset <= ALIGNMENT_TOLERANCE_PX or gain < ALIGNMENT_GAIN:
        print(f"  labels aligned: brightness peaks at the given position "
              f"(best offset {offset:.0f} px, gain {gain:.2f}x)")
        return True
    print(f"\n  WARNING: the labels sit {offset:.1f} px off this recording.")
    print(f"  Shifting them by (dy={dy:+d}, dx={dx:+d}) puts them on "
          f"{gain:.2f}x brighter pixels,")
    print(f"  which means they were drawn on a differently registered copy "
          f"of this field.")
    print(f"  Scores below will be near zero and will say nothing about "
          f"the detectors.")
    print(f"  Check for another copy of the recording in the dataset.\n")
    return False


def format_snr(value):
    """How to print one SNR, and whether it signals a collapsed baseline.

    `snr_summary` returns "" rather than a number when no trace had a finite
    SNR, so the value cannot be formatted as a float blindly.
    """
    if not isinstance(value, float) or not np.isfinite(value):
        return "-", False
    if abs(value) > SNR_IMPLAUSIBLE:
        return "collapsed", True
    return f"{value:.2f}", False


def describe_regions(regions: list) -> dict:
    """Size and count of a detection, which need no ground truth."""
    if not regions:
        return {"n": 0, "median_area": float("nan"),
                "min_area": float("nan"), "max_area": float("nan")}
    areas = np.array([len(r) for r in regions], dtype=float)
    return {"n": len(regions), "median_area": float(np.median(areas)),
            "min_area": float(areas.min()), "max_area": float(areas.max())}


def agreement(regions_a: list, regions_b: list, shape: tuple) -> dict:
    """How far two detectors agree, using the matcher that scores labels.

    Scored with `a` in the ground-truth position, so `recall` reads as the
    fraction of `a`'s regions that `b` also found and `precision` as the
    fraction of `b`'s that `a` did. The matcher is greedy in that order, so
    the two directions are not identical; both are reported rather than
    one being presented as symmetric.
    """
    if not regions_a or not regions_b:
        return {"f1": float("nan"), "a_also_in_b": float("nan"),
                "b_also_in_a": float("nan")}
    forward = score(regions_a, regions_b, shape=shape)
    return {"f1": forward["f1_centroid"],
            "a_also_in_b": forward["recall_centroid"],
            "b_also_in_a": forward["precision_centroid"]}


def trace_quality(stack, labels, rate_hz, window_seconds) -> dict:
    """Median SNR of the traces a detection yields.

    A label-free check on whether the regions are cells: a detector firing
    on noise produces regions whose traces carry no events.
    """
    if labels is None or labels.max() == 0:
        return {}
    traces = trace_dff(extract_traces(stack, labels), rate_hz,
                       window_seconds)
    return snr_summary(compute_snr(traces))


def corr_threshold_from(mode: str, corr_map):
    if mode == "otsu":
        return None
    if mode.startswith("q"):
        return quantile_threshold(corr_map, float(mode[1:]))
    return float(mode)


def overlay_figure(projection, detections: dict, truth, path):
    """One panel per detector, outlines on the mean projection.

    The deliverable for an unlabelled recording is something a reader can
    look at: the numbers below cannot say whether a region is a cell.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(name, regions) for name, regions in detections.items()]
    if truth is not None:
        panels.insert(0, ("ground truth", truth))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5),
                             squeeze=False)
    vmax = np.percentile(projection, 99.5)
    for axis, (name, regions) in zip(axes[0], panels):
        axis.imshow(projection, cmap="gray", vmin=projection.min(),
                    vmax=vmax)
        if regions:
            centres = region_centroids(regions)
            axis.scatter(centres[:, 1], centres[:, 0], s=12,
                         facecolors="none", edgecolors="#f03b20",
                         linewidths=0.8)
        axis.set_title(f"{name} ({len(regions)})", fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def report_labelled(name, results, truth):
    print("\n" + "=" * 72)
    print(f"  {name}: scored against {len(truth)} labelled cells")
    print(f"  Matching is the project's own: {CENTROID_THRESHOLD_PX:g} px "
          f"centroid radius, greedy in label order")
    print("=" * 72)
    print(f"  {'detector':<20}{'F1':>8}{'prec':>8}{'recall':>8}"
          f"{'IoU-50':>9}{'found':>8}")
    for method, entry in results.items():
        metrics = entry["score"]
        print(f"  {method:<20}{metrics['f1_centroid']:>8.3f}"
              f"{metrics['precision_centroid']:>8.3f}"
              f"{metrics['recall_centroid']:>8.3f}"
              f"{metrics.get('f1_iou50', float('nan')):>9.3f}"
              f"{entry['shape']['n']:>8d}")


def report_unlabelled(name, results, shape):
    print("\n" + "=" * 72)
    print(f"  {name}: no labels, so no F1")
    print("=" * 72)
    print(f"  {'detector':<20}{'found':>8}{'median area':>14}"
          f"{'mean SNR':>13}")
    collapsed = False
    for method, entry in results.items():
        shown, bad = format_snr(entry["traces"].get("mean_snr", ""))
        collapsed = collapsed or bad
        print(f"  {method:<20}{entry['shape']['n']:>8d}"
              f"{entry['shape']['median_area']:>14.0f}{shown:>13}")

    if collapsed:
        print("\n  SNR is unavailable: the dF/F baseline collapsed on this "
              "recording. The\n  baseline is a per-pixel low percentile, so "
              "a background of exactly zero\n  divides by almost nothing. "
              "Region counts and positions are unaffected --\n  Cellpose "
              "reads the raw projection, and neighbour correlation is "
              "unchanged by\n  a per-pixel scale factor -- but no trace "
              "measure from this run is usable.")

    methods = [m for m in ("correlation", "cellpose") if m in results]
    if len(methods) == 2:
        first, second = methods
        both = agreement(results[first]["regions"],
                         results[second]["regions"], shape)
        print("\n" + "-" * 72)
        print("  Agreement between the two evidence sources")
        print("-" * 72)
        print(f"  {first} regions also found by {second}: "
              f"{both['a_also_in_b']:.1%}")
        print(f"  {second} regions also found by {first}: "
              f"{both['b_also_in_a']:.1%}")
        print(f"  F1 of one against the other: {both['f1']:.3f}")
        print("\n  The two read independent evidence, so a region both "
              "found is the safer\n  detection and the divergence is where "
              "the recording is hard. Without\n  labels this bounds rather "
              "than measures accuracy.")


def main():
    args = parse_args()
    warn_if_paths_unset()

    movie_path = Path(args.movie)
    if not movie_path.is_file():
        print(f"No recording at {movie_path}", file=sys.stderr)
        return 1
    name = args.name or movie_path.stem

    if args.rate_hz is None:
        print("--rate-hz is required: dF/F baseline smoothing is defined in "
              "seconds, so the\nframe rate changes the window every trace "
              "is normalised by. Neurofinder carries\nit in info.json; a "
              "bare TIFF does not.", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir) if args.output_dir else \
        output_root() / "external"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 72}\n  EXTERNAL RECORDING: {name}\n{'=' * 72}")
    stack = load_data(str(movie_path))
    if stack.ndim != 3:
        print(f"Need a (T, H, W) recording, got {stack.shape}. A single "
              f"2D image carries no\ntime axis, so neither detector can "
              f"run.", file=sys.stderr)
        return 1
    if args.max_frames:
        stack = stack[:args.max_frames]
    shape = stack.shape[1:]
    print(f"  frames {stack.shape[0]}, frame {shape[0]}x{shape[1]}, "
          f"{stack.dtype}, {args.rate_hz:g} Hz")

    if stack.shape[0] < SHORT_RECORDING_FRAMES:
        print(f"\n  NOTE: {stack.shape[0]} frames. The correlation map is "
              f"estimated from the\n  time axis, so below about "
              f"{SHORT_RECORDING_FRAMES} frames a weak temporal result "
              f"says more about\n  the recording's length than about the "
              f"detector. Neurofinder runs at ~3000.")

    truth = None
    if args.rois:
        truth = read_roi_folder(args.rois, shape=shape)
        print(f"  labels {len(truth)} cells from {args.rois}")

    if not args.no_motion_correct:
        print("\nMotion correction (shared by both paths) ...")
        stack = motion_correct(stack, in_place=True)

    print("Preprocessing ...")
    dff = preprocess(stack, rate_hz=args.rate_hz, do_motion_correct=False,
                     background_stage=args.background_stage,
                     baseline=args.dff_baseline,
                     window_seconds=args.dff_window_seconds)
    proj = projections(stack)

    # Before any detector runs: do these labels describe this recording?
    if truth is not None:
        warn_if_misaligned(proj["mean"], truth)

    results = {}
    corr_map = None

    if args.method in ("both", "correlation"):
        print("Correlation map (temporal evidence) ...")
        corr_map = compute_correlation_map(dff)
        labels = segment_correlation(
            corr_map, threshold=corr_threshold_from(args.corr_threshold,
                                                    corr_map),
            min_area=args.corr_min_area, max_area=args.corr_max_area)
        regions = labels_to_regions(labels)
        results["correlation"] = {
            "regions": regions, "shape": describe_regions(regions),
            "traces": trace_quality(stack, labels, args.rate_hz,
                                    args.dff_window_seconds)}

    if args.method in ("both", "cellpose"):
        print("Cellpose (morphological evidence) ...")
        labels = segment_cellpose(proj[args.projection],
                                  pretrained_model=args.cp_model,
                                  diameter=args.cp_diameter,
                                  use_gpu=args.gpu)
        regions = labels_to_regions(labels)
        results["cellpose"] = {
            "regions": regions, "shape": describe_regions(regions),
            "traces": trace_quality(stack, labels, args.rate_hz,
                                    args.dff_window_seconds)}

    if args.fusion and corr_map is not None:
        print("Fusion (channel stack) ...")
        channels = fusion_channels(proj["mean"], proj["std"], corr_map)
        labels = segment_cellpose(channels, pretrained_model=args.cp_model,
                                  diameter=args.cp_diameter,
                                  use_gpu=args.gpu, channel_axis=2)
        regions = labels_to_regions(labels)
        results["fusion_channels"] = {
            "regions": regions, "shape": describe_regions(regions),
            "traces": trace_quality(stack, labels, args.rate_hz,
                                    args.dff_window_seconds)}

    if not results:
        print("No detector ran.", file=sys.stderr)
        return 1

    if truth is not None:
        for entry in results.values():
            entry["score"] = score(truth, entry["regions"], shape=shape)
        report_labelled(name, results, truth)
    else:
        report_unlabelled(name, results, shape)

    figure = overlay_figure(proj["mean"],
                            {k: v["regions"] for k, v in results.items()},
                            truth, out_dir / f"external_{name}.png")
    print(f"\n  Figure: {figure}")

    # Keep the detections, not just the picture of them. Re-deriving them
    # costs a Cellpose pass, and without them a disagreement between the
    # figure and the numbers cannot be chased down afterwards.
    saved = out_dir / f"external_{name}_regions.npz"
    arrays = {f"{method}_{i}": region
              for method, entry in results.items()
              for i, region in enumerate(entry["regions"])}
    if truth is not None:
        arrays.update({f"truth_{i}": region
                       for i, region in enumerate(truth)})
    np.savez_compressed(saved, **arrays)
    print(f"  Regions: {saved}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
