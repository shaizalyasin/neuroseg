"""The qualitative panel: what each kind of evidence looks like.

Every other figure in `make_figures.py` is drawn from the experiment log.
This one cannot be, because the log stores scores and per-neuron match lists
but not pixels, so the detectors have to run again.

It runs them over a square crop of one recording at full length. The crop is
spatial, never temporal: correlation quality depends on the number of
timepoints and not on the size of the field, so cropping space leaves the
temporal evidence exactly as it is in the reported runs, while capping frames
would not. A crop also fits in a laptop's memory and shows individual cell
bodies at a readable size.

Two deliberate differences from a `main.py` run, both stated in the caption:

  * dF/F is computed in place on the motion-corrected stack rather than into
    a second array. The arithmetic is identical; it halves peak memory. The
    projections are taken before that, from the corrected raw stack, exactly
    as the pipeline takes them.
  * Edge cropping is off. On a full field it zeroes the image border; on a
    crop it would zero a band through the middle of the tissue.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import data_root
from src.data_loading import frame_rate
from src.data_preprocessing import (DFF_WINDOW_SECONDS, compute_dff,
                                    motion_correct, subtract_background)
from src.evaluate import centroid_scores
from src.fuse import projections
from src.regions import (labels_to_regions, regions_from_json,
                         regions_to_labels)
from src.segment.cellpose import segment_cellpose
from src.segment.correlation import (compute_correlation_map,
                                     quantile_threshold, segment_correlation)
from src.traces import extract_traces, trace_dff

CROP_COLOURS = {"gt": "#f2f2f2", "cellpose": "#257de0", "correlation": "#f47230"}
INK = "#333333"
# Sized for the report's 6 inch text width, so 8 pt here prints as 8 pt.
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5})


def series_directory(series):
    """Both the flat and the doubled-up unzip layouts."""
    root = Path(data_root())
    flat = root / f"neurofinder.{series}"
    nested = flat / f"neurofinder.{series}"
    for candidate in (nested, flat):
        if (candidate / "images").is_dir():
            return candidate
    raise SystemExit(f"No images/ under {flat}. Set NEUROSEG_DATA.")


def load_crop(directory, crop, verbose=True):
    """Read every frame, keeping only a centred square window of each.

    Reading frame by frame and slicing on the way in means the full field
    never exists in memory, so the cost is the crop rather than the
    recording.
    """
    files = sorted((directory / "images").glob("*.tif*"))
    if not files:
        raise SystemExit(f"No TIFFs under {directory / 'images'}")
    first = tifffile.imread(files[0])
    height, width = first.shape
    if crop and crop < min(height, width):
        top = (height - crop) // 2
        left = (width - crop) // 2
        window = (slice(top, top + crop), slice(left, left + crop))
        shape = (crop, crop)
    else:
        top = left = 0
        window = (slice(None), slice(None))
        shape = (height, width)

    stack = np.empty((len(files), *shape), dtype=np.float32)
    for index, path in enumerate(files):
        stack[index] = tifffile.imread(path)[window]
        if verbose and index % 1000 == 0:
            print(f"  read {index}/{len(files)} frames", flush=True)
    print(f"  loaded {stack.shape}, {stack.nbytes / 2**30:.2f} GB")
    return stack, (top, left)


def crop_regions(regions, offset, shape):
    """Ground-truth regions wholly inside the window, in window coordinates."""
    top, left = offset
    height, width = shape
    kept = []
    for region in regions:
        coords = np.asarray(region) - np.array([top, left])
        inside = ((coords[:, 0] >= 0) & (coords[:, 0] < height)
                  & (coords[:, 1] >= 0) & (coords[:, 1] < width))
        if inside.all():
            kept.append(coords)
    return kept


def outline(ax, labels, colour, lw=0.9, ls="-"):
    for value in np.unique(labels):
        if value == 0:
            continue
        for contour in find_contours(labels == value, 0.5):
            ax.plot(contour[:, 1], contour[:, 0], color=colour, lw=lw, ls=ls)


def show(ax, image, title, percentiles=(1, 99.5)):
    low, high = np.percentile(image, percentiles)
    ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def cache_path(args):
    return Path(args.out) / f".overview_{args.series}_{args.crop}.npz"


def draw_overview(args):
    cache = cache_path(args)
    if getattr(args, "reuse", False) and cache.exists():
        # Everything above the plotting is deterministic and takes minutes,
        # almost all of it reading 8000 TIFFs. Caching it makes the layout
        # iterable without recomputing the pipeline.
        stored = np.load(cache, allow_pickle=True)
        if "max_projection" in stored:
            print(f"Reusing {cache}")
            _plot(args, stored["projection"], stored["corr_map"],
                  stored["labels_gt"], stored["labels_cp"],
                  stored["labels_corr"], stored["traces"],
                  float(stored["rate_hz"]), stored["scores"].item())
            _plot_bias(args, stored["projection"], stored["max_projection"],
                       stored["labels_gt"], stored["traces"])
            return
        print(f"  {cache} predates the max image; recomputing")
    _compute_and_plot(args)


def _compute_and_plot(args):
    series = args.series
    directory = series_directory(series)
    info = json.loads((directory / "info.json").read_text())
    rate_hz = frame_rate(info)
    print(f"Overview panel: {series} at {rate_hz} Hz, crop {args.crop or 'none'}")

    stack, offset = load_crop(directory, args.crop)

    print("  motion correction ...")
    stack = motion_correct(stack, in_place=True)

    # Projections come from the corrected raw stack, before dF/F, which is
    # the order the pipeline uses and the reason motion correction runs first.
    both = projections(stack)
    projection, max_projection = both["mean"], both["max"]

    regions_path = directory / "regions" / "regions.json"
    gt_regions = crop_regions(
        regions_from_json(json.loads(regions_path.read_text())),
        offset, projection.shape)
    labels_gt = regions_to_labels(gt_regions, projection.shape)
    print(f"  {len(gt_regions)} labelled neurons wholly inside the crop")

    # Traces are extracted here, from the raw corrected stack, and not from
    # the dF/F stack below. A single pixel in a single frame is shot-noise
    # dominated in this data, so a per-pixel baseline is ill-defined; an ROI
    # mean is not. `trace_dff` does the conversion afterwards. This is the
    # pipeline's design and the reason the two are separate functions.
    print("  traces ...")
    traces = trace_dff(extract_traces(stack, labels_gt), rate_hz)

    print("  dF/F ...")
    dff = compute_dff(stack, rate_hz=rate_hz,
                      window_seconds=DFF_WINDOW_SECONDS, in_place=True)
    print("  background subtraction ...")
    dff = subtract_background(dff, in_place=True)

    print("  correlation map ...")
    corr_map = compute_correlation_map(dff)
    threshold = quantile_threshold(corr_map)
    labels_corr = segment_correlation(corr_map, threshold=threshold)

    print("  cellpose ...")
    labels_cp = segment_cellpose(projection)
    if isinstance(labels_cp, tuple):
        labels_cp = labels_cp[0]

    scores = {}
    for name, labels in (("cellpose", labels_cp), ("correlation", labels_corr)):
        scores[name] = centroid_scores(gt_regions, labels_to_regions(labels),
                                       shape=projection.shape)
        print(f"  {name}: F1 {scores[name]['f1']:.3f} on the crop")

    flat = {name: {"f1": value["f1"], "precision": value["precision"],
                   "recall": value["recall"]}
            for name, value in scores.items()}
    cache = cache_path(args)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, projection=projection,
                        max_projection=max_projection, corr_map=corr_map,
                        labels_gt=labels_gt, labels_cp=labels_cp,
                        labels_corr=labels_corr, traces=traces,
                        rate_hz=rate_hz, scores=np.array(flat, dtype=object))
    _plot(args, projection, corr_map, labels_gt, labels_cp, labels_corr,
          traces, rate_hz, flat)
    _plot_bias(args, projection, max_projection, labels_gt, traces)


def trace_picks(traces):
    """Six neurons spanning the range of peak amplitude, quietest first.

    Not the six largest. Showing only the brightest cells would flatter the
    data: the point is that a recording holds loud cells and quiet ones, and
    the quiet ones are what the correlation map struggles with. They are
    numbered 1 to 6 in this order in both figures.
    """
    ranked = np.argsort(traces.max(axis=1))
    return ranked[np.linspace(0, len(ranked) - 1, 6).round().astype(int)]


def centre_of(labels, index):
    rows, cols = np.nonzero(labels == index + 1)
    return float(cols.mean()), float(rows.mean())


def number_neurons(ax, labels, picks, which=None):
    for number, index in enumerate(picks, start=1):
        if which is not None and number not in which:
            continue
        x, y = centre_of(labels, index)
        ax.text(x + 9, y - 9, str(number), fontsize=7.5, color="black",
                ha="center", va="center", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.85})


def _plot(args, projection, corr_map, labels_gt, labels_cp, labels_corr,
          traces, rate_hz, scores):
    fig = plt.figure(figsize=(6.2, 3.45))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.16,
                            wspace=0.05)
    picks = trace_picks(traces)
    # The caption's numbers: how bright each numbered neuron is in the
    # correlation map, against the background between the labels.
    values = [float(corr_map[labels_gt == index + 1].mean()) for index in picks]
    print("  correlation map, mean inside neurons 1-6: "
          + ", ".join(f"{v:.2f}" for v in values)
          + f"; background median {float(np.median(corr_map[labels_gt == 0])):.2f}")

    ax = fig.add_subplot(grid[0, 0])
    show(ax, projection, "Mean image")
    outline(ax, np.isin(labels_gt, picks + 1) * labels_gt, "white", lw=0.8)
    number_neurons(ax, labels_gt, picks)

    ax = fig.add_subplot(grid[0, 1])
    ax.imshow(corr_map, cmap="magma", interpolation="nearest")
    ax.set_title("Correlation map")
    ax.set_xticks([])
    ax.set_yticks([])

    ax = fig.add_subplot(grid[0, 2])
    show(ax, projection, f"Cellpose, F1 {scores['cellpose']['f1']:.2f}")
    outline(ax, labels_gt, CROP_COLOURS["gt"], lw=0.9, ls=(0, (2, 1.5)))
    outline(ax, labels_cp, CROP_COLOURS["cellpose"], lw=0.9)

    ax = fig.add_subplot(grid[0, 3])
    show(ax, projection, f"Correlation, F1 {scores['correlation']['f1']:.2f}")
    outline(ax, labels_gt, CROP_COLOURS["gt"], lw=0.9, ls=(0, (2, 1.5)))
    outline(ax, labels_corr, CROP_COLOURS["correlation"], lw=0.9)

    ax = fig.add_subplot(grid[1, :])
    seconds = np.arange(traces.shape[1]) / rate_hz
    step = 1.3 * float(np.percentile(np.ptp(traces[picks], axis=1), 75))
    # Quietest at the top, so the numbers read 1 to 6 downwards.
    for row, index in enumerate(picks[::-1]):
        ax.plot(seconds, traces[index] + row * step, lw=0.5, color=INK)
        ax.annotate(str(6 - row), xy=(0, row * step),
                    xytext=(-6, 0), textcoords="offset points",
                    xycoords=("axes fraction", "data"), ha="right",
                    va="center", fontsize=7.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([])
    ax.margins(x=0.01)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [plt.Line2D([], [], color="#888888", lw=1.4,
                          ls=(0, (2, 1.5))),
               plt.Line2D([], [], color=CROP_COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=CROP_COLOURS["correlation"], lw=2)]
    fig.legend(handles, ["Expert label", "Cellpose", "Correlation"],
               loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.93))
    _save(fig, args, "overview")
    print(f"  crop holds {int(labels_gt.max())} labelled neurons over "
          f"{traces.shape[1]} frames")


def contrast_kept(projection, max_projection, labels_gt, traces):
    """How much of its mean-image contrast each neuron keeps in the max image.

    Contrast is a neuron's mean brightness over that of the background
    around it, minus one. The background is every unlabelled pixel at least
    three pixels from a label, so a neuron's own blur is not counted as
    background. Activity is the trace's 99.5th percentile minus its median,
    a peak dF/F that one noisy frame cannot set. Only neurons at least 10%
    brighter than the background in the mean image are kept: a neuron that
    cannot be seen in the mean image has no contrast to lose.
    """
    from scipy.ndimage import binary_dilation

    background = (labels_gt == 0) & ~binary_dilation(labels_gt > 0,
                                                     iterations=3)
    mean_bg = projection[background].mean()
    max_bg = max_projection[background].mean()
    rows = []
    for index in range(int(labels_gt.max())):
        mask = labels_gt == index + 1
        if not mask.any():
            continue
        in_mean = projection[mask].mean() / mean_bg - 1
        in_max = max_projection[mask].mean() / max_bg - 1
        trace = traces[index]
        activity = np.percentile(trace, 99.5) - np.median(trace)
        rows.append((index, activity, in_mean, in_max))
    rows = np.array(rows)
    visible = rows[rows[:, 2] >= 0.10]
    return visible[:, 0].astype(int), visible[:, 1], visible[:, 3] / visible[:, 2]


def _plot_bias(args, projection, max_projection, labels_gt, traces):
    """Why the max image hides quiet neurons, on the overview's patch.

    The max image keeps each pixel's brightest frame. Background pixels have
    bright noisy frames too, so the whole background rises. A neuron that
    fires often rises far above it and stays visible; a quiet one does not.
    """
    picks = trace_picks(traces)
    ids, activity, kept = contrast_kept(projection, max_projection,
                                        labels_gt, traces)
    order = np.argsort(activity)
    half = len(order) // 2
    quiet, busy = order[:half], order[half:]
    split = (activity[order[half - 1]] + activity[order[half]]) / 2
    print(f"  activity bias: {len(ids)} visible neurons; contrast kept, "
          f"median quiet half {100 * np.median(kept[quiet]):.0f}%, "
          f"busy half {100 * np.median(kept[busy]):.0f}%")

    # One example from each half, chosen by a rule rather than by eye: of
    # the six neurons numbered in the overview, the one whose contrast kept
    # is closest to its half's median. Numbers match the overview figure.
    examples = []
    for group in (quiet, busy):
        median = np.median(kept[group])
        best = min((abs(kept[j] - median), n)
                   for n, index in enumerate(picks, start=1)
                   for j in group if ids[j] == index)
        examples.append(best[1])
    for n in examples:
        i = int(np.where(ids == picks[n - 1])[0][0])
        print(f"    neuron {n}: peak dF/F {activity[i]:.2f}, "
              f"contrast kept {100 * kept[i]:.0f}%")

    # Zoom on the two examples, so the reader can see the quiet one fade.
    centres = np.array([centre_of(labels_gt, picks[n - 1]) for n in examples])
    middle = centres.mean(axis=0)
    half_side = max(np.ptp(centres, axis=0).max() / 2 + 22, 32)
    left, top = np.clip(middle - half_side, 0, None).astype(int)
    side = int(2 * half_side)
    window = (slice(top, top + side), slice(left, left + side))

    fig = plt.figure(figsize=(4.0, 1.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.08)
    for column, (image, title) in enumerate(((projection, "Mean image"),
                                             (max_projection, "Max image"))):
        ax = fig.add_subplot(grid[0, column])
        show(ax, image[window], title)
        crop_labels = labels_gt[window]
        # A dashed ring around each example rather than its outline, so the
        # cell itself stays visible and the reader can see it fade.
        for n in examples:
            index = picks[n - 1]
            x, y = centre_of(crop_labels, index)
            radius = np.sqrt((crop_labels == index + 1).sum() / np.pi) + 4
            ax.add_patch(plt.Circle((x, y), radius, fill=False,
                                    edgecolor="white", lw=0.9, ls="--"))
            ax.text(x + radius + 2, y - radius, str(n), fontsize=7.5,
                    color="black", fontweight="bold", ha="left", va="center",
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                          "edgecolor": "none", "alpha": 0.85})

    ax = fig.add_subplot(grid[0, 2])
    ax.set_xscale("log", base=2)
    ax.axhline(100, color="#bbbbbb", lw=0.8, ls="--")
    ax.axvline(split, color="#bbbbbb", lw=0.8, ls=":")
    ax.scatter(activity, 100 * kept, s=12, color=INK, zorder=3)
    for n in examples:
        i = int(np.where(ids == picks[n - 1])[0][0])
        ax.scatter([activity[i]], [100 * kept[i]], s=40, facecolor="none",
                   edgecolor=INK, lw=0.9, zorder=4)
        ax.annotate(str(n), (activity[i], 100 * kept[i]), xytext=(5, -2),
                    textcoords="offset points", fontsize=7.5,
                    fontweight="bold", va="top")
    low, high = activity.min() / 1.3, activity.max() * 1.3
    ax.set_xlim(low, high)
    ax.set_ylim(0, 205)
    ax.text(np.sqrt(low * split), 200,
            f"Quiet half\n{100 * np.median(kept[quiet]):.0f}%",
            ha="center", va="top", fontsize=7)
    ax.text(np.sqrt(split * high), 200,
            f"Busy half\n{100 * np.median(kept[busy]):.0f}%",
            ha="center", va="top", fontsize=7)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("Peak $\\Delta F/F$")
    ax.set_ylabel("Contrast kept in\nthe max image (%)")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(True)
    ax.spines["top"].set_visible(False)
    _save(fig, args, "activity_bias_why")


def _save(fig, args, name):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out / name}.pdf and .png")
