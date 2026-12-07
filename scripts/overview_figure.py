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

CROP_COLOURS = {"gt": "#f2f2f2", "cellpose": "#4ea3e0", "correlation": "#f08a3c"}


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
    ax.set_title(title, fontsize=9)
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
        print(f"Reusing {cache}")
        stored = np.load(cache, allow_pickle=True)
        _plot(args, stored["projection"], stored["corr_map"],
              stored["labels_gt"], stored["labels_cp"], stored["labels_corr"],
              stored["traces"], float(stored["rate_hz"]),
              stored["scores"].item())
        return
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
    projection = projections(stack)["mean"]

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
    np.savez_compressed(cache, projection=projection, corr_map=corr_map,
                        labels_gt=labels_gt, labels_cp=labels_cp,
                        labels_corr=labels_corr, traces=traces,
                        rate_hz=rate_hz, scores=np.array(flat, dtype=object))
    _plot(args, projection, corr_map, labels_gt, labels_cp, labels_corr,
          traces, rate_hz, flat)


def _plot(args, projection, corr_map, labels_gt, labels_cp, labels_corr,
          traces, rate_hz, scores):
    fig = plt.figure(figsize=(10.5, 5.9))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.72], hspace=0.16,
                            wspace=0.06)

    ax = fig.add_subplot(grid[0, 0])
    show(ax, projection, "Mean projection\n(what Cellpose reads)")

    ax = fig.add_subplot(grid[0, 1])
    ax.imshow(corr_map, cmap="magma", interpolation="nearest")
    ax.set_title("Correlation map\n(what the temporal detector reads)",
                 fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = fig.add_subplot(grid[0, 2])
    show(ax, projection, f"Cellpose, F1 {scores['cellpose']['f1']:.2f}")
    outline(ax, labels_gt, CROP_COLOURS["gt"], lw=1.1, ls=(0, (2, 1.5)))
    outline(ax, labels_cp, CROP_COLOURS["cellpose"], lw=1.0)

    ax = fig.add_subplot(grid[0, 3])
    show(ax, projection, f"Correlation, F1 {scores['correlation']['f1']:.2f}")
    outline(ax, labels_gt, CROP_COLOURS["gt"], lw=1.1, ls=(0, (2, 1.5)))
    outline(ax, labels_corr, CROP_COLOURS["correlation"], lw=1.0)

    ax = fig.add_subplot(grid[1, :])
    seconds = np.arange(traces.shape[1]) / rate_hz
    # Six neurons spanning the range of peak amplitude rather than the six
    # largest. Showing only the brightest cells would flatter the data: the
    # point of the strip is that a recording holds loud cells and quiet ones,
    # and that the quiet ones are what the temporal detector struggles with.
    ranked = np.argsort(traces.max(axis=1))
    picks = ranked[np.linspace(0, len(ranked) - 1, 6).round().astype(int)][::-1]
    step = 1.3 * float(np.percentile(np.ptp(traces[picks], axis=1), 75))
    for row, index in enumerate(picks):
        ax.plot(seconds, traces[index] + row * step, lw=0.6, color="#333333")
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("$\\Delta F/F$, offset", fontsize=9)
    ax.set_title("Six labelled neurons across the whole recording, "
                 "spanning the range of peak amplitude", fontsize=9)
    ax.set_yticks([])
    ax.margins(x=0.01)

    handles = [plt.Line2D([], [], color="#888888", lw=1.6,
                          ls=(0, (2, 1.5))),
               plt.Line2D([], [], color=CROP_COLOURS["cellpose"], lw=2),
               plt.Line2D([], [], color=CROP_COLOURS["correlation"], lw=2)]
    fig.legend(handles, ["ground truth", "Cellpose", "correlation"],
               loc="lower right", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.995, 0.955))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"overview.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out / 'overview'}.pdf and .png")
    print(f"  crop holds {int(labels_gt.max())} labelled neurons over "
          f"{traces.shape[1]} frames")
