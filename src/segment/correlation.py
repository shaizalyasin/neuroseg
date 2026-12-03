"""Correlation segmentation: the temporal-only evidence source.

Neuron bodies show up as patches of pixels whose fluorescence fluctuates
together, so the detector scores each pixel by its average Pearson
correlation with its neighbours and segments the resulting map. It reads no
morphology at all, which is what makes it independent of Cellpose.

The threshold is a percentile of each recording's own map. `quantile_threshold`
says why the two alternatives, a fixed cutoff and a chance-calibrated one,
both fail to transfer across recordings.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import watershed
from tqdm import tqdm

CORRELATION_WINDOW = 5
LOWPASS_SIGMA = 2.0
TILE_PX = 128
NULL_QUANTILE = 99.9
NULL_TILE_PX = 32

# Fraction of the field left below the quantile threshold. Chosen on the
# training labs only; see scripts/sweep_threshold.py.
QUANTILE_PERCENTILE = 88.0


def compute_correlation_map(dff: np.ndarray,
                            window: int = CORRELATION_WINDOW,
                            lowpass_sigma: float = LOWPASS_SIGMA,
                            tile: int = TILE_PX,
                            time_shift_rng=None) -> np.ndarray:
    """Build a correlation map from a dF/F stack.

    For every pixel, compute the average Pearson correlation with its
    neighbors in a (window x window) patch. Neuron bodies appear as
    bright blobs because their pixels fluctuate in sync.

    Computed in spatial tiles and accumulated, so the temporally filtered
    copy of the stack is never materialised in full: at 8000 x 512 x 512 that
    copy alone is ~8 GB. The temporal low-pass filter runs along time only and
    mixes no pixels, so tiling in space with a `window // 2` halo gives the
    same result as filtering the whole stack at once.

    Parameters
    ----------
    dff : np.ndarray
        dF/F stack of shape (T, H, W).
    window : int
        Size of the neighborhood window (must be odd).
    lowpass_sigma : float
        Sigma for temporal low-pass filter before correlation.
    tile : int
        Spatial tile edge in pixels. Peak extra memory is roughly
        T * (tile + window) ** 2 * 4 bytes.
    time_shift_rng : np.random.Generator, optional
        When given, each pixel's time series is circularly shifted by an
        independent random amount before the correlation is measured. That
        destroys correlation *between* pixels while preserving each pixel's
        own autocorrelation and noise level, so the result is a null map:
        the correlation this recording produces by chance. See
        `null_threshold`.

    Returns
    -------
    np.ndarray
        Correlation map of shape (H, W), values roughly in [-1, 1].
    """
    if window % 2 == 0:
        raise ValueError(f"window must be odd, got {window}")

    T, H, W = dff.shape
    pad = window // 2
    n_neighbors = (window * window) - 1
    print(f"  Computing correlation map: {H}x{W} image, "
          f"{window}x{window} window ({n_neighbors} neighbor shifts), "
          f"tile={tile}")

    corr_map = np.zeros((H, W), dtype=np.float32)

    tile_starts = [(y, x)
                   for y in range(0, H, tile)
                   for x in range(0, W, tile)]

    for y0, x0 in tqdm(tile_starts, desc="Correlation map"):
        y1 = min(y0 + tile, H)
        x1 = min(x0 + tile, W)

        # Halo so neighbour shifts stay inside the loaded block.
        hy0, hy1 = max(0, y0 - pad), min(H, y1 + pad)
        hx0, hx1 = max(0, x0 - pad), min(W, x1 + pad)

        block = dff[:, hy0:hy1, hx0:hx1]
        if time_shift_rng is not None:
            shifts = time_shift_rng.integers(0, T, size=block.shape[1:])
            index = (np.arange(T, dtype=np.int32)[:, None, None]
                     + shifts.astype(np.int32)[None]) % T
            block = np.take_along_axis(block, index, axis=0)

        filtered = gaussian_filter1d(block, sigma=lowpass_sigma, axis=0)
        mean = np.mean(filtered, axis=0)
        std = np.std(filtered, axis=0)
        std[std < 1e-8] = 1e-8

        for dy in range(-pad, pad + 1):
            for dx in range(-pad, pad + 1):
                if dy == 0 and dx == 0:
                    continue

                # Output pixels in this tile whose neighbour is inside the image.
                vy0, vy1 = max(y0, -dy), min(y1, H - dy)
                vx0, vx1 = max(x0, -dx), min(x1, W - dx)
                if vy0 >= vy1 or vx0 >= vx1:
                    continue

                # Same ranges in halo-local coordinates.
                cy0, cy1 = vy0 - hy0, vy1 - hy0
                cx0, cx1 = vx0 - hx0, vx1 - hx0
                ny0, ny1 = vy0 + dy - hy0, vy1 + dy - hy0
                nx0, nx1 = vx0 + dx - hx0, vx1 + dx - hx0

                center = filtered[:, cy0:cy1, cx0:cx1]
                neighbor = filtered[:, ny0:ny1, nx0:nx1]

                c_mean = mean[cy0:cy1, cx0:cx1]
                c_std = std[cy0:cy1, cx0:cx1]
                n_mean = mean[ny0:ny1, nx0:nx1]
                n_std = std[ny0:ny1, nx0:nx1]

                cov = np.mean((center - c_mean) * (neighbor - n_mean), axis=0)
                r = cov / (c_std * n_std)

                corr_map[vy0:vy1, vx0:vx1] += r

        del filtered

    corr_map /= n_neighbors

    return corr_map


def null_threshold(dff: np.ndarray,
                   quantile: float = NULL_QUANTILE,
                   window: int = CORRELATION_WINDOW,
                   lowpass_sigma: float = LOWPASS_SIGMA,
                   seed: int = 0,
                   tile: int = NULL_TILE_PX) -> float:
    """Correlation level this recording reaches by chance.

    Builds a null correlation map by circularly shifting each pixel in time,
    then takes a high quantile of it. Thresholding the real map there keeps
    only correlations that exceed chance *for this recording*.

    This replaces a fixed threshold, which cannot transfer: a value tuned on
    one recording found 606 candidate regions there and 4 on another, because
    recordings differ by an order of magnitude in dF/F scale and noise. Otsu
    is not a safe alternative either: on a pure-noise field it invents
    regions, since it assumes the map is bimodal.

    A smaller tile than the real map: the per-pixel shift needs an index
    array the size of the block, so tiles are kept small to bound it.

    Parameters
    ----------
    dff : np.ndarray
        The same (T, H, W) stack the real map is computed from.
    quantile : float
        Percentile of the null map to threshold at, as a percentage.
    seed : int
        Fixes the shifts, so the threshold is reproducible.

    Returns
    -------
    float
        Threshold for `segment_correlation`.
    """
    rng = np.random.default_rng(seed)
    print(f"  Null threshold: shuffling time per pixel, "
          f"quantile={quantile}")
    null = compute_correlation_map(dff, window=window,
                                   lowpass_sigma=lowpass_sigma,
                                   tile=tile, time_shift_rng=rng)
    threshold = float(np.percentile(null, quantile))
    print(f"  Null threshold: {threshold:.4f} "
          f"(null map mean {null.mean():+.4f}, max {null.max():.4f})")
    return threshold


def quantile_threshold(corr_map: np.ndarray,
                       percentile: float = QUANTILE_PERCENTILE) -> float:
    """Threshold at a percentile of the recording's own correlation map.

    The alternative to both a fixed threshold and a null-calibrated one.
    A fixed value cannot transfer, because recordings differ by an order of
    magnitude in dF/F scale. `null_threshold` transfers but answers the wrong
    question: it finds the level correlation reaches *by chance*, which is
    near zero, while neuropil, vessels and brightness drift are all correlated
    far above chance. Thresholding there keeps most of the image, the blobs
    merge, and the area filter then discards them, a lower threshold yielding
    fewer regions.

    A percentile of the real map instead fixes how much of the field is kept,
    which is scale-free and matches the thing that is actually stable across
    recordings: neurons occupy a roughly similar fraction of the field of
    view. The percentile is a hyperparameter, so it is chosen on the training
    labs only and then applied unchanged to the held-out ones.

    Parameters
    ----------
    corr_map : np.ndarray
        The real correlation map, shape (H, W).
    percentile : float
        Percentage of pixels to leave below the threshold. The default
        of 88 keeps the brightest 12% of the field as candidate pixels.

    Returns
    -------
    float
        Threshold for `segment_correlation`.
    """
    if not 0.0 < percentile < 100.0:
        raise ValueError(f"percentile must be in (0, 100), got {percentile}")
    finite = corr_map[np.isfinite(corr_map)]
    if finite.size == 0:
        return 0.0
    threshold = float(np.percentile(finite, percentile))
    print(f"  Quantile threshold: {threshold:.4f} "
          f"(percentile {percentile}, keeps {100 - percentile:.3g}% of pixels)")
    return threshold


def _split_oversized(corr_map, mask, min_area, max_area):
    """Split a too-large component at its correlation minima.

    An oversized component is usually several neurons joined by a bridge of
    correlated neuropil, not one giant cell. Discarding it loses every neuron
    inside; splitting it recovers them. Watershed from the local maxima of the
    correlation map cuts along the dimmest path between peaks, which is where
    the bridge is.

    Returns a list of boolean masks that pass the area bounds.
    """
    # Peaks no closer than the radius implied by the smallest ROI we accept,
    # so one neuron does not produce two markers.
    min_distance = max(2, int(np.sqrt(min_area / np.pi)))
    coordinates = peak_local_max(corr_map, labels=mask.astype(np.int32),
                                 min_distance=min_distance, exclude_border=False)
    if len(coordinates) < 2:
        return []

    markers = np.zeros(corr_map.shape, dtype=np.int32)
    for index, (y, x) in enumerate(coordinates, start=1):
        markers[y, x] = index

    pieces = watershed(-corr_map, markers=markers, mask=mask)
    return [pieces == index
            for index in range(1, len(coordinates) + 1)
            if min_area <= int(np.count_nonzero(pieces == index)) <= max_area]


def segment_correlation(corr_map: np.ndarray,
                        threshold: float = 0.15,
                        min_area: int = 20,
                        max_area: int = 500,
                        split_oversized: bool = False) -> np.ndarray:
    """Threshold a correlation map and label connected components as ROIs.

    Parameters
    ----------
    corr_map : np.ndarray
        Correlation map of shape (H, W).
    threshold : float or None
        Binarization threshold. If None, uses Otsu's method.
    min_area : int
        Minimum ROI area in pixels.
    max_area : int
        Maximum ROI area in pixels.
    split_oversized : bool
        Try to split components above `max_area` instead of discarding them.
        **Off by default, because it measured worse**: mean F1 across the 19
        series is 0.334 without it and 0.296 with, and it is worse on 15 of
        the 19 (paired p = 0.001). On dense fields it tiles a large component
        into cell-sized fragments rather than finding cells (one component
        on 03.00 became 252 ROIs), which costs precision.

        It was added to fix ungraceful degradation: as the threshold falls,
        neighbouring neurons merge into one component that is then rejected
        whole, so a more permissive threshold returns *fewer* ROIs. That
        turned out to be a symptom of a threshold far below the level
        neuropil reaches, not an independent defect. A percentile threshold
        never enters that regime, so the patch is unnecessary. Kept, tested
        and off, because the comparison is part of the result.

    Returns
    -------
    np.ndarray
        Integer label image (H, W) where 0 = background, 1..N = ROI IDs.
    """
    corr_map = np.nan_to_num(corr_map, nan=0.0, posinf=0.0, neginf=0.0)

    if threshold is None:
        # Otsu needs two modes to separate; a constant map has none.
        threshold = (threshold_otsu(corr_map)
                     if corr_map.max() > corr_map.min() else 0.0)

    binary = corr_map > threshold
    labels, n_found = label(binary)

    filtered = np.zeros_like(labels)
    new_id = 0
    n_rejected_small = 0
    n_rejected_large = 0
    n_split = 0
    n_from_splits = 0
    for region in regionprops(labels):
        if region.area < min_area:
            n_rejected_small += 1
            continue
        if region.area > max_area:
            pieces = (_split_oversized(corr_map, labels == region.label,
                                       min_area, max_area)
                      if split_oversized else [])
            if not pieces:
                n_rejected_large += 1
                continue
            n_split += 1
            n_from_splits += len(pieces)
            for piece in pieces:
                new_id += 1
                filtered[piece] = new_id
            continue
        new_id += 1
        filtered[labels == region.label] = new_id

    print(f"  Correlation segmentation: {n_found} raw -> {new_id} filtered ROIs "
          f"(threshold={threshold:.3f}, area={min_area}-{max_area})")
    if n_rejected_small or n_rejected_large:
        print(f"    Rejected {n_rejected_small} below {min_area} px, "
              f"{n_rejected_large} above {max_area} px")
    if n_split:
        print(f"    Split {n_split} oversized component(s) into {n_from_splits} ROIs")

    return filtered
