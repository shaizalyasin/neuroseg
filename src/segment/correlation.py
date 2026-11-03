import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from tqdm import tqdm

CORRELATION_WINDOW = 5
LOWPASS_SIGMA = 2.0
TILE_PX = 128
NULL_QUANTILE = 99.9
NULL_TILE_PX = 32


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
    is not a safe alternative either -- on a pure-noise field it invents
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


def segment_correlation(corr_map: np.ndarray,
                        threshold: float = 0.15,
                        min_area: int = 20,
                        max_area: int = 500) -> np.ndarray:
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

    Returns
    -------
    np.ndarray
        Integer label image (H, W) where 0 = background, 1..N = ROI IDs.
    """
    corr_map = np.nan_to_num(corr_map, nan=0.0, posinf=0.0, neginf=0.0)

    if threshold is None:
        if corr_map.max() > corr_map.min():
            threshold = threshold_otsu(corr_map)
        else:
            threshold = 0.0

    binary = corr_map > threshold
    labels, n_found = label(binary)

    filtered = np.zeros_like(labels)
    new_id = 0
    n_rejected_area = 0
    for region in regionprops(labels):
        if not (min_area <= region.area <= max_area):
            n_rejected_area += 1
            continue
        new_id += 1
        filtered[labels == region.label] = new_id

    print(f"  Correlation segmentation: {n_found} raw -> {new_id} filtered ROIs "
          f"(threshold={threshold:.3f}, area={min_area}-{max_area})")
    if n_rejected_area > 0:
        print(f"    Rejected {n_rejected_area} ROIs by area")

    return filtered
