import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from tqdm import tqdm

CORRELATION_WINDOW = 5
LOWPASS_SIGMA = 2.0
TILE_PX = 128


def compute_correlation_map(dff: np.ndarray,
                            window: int = CORRELATION_WINDOW,
                            lowpass_sigma: float = LOWPASS_SIGMA,
                            tile: int = TILE_PX) -> np.ndarray:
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

        filtered = gaussian_filter1d(dff[:, hy0:hy1, hx0:hx1],
                                     sigma=lowpass_sigma, axis=0)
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
