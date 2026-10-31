"""Fusion of temporal and morphological evidence.

Three independent ways to combine the two evidence sources, so the question
"does combining them detect more neurons" is not answered by a single
mechanism. If they agree, the conclusion is about the evidence; if they
disagree, the mechanism matters, which is itself a result.

1. Decision level  (`fuse_decision`)
   Run both detectors, take the union of their regions, drop duplicates.
   No architectural constraint, and the most direct reading of the question.

2. Input level     (`fusion_channels`)
   Feed mean, standard deviation and correlation images to Cellpose as three
   channels. Cellpose 4.x's cpsam backbone takes exactly three input channels
   (its patch embedding is (1024, 3, 8, 8)), so three fit natively and a
   fourth would need that layer replaced and retrained.

3. Score level     (`fuse_scores`)
   Combine Cellpose's cell-probability map with the correlation map before
   masks are computed.
"""
import numpy as np
from scipy.spatial.distance import cdist

from src.evaluate import iou_matrix
from src.regions import region_centroids

DUPLICATE_IOU = 0.3
DUPLICATE_DISTANCE_PX = 5.0
PROJECTION_TILE_PX = 64


def projections(stack: np.ndarray, tile: int = PROJECTION_TILE_PX) -> dict:
    """Mean, standard deviation and maximum images, computed in tiles.

    Tiled because `stack.std(axis=0)` builds a full-size temporary: on an
    8000 x 512 x 512 float32 recording that is another ~8 GB.

    Returns
    -------
    dict
        'mean', 'std' and 'max', each (H, W) float32.
    """
    T, H, W = stack.shape
    out = {name: np.empty((H, W), dtype=np.float32)
           for name in ("mean", "std", "max")}

    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            block = stack[:, y0:y1, x0:x1]
            out["mean"][y0:y1, x0:x1] = block.mean(axis=0)
            out["std"][y0:y1, x0:x1] = block.std(axis=0)
            out["max"][y0:y1, x0:x1] = block.max(axis=0)

    return out


def normalise_image(image: np.ndarray, low: float = 1.0,
                    high: float = 99.0) -> np.ndarray:
    """Scale an image to [0, 1] on a robust percentile range.

    Each fusion channel has a different unit -- fluorescence counts, counts of
    variation, and a correlation coefficient -- so they are put on a common
    scale before being stacked, rather than letting the brightest channel
    dominate.
    """
    image = np.nan_to_num(np.asarray(image, dtype=np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(image, [low, high])
    if hi <= lo:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)


def fusion_channels(mean_image: np.ndarray,
                    std_image: np.ndarray,
                    correlation_map: np.ndarray,
                    normalise: bool = True) -> np.ndarray:
    """Stack three evidence images into a (H, W, 3) Cellpose input.

    Channel order is mean, standard deviation, correlation: morphology,
    activity magnitude, and temporal synchrony. The maximum projection is
    deliberately left out -- it is largely redundant with mean and standard
    deviation, and it is activity-biased in a way that would confound the
    activity-bias analysis.

    Pass the result to `segment_cellpose` with `channel_axis=2`.
    """
    images = [mean_image, std_image, correlation_map]
    shapes = {np.shape(i) for i in images}
    if len(shapes) != 1:
        raise ValueError(f"Channel images must share a shape, got {shapes}")

    if normalise:
        images = [normalise_image(i) for i in images]

    return np.stack(images, axis=-1).astype(np.float32)


def find_duplicates(regions_a: list, regions_b: list, shape: tuple = None,
                    iou_threshold: float = DUPLICATE_IOU,
                    distance_threshold: float = DUPLICATE_DISTANCE_PX
                    ) -> np.ndarray:
    """Which regions in B already appear in A.

    A region counts as a duplicate if it overlaps one in A above
    `iou_threshold`, or if their centres are within `distance_threshold`.
    Both tests are needed: two detections of the same neuron can have nearly
    coincident centres but little pixel overlap when one is much larger, and
    can overlap substantially while their centres sit further apart.

    Returns
    -------
    np.ndarray
        (len(regions_b),) boolean array, True where B duplicates A.
    """
    if not regions_a or not regions_b:
        return np.zeros(len(regions_b), dtype=bool)

    overlapping = iou_matrix(regions_a, regions_b, shape=shape) > iou_threshold

    centres_a = region_centroids(regions_a)
    centres_b = region_centroids(regions_b)
    close = cdist(centres_a, centres_b) < distance_threshold

    return (overlapping | close).any(axis=0)


def fuse_decision(regions_primary: list, regions_secondary: list,
                  shape: tuple = None,
                  iou_threshold: float = DUPLICATE_IOU,
                  distance_threshold: float = DUPLICATE_DISTANCE_PX):
    """Union of two detectors' regions, with duplicates removed.

    The primary detector's regions are all kept; only non-duplicate regions
    from the secondary detector are added. Keeping the stronger detector as
    primary means its region shapes are preserved, which matters for the
    pixel-level inclusion and exclusion scores.

    Returns
    -------
    merged : list of np.ndarray
        Combined region list.
    counts : dict
        'n_primary', 'n_secondary', 'n_added', 'n_duplicate'.
    """
    duplicate = find_duplicates(regions_primary, regions_secondary,
                                shape=shape,
                                iou_threshold=iou_threshold,
                                distance_threshold=distance_threshold)
    added = [regions_secondary[i] for i in np.flatnonzero(~duplicate)]

    counts = {
        "n_primary": len(regions_primary),
        "n_secondary": len(regions_secondary),
        "n_added": len(added),
        "n_duplicate": int(np.count_nonzero(duplicate)),
    }
    return list(regions_primary) + added, counts


def fuse_scores(cell_probability: np.ndarray,
                correlation_map: np.ndarray,
                weight: float = 0.5,
                normalise: bool = True) -> np.ndarray:
    """Weighted combination of Cellpose's cell probability and correlation.

    Parameters
    ----------
    cell_probability : np.ndarray
        Cellpose's per-pixel cell probability, `flows[2]` from `model.eval`.
    correlation_map : np.ndarray
        Correlation map over the same field of view.
    weight : float
        Weight on the correlation term; 0 is Cellpose alone, 1 is correlation
        alone.
    normalise : bool
        Put both maps on a common [0, 1] scale first. Cell probability is a
        logit-scaled quantity and correlation is bounded in [-1, 1], so
        combining them raw would be dominated by whichever has wider range.

    Returns
    -------
    np.ndarray
        Combined score map, (H, W) float32.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    if np.shape(cell_probability) != np.shape(correlation_map):
        raise ValueError(
            f"Shape mismatch: cell probability {np.shape(cell_probability)} "
            f"vs correlation {np.shape(correlation_map)}")

    probability = (normalise_image(cell_probability) if normalise
                   else np.asarray(cell_probability, dtype=np.float32))
    correlation = (normalise_image(correlation_map) if normalise
                   else np.asarray(correlation_map, dtype=np.float32))

    return ((1.0 - weight) * probability + weight * correlation).astype(
        np.float32)
