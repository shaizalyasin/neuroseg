"""Scoring against ground truth.

The headline metric replicates the Neurofinder benchmark exactly, so numbers
are comparable to published leaderboard scores. The `neurofinder` package
itself is unusable under numpy 2 (it imports the removed `numpy.NaN`), so the
algorithm is reimplemented here from its source.

Faithful details that look like quirks but must not be "fixed":

- A region's centre is the unweighted mean of its pixel coordinates.
- Matching is greedy in ground-truth order, not optimal assignment. For each
  ground-truth region in file order, the nearest remaining prediction is
  taken if its distance is strictly below the threshold.
- The threshold is 5 px.

IoU matching is the secondary convention, used to show a conclusion does not
depend on the matching rule.
"""
import numpy as np
from scipy.spatial.distance import cdist

from src.regions import region_centroids

CENTROID_THRESHOLD_PX = 5.0
IOU_THRESHOLDS = (0.5, 0.3)


def _encode(coords: np.ndarray, width: int) -> np.ndarray:
    """Flatten (y, x) pixel coordinates to single integers for set algebra."""
    if len(coords) == 0:
        return np.zeros(0, dtype=np.int64)
    return coords[:, 0].astype(np.int64) * width + coords[:, 1].astype(np.int64)


def _width_for(regions_a: list, regions_b: list, shape: tuple) -> int:
    if shape is not None:
        return int(shape[1])
    max_x = 0
    for regions in (regions_a, regions_b):
        for coords in regions:
            if len(coords):
                max_x = max(max_x, int(coords[:, 1].max()))
    return max_x + 1


def _f1(recall: float, precision: float) -> float:
    if recall + precision == 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def match_centroids(gt_regions: list,
                    pred_regions: list,
                    threshold: float = CENTROID_THRESHOLD_PX,
                    method: str = "greedy") -> list:
    """Match predictions to ground-truth regions by centre distance.

    Parameters
    ----------
    gt_regions, pred_regions : list of np.ndarray
        Region lists, each entry (N, 2) of (y, x). Ground-truth order is
        significant for the greedy method.
    threshold : float
        Maximum centre distance in pixels, applied strictly (<).
    method : {'greedy', 'optimal'}
        'greedy' reproduces the benchmark: walk ground-truth regions in file
        order, take the nearest remaining prediction. 'optimal' minimises
        total distance with linear_sum_assignment. Only 'greedy' is
        comparable to published scores; 'optimal' is for checking how much
        the rule matters.

    Returns
    -------
    list
        One entry per ground-truth region: the matched index into
        `pred_regions`, or None.
    """
    if method not in ("greedy", "optimal"):
        raise ValueError(f"Unknown matching method: {method}")

    gt_centres = region_centroids(gt_regions)
    pred_centres = region_centroids(pred_regions)
    matches = [None] * len(gt_regions)

    if len(gt_centres) == 0 or len(pred_centres) == 0:
        return matches

    if method == "optimal":
        from scipy.optimize import linear_sum_assignment

        distances = cdist(gt_centres, pred_centres)
        # Forbid pairs over threshold by making them prohibitively expensive,
        # then drop any that the assignment was forced to take anyway.
        cost = np.where(distances < threshold, distances, 1e9)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols, strict=True):
            if distances[row, col] < threshold:
                matches[row] = int(col)
        return matches

    # Greedy in ground-truth order, mirroring neurofinder.main.match.
    remaining = pred_centres.copy()
    remaining_inds = np.arange(len(pred_centres))

    for gt_index, centre in enumerate(gt_centres):
        if len(remaining) == 0:
            break
        if np.isnan(centre).any():
            continue
        distances = cdist(remaining, centre[np.newaxis])
        if distances.min() < threshold:
            nearest = int(np.argmin(distances))
            matches[gt_index] = int(remaining_inds[nearest])
            remaining = np.delete(remaining, nearest, axis=0)
            remaining_inds = np.delete(remaining_inds, nearest)

    return matches


def _pixel_rates(gt_regions: list,
                 pred_regions: list,
                 matches: list,
                 width: int):
    """Mean inclusion and exclusion over matched pairs.

    inclusion : fraction of a ground-truth region's pixels the prediction covers.
    exclusion : fraction of a prediction's pixels that fall inside the
                ground-truth region.

    Averaged over matched pairs only, as the benchmark does.
    """
    inclusions, exclusions = [], []

    for gt_index, pred_index in enumerate(matches):
        if pred_index is None:
            continue
        gt_pixels = _encode(gt_regions[gt_index], width)
        pred_pixels = _encode(pred_regions[pred_index], width)
        if len(gt_pixels) == 0 or len(pred_pixels) == 0:
            continue
        n_shared = np.intersect1d(gt_pixels, pred_pixels, assume_unique=False).size
        inclusions.append(n_shared / len(gt_pixels))
        exclusions.append(n_shared / len(pred_pixels))

    if not inclusions:
        return 0.0, 0.0
    return float(np.mean(inclusions)), float(np.mean(exclusions))


def centroid_scores(gt_regions: list,
                    pred_regions: list,
                    shape: tuple = None,
                    threshold: float = CENTROID_THRESHOLD_PX,
                    method: str = "greedy") -> dict:
    """Headline metric: Neurofinder-compatible centroid-matched scores.

    Parameters
    ----------
    gt_regions, pred_regions : list of np.ndarray
        Region lists. Ground truth first.
    shape : tuple, optional
        (H, W), used only to encode pixels for inclusion/exclusion.
    threshold : float
        Centre distance cutoff in pixels.
    method : {'greedy', 'optimal'}

    Returns
    -------
    dict
        recall, precision, f1, inclusion, exclusion, n_matched, n_gt, n_pred,
        and `matches` (per-ground-truth-region prediction index or None),
        which the H1 recall decomposition and H3 activity curves need.
    """
    matches = match_centroids(gt_regions, pred_regions,
                              threshold=threshold, method=method)
    n_matched = sum(1 for m in matches if m is not None)
    n_gt, n_pred = len(gt_regions), len(pred_regions)

    recall = n_matched / n_gt if n_gt else 0.0
    precision = n_matched / n_pred if n_pred else 0.0

    width = _width_for(gt_regions, pred_regions, shape)
    inclusion, exclusion = _pixel_rates(gt_regions, pred_regions, matches, width)

    return {
        "recall": recall,
        "precision": precision,
        "f1": _f1(recall, precision),
        "inclusion": inclusion,
        "exclusion": exclusion,
        "n_matched": n_matched,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "threshold_px": threshold,
        "method": method,
        "matches": matches,
    }


def iou_matrix(gt_regions: list,
               pred_regions: list,
               shape: tuple = None) -> np.ndarray:
    """Pairwise IoU between two region lists.

    Builds a pixel-to-prediction lookup and counts overlaps per ground-truth
    region, which avoids scanning the image once per region pair.

    Returns
    -------
    np.ndarray
        (n_gt, n_pred) float32 IoU matrix.
    """
    n_gt, n_pred = len(gt_regions), len(pred_regions)
    iou = np.zeros((n_gt, n_pred), dtype=np.float32)
    if n_gt == 0 or n_pred == 0:
        return iou

    width = _width_for(gt_regions, pred_regions, shape)
    pred_encoded = [_encode(coords, width) for coords in pred_regions]
    pred_areas = np.array([len(c) for c in pred_encoded], dtype=np.int64)

    # Sorted (pixel -> owning prediction) table. A plain pixel->owner array
    # would keep only one owner per pixel and so undercount intersections
    # wherever predicted regions overlap.
    all_pixels = np.concatenate(pred_encoded) if pred_encoded else np.zeros(0, np.int64)
    all_owners = np.repeat(np.arange(n_pred), pred_areas)
    if all_pixels.size == 0:
        return iou
    order = np.argsort(all_pixels, kind="stable")
    sorted_pixels = all_pixels[order]
    sorted_owners = all_owners[order]

    for gt_index, coords in enumerate(gt_regions):
        encoded = _encode(coords, width)
        if encoded.size == 0:
            continue
        left = np.searchsorted(sorted_pixels, encoded, side="left")
        right = np.searchsorted(sorted_pixels, encoded, side="right")
        counts = right - left
        if not counts.any():
            continue
        # Expand the per-pixel ranges into one index array.
        total = int(counts.sum())
        starts = np.repeat(left, counts)
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        hit = sorted_owners[starts + offsets]

        intersections = np.bincount(hit, minlength=n_pred).astype(np.int64)
        union = len(encoded) + pred_areas - intersections
        with np.errstate(divide="ignore", invalid="ignore"):
            iou[gt_index] = np.where(union > 0, intersections / union, 0.0)

    return iou


def iou_scores(gt_regions: list,
               pred_regions: list,
               shape: tuple = None,
               iou_threshold: float = 0.5) -> dict:
    """Secondary metric: one-to-one matching greedy by IoU.

    Repeatedly takes the highest remaining IoU above the threshold. Unlike
    the centroid rule this is order-independent.

    Returns
    -------
    dict
        recall, precision, f1, n_matched, n_gt, n_pred, mean_iou_matched,
        iou_threshold, matches.
    """
    iou = iou_matrix(gt_regions, pred_regions, shape=shape)
    n_gt, n_pred = len(gt_regions), len(pred_regions)
    matches = [None] * n_gt
    matched_ious = []

    if n_gt and n_pred:
        working = iou.copy()
        while True:
            best = working.max()
            if best < iou_threshold or best <= 0:
                break
            gt_index, pred_index = np.unravel_index(working.argmax(), working.shape)
            matches[int(gt_index)] = int(pred_index)
            matched_ious.append(float(best))
            working[gt_index, :] = 0
            working[:, pred_index] = 0

    n_matched = len(matched_ious)
    recall = n_matched / n_gt if n_gt else 0.0
    precision = n_matched / n_pred if n_pred else 0.0

    return {
        "recall": recall,
        "precision": precision,
        "f1": _f1(recall, precision),
        "n_matched": n_matched,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "mean_iou_matched": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "iou_threshold": iou_threshold,
        "matches": matches,
    }


def score(gt_regions: list, pred_regions: list, shape: tuple = None) -> dict:
    """Headline plus secondary metrics in one flat dict for the experiment log.

    Keys are suffixed by convention: `_centroid` for the Neurofinder-compatible
    headline, `_iou50` and `_iou30` for the secondary IoU conventions.
    """
    headline = centroid_scores(gt_regions, pred_regions, shape=shape)

    result = {
        "n_gt": headline["n_gt"],
        "n_pred": headline["n_pred"],
        "precision_centroid": headline["precision"],
        "recall_centroid": headline["recall"],
        "f1_centroid": headline["f1"],
        "inclusion": headline["inclusion"],
        "exclusion": headline["exclusion"],
        "n_matched_centroid": headline["n_matched"],
    }

    for threshold in IOU_THRESHOLDS:
        secondary = iou_scores(gt_regions, pred_regions, shape=shape,
                               iou_threshold=threshold)
        tag = f"iou{int(threshold * 100)}"
        result[f"precision_{tag}"] = secondary["precision"]
        result[f"recall_{tag}"] = secondary["recall"]
        result[f"f1_{tag}"] = secondary["f1"]

    result["matches_centroid"] = headline["matches"]
    return result
