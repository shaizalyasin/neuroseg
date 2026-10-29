"""Region representation and conversions.

A set of regions is a plain list of (N, 2) integer arrays of (y, x) pixel
coordinates, one array per region. The list is the authoritative form:

- It keeps regions that overlap. A single label image cannot, because one
  neuron's pixels overwrite the other's, silently losing a neuron.
- It preserves file order. Centroid matching is greedy in
  ground-truth order, so reordering the list changes the score.

Label images are derived from it on demand, for segmentation output,
visualisation and pixel-level metrics.
"""
import warnings

import numpy as np


def regions_from_json(regions_data: list) -> list:
    """Convert parsed regions.json into the region list form.

    Parameters
    ----------
    regions_data : list of dict
        Each dict has a 'coordinates' key holding [[y, x], ...].

    Returns
    -------
    list of np.ndarray
        One (N, 2) int array per region, in file order.
    """
    regions = []
    for entry in regions_data:
        coords = np.asarray(entry.get("coordinates", []), dtype=np.int32)
        if coords.size == 0:
            regions.append(np.zeros((0, 2), dtype=np.int32))
        else:
            regions.append(coords.reshape(-1, 2))
    return regions


def regions_to_labels(regions: list, shape: tuple) -> np.ndarray:
    """Rasterise regions into a label image.

    Later regions overwrite earlier ones where they overlap, which loses
    pixels. Warns when that happens, since it makes the label image an
    inexact view of the regions.

    Parameters
    ----------
    regions : list of np.ndarray
        Region list, each (N, 2) of (y, x).
    shape : tuple
        (H, W) of the output image.

    Returns
    -------
    np.ndarray
        Int32 label image, 0 = background, i+1 = regions[i].
    """
    height, width = shape
    labels = np.zeros((height, width), dtype=np.int32)

    n_overwritten = 0
    for index, coords in enumerate(regions, start=1):
        if len(coords) == 0:
            continue
        rows, cols = coords[:, 0], coords[:, 1]
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows, cols = rows[inside], cols[inside]
        n_overwritten += int(np.count_nonzero(labels[rows, cols]))
        labels[rows, cols] = index

    if n_overwritten:
        warnings.warn(
            f"regions_to_labels: {n_overwritten} pixels claimed by more than one "
            f"region; later regions overwrote earlier ones. Use the region list "
            f"for scoring.",
            stacklevel=2,
        )

    return labels


def labels_to_regions(labels: np.ndarray) -> list:
    """Convert a label image into the region list form.

    Empty label IDs are skipped, so the returned list is compacted and its
    index no longer corresponds to the original label value.

    Parameters
    ----------
    labels : np.ndarray
        Int label image, 0 = background.

    Returns
    -------
    list of np.ndarray
        One (N, 2) int array per non-empty label, in ascending label order.
    """
    if labels.max() == 0:
        return []

    # One pass over the image rather than one per label: a 512x512 image with
    # a few hundred labels makes the per-label scan needlessly quadratic.
    flat_order = np.argsort(labels.ravel(), kind="stable")
    sorted_values = labels.ravel()[flat_order]
    first_nonzero = int(np.searchsorted(sorted_values, 1))

    flat_order = flat_order[first_nonzero:]
    sorted_values = sorted_values[first_nonzero:]
    boundaries = np.flatnonzero(np.diff(sorted_values)) + 1
    groups = np.split(flat_order, boundaries)

    regions = []
    for group in groups:
        rows, cols = np.unravel_index(group, labels.shape)
        regions.append(np.column_stack([rows, cols]).astype(np.int32))
    return regions


def region_centroids(regions: list) -> np.ndarray:
    """Centre of each region as the mean of its pixel coordinates.

    This is the definition the Neurofinder benchmark uses (regional's
    `one.center`), so it must stay a plain unweighted mean.

    Returns
    -------
    np.ndarray
        (N, 2) float64 array of (y, x) centres. Empty regions give NaN.
    """
    if not regions:
        return np.zeros((0, 2), dtype=np.float64)

    centres = np.full((len(regions), 2), np.nan, dtype=np.float64)
    for index, coords in enumerate(regions):
        if len(coords) > 0:
            centres[index] = coords.mean(axis=0)
    return centres
