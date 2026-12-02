"""Read ImageJ/Fiji .roi files into the project's region form.

Labels for the external recordings come as one binary .roi file per cell,
the format Fiji's ROI Manager writes, rather than as a Neurofinder
regions.json. This module converts them so that `src.evaluate` scores an
external dataset by exactly the same code path as Neurofinder, with no
second scoring rule to keep in step.

Written out rather than taken from a package, for the same reason
`src/evaluate.py` reimplements the Neurofinder matcher: the format is small
and fully specified, and a dependency that has to install on the cluster is
a larger risk than sixty lines that are pinned by tests.

The format, from the ImageJ source (ij/io/RoiDecoder.java), big-endian
throughout:

    offset  0   magic 'Iout'
            4   version (short)
            6   type (byte)
            8   top, left, bottom, right (4 shorts) -- bounding box
           16   n coordinates (short)
           64   n x-offsets, then n y-offsets (shorts), relative to
                (left, top)

The stored coordinates trace the cell's outline. The project's region form
is the filled interior -- every pixel of the cell, as regions.json gives --
so the outline is rasterised here.
"""
import struct
from pathlib import Path

import numpy as np
from skimage.draw import polygon

MAGIC = b"Iout"
HEADER_SIZE = 64

# Only the types that enclose an area can become a region. ImageJ's own
# numbering; a line or a point describes no pixels to score against.
POLYGONAL = {0: "polygon", 7: "freehand", 8: "traced"}
TYPE_NAMES = {0: "polygon", 1: "rectangle", 2: "oval", 3: "line",
              4: "freeline", 5: "polyline", 6: "none", 7: "freehand",
              8: "traced", 9: "angle", 10: "point"}


def _outline(blob: bytes, name: str):
    """The (y, x) outline vertices of one .roi file's contents."""
    if len(blob) < HEADER_SIZE or blob[:4] != MAGIC:
        raise ValueError(
            f"{name} is not an ImageJ ROI: expected the magic bytes "
            f"{MAGIC!r} at the start, found {blob[:4]!r}")

    roi_type = blob[6]
    top, left, _bottom, _right = struct.unpack(">hhhh", blob[8:16])
    n_points, = struct.unpack(">h", blob[16:18])

    if roi_type == 1:
        # A rectangle stores no coordinate list; its four corners are the
        # bounding box. Kept because ROI Managers mix types freely.
        bottom, right = _bottom, _right
        rows = np.array([top, top, bottom, bottom], dtype=np.float64)
        cols = np.array([left, right, right, left], dtype=np.float64)
        return rows, cols

    if roi_type not in POLYGONAL:
        raise ValueError(
            f"{name} is a {TYPE_NAMES.get(roi_type, roi_type)} ROI, which "
            f"encloses no area. Only "
            f"{', '.join(sorted(POLYGONAL.values()))} and rectangle ROIs "
            f"describe a region of pixels.")

    if n_points <= 0:
        return np.zeros(0), np.zeros(0)

    need = HEADER_SIZE + 4 * n_points
    if len(blob) < need:
        raise ValueError(
            f"{name} claims {n_points} coordinates, which needs {need} "
            f"bytes, but the file is {len(blob)}.")

    # Integer offsets from the bounding box corner. Files written with
    # subpixel resolution carry float copies after these, deliberately
    # ignored: a label is being rasterised to whole pixels either way.
    xs = struct.unpack(f">{n_points}h", blob[HEADER_SIZE:HEADER_SIZE
                                             + 2 * n_points])
    ys = struct.unpack(f">{n_points}h", blob[HEADER_SIZE + 2 * n_points:need])
    return (np.asarray(ys, dtype=np.float64) + top,
            np.asarray(xs, dtype=np.float64) + left)


def read_roi(path, shape=None) -> np.ndarray:
    """One .roi file as an (N, 2) array of filled (y, x) pixels.

    Parameters
    ----------
    path : str or Path
        The .roi file.
    shape : tuple, optional
        (H, W) of the recording. Pixels outside it are dropped, which
        matters because ImageJ lets an ROI be drawn past the edge of the
        image and a region must not index outside the frame it describes.

    Returns
    -------
    np.ndarray
        (N, 2) int32 (y, x). Empty when the outline encloses no pixel.
    """
    path = Path(path)
    rows, cols = _outline(path.read_bytes(), path.name)
    if rows.size == 0:
        return np.zeros((0, 2), dtype=np.int32)

    # polygon() returns the interior; a one-pixel-wide outline encloses
    # nothing, so fall back to the traced pixels themselves rather than
    # silently returning an empty region.
    filled_r, filled_c = polygon(rows, cols, shape=shape)
    if filled_r.size == 0:
        filled_r = np.rint(rows).astype(np.int64)
        filled_c = np.rint(cols).astype(np.int64)
        if shape is not None:
            inside = ((filled_r >= 0) & (filled_r < shape[0])
                      & (filled_c >= 0) & (filled_c < shape[1]))
            filled_r, filled_c = filled_r[inside], filled_c[inside]

    pixels = np.column_stack([filled_r, filled_c]).astype(np.int32)
    # An outline that doubles back can list a pixel twice; inclusion and
    # exclusion are computed per pixel, so duplicates would weight it twice.
    return np.unique(pixels, axis=0) if pixels.size else pixels


def read_roi_folder(directory, shape=None, strict: bool = True) -> list:
    """Every .roi file in a directory, as a region list.

    Sorted by filename, because `src.regions` treats list order as
    authoritative -- centroid matching is greedy in ground-truth order, so
    an unstable order would quietly change the score between runs.

    Parameters
    ----------
    directory : str or Path
        Folder of .roi files, as Fiji's ROI Manager exports.
    shape : tuple, optional
        (H, W) of the recording, to clip against.
    strict : bool
        Raise on a file that encloses no area. With False such files are
        skipped, for a folder that mixes cell outlines with annotations.

    Returns
    -------
    list
        (N, 2) int32 arrays, one per ROI, empty regions dropped.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"No ROI folder at {directory}")

    files = sorted(directory.glob("*.roi"))
    if not files:
        raise ValueError(f"{directory} holds no .roi files")

    regions = []
    for path in files:
        try:
            pixels = read_roi(path, shape=shape)
        except ValueError:
            if strict:
                raise
            continue
        if len(pixels):
            regions.append(pixels)
    return regions
