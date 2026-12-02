"""Tests for src/imagej_roi.py

These labels decide the score on the external recording, so a reader that
silently shifts a cell by a pixel or drops a region would move a reported
number with nothing to show it. Each test builds a .roi file whose answer is
known and checks the reader recovers it.
"""
import struct

import numpy as np
import pytest

from src.imagej_roi import read_roi, read_roi_folder

FREEHAND, POLYGON, TRACED, RECTANGLE, LINE, POINT = 7, 0, 8, 1, 3, 10


def make_roi(vertices, roi_type=FREEHAND, magic=b"Iout", n_points=None,
             truncate=False) -> bytes:
    """A minimal ImageJ .roi file enclosing `vertices`, as [(y, x), ...]."""
    rows = [int(v[0]) for v in vertices]
    cols = [int(v[1]) for v in vertices]
    top, left = (min(rows), min(cols)) if rows else (0, 0)
    bottom, right = (max(rows), max(cols)) if rows else (0, 0)
    count = len(vertices) if n_points is None else n_points

    blob = bytearray(64)
    blob[0:4] = magic
    struct.pack_into(">h", blob, 4, 226)
    blob[6] = roi_type
    struct.pack_into(">hhhh", blob, 8, top, left, bottom, right)
    struct.pack_into(">h", blob, 16, count)
    if truncate:
        return bytes(blob)
    for value in [c - left for c in cols] + [r - top for r in rows]:
        blob += struct.pack(">h", value)
    return bytes(blob)


def write_roi(directory, name, vertices, **kwargs):
    path = directory / f"{name}.roi"
    path.write_bytes(make_roi(vertices, **kwargs))
    return path


def square(top, left, size):
    """Vertices of an axis-aligned square, inclusive of both edges."""
    bottom, right = top + size, left + size
    return [(top, left), (top, right), (bottom, right), (bottom, left)]


class TestReadRoi:

    def test_a_square_fills_its_interior(self, tmp_path):
        path = write_roi(tmp_path, "cell", square(10, 20, 3))
        pixels = read_roi(path)
        assert len(pixels) == 16          # 4x4 inclusive of both edges
        assert pixels[:, 0].min() == 10 and pixels[:, 0].max() == 13
        assert pixels[:, 1].min() == 20 and pixels[:, 1].max() == 23

    def test_coordinates_are_absolute_not_offsets(self, tmp_path):
        """The file stores offsets from the bounding box corner. Forgetting
        to add it back puts every cell in the top-left of the frame."""
        path = write_roi(tmp_path, "cell", square(100, 200, 2))
        pixels = read_roi(path)
        assert pixels[:, 0].min() == 100
        assert pixels[:, 1].min() == 200

    def test_the_result_is_y_x_not_x_y(self, tmp_path):
        """A transposed region scores against the wrong part of the frame
        and, in a square field, does so without any error."""
        path = write_roi(tmp_path, "cell", [(5, 50), (5, 55), (9, 55),
                                            (9, 50)])
        pixels = read_roi(path)
        assert pixels[:, 0].max() <= 9
        assert pixels[:, 1].min() >= 50

    @pytest.mark.parametrize("roi_type", [FREEHAND, POLYGON, TRACED])
    def test_every_area_enclosing_type_is_read(self, tmp_path, roi_type):
        path = write_roi(tmp_path, "cell", square(0, 0, 4),
                         roi_type=roi_type)
        assert len(read_roi(path)) == 25

    def test_a_rectangle_needs_no_coordinate_list(self, tmp_path):
        """ImageJ stores a rectangle as its bounding box alone."""
        path = write_roi(tmp_path, "cell", square(2, 3, 5),
                         roi_type=RECTANGLE)
        pixels = read_roi(path)
        assert pixels[:, 0].min() == 2 and pixels[:, 0].max() == 7
        assert pixels[:, 1].min() == 3 and pixels[:, 1].max() == 8

    @pytest.mark.parametrize("roi_type", [LINE, POINT])
    def test_a_type_enclosing_no_area_is_refused(self, tmp_path, roi_type):
        path = write_roi(tmp_path, "mark", square(0, 0, 3),
                         roi_type=roi_type)
        with pytest.raises(ValueError, match="encloses no area"):
            read_roi(path)

    def test_a_file_that_is_not_an_roi_is_refused(self, tmp_path):
        path = write_roi(tmp_path, "cell", square(0, 0, 3), magic=b"JUNK")
        with pytest.raises(ValueError, match="not an ImageJ ROI"):
            read_roi(path)

    def test_a_truncated_file_is_refused(self, tmp_path):
        """Silently reading past the end would invent coordinates."""
        path = write_roi(tmp_path, "cell", square(0, 0, 3), truncate=True)
        with pytest.raises(ValueError, match="coordinates"):
            read_roi(path)

    def test_no_coordinates_gives_an_empty_region(self, tmp_path):
        path = write_roi(tmp_path, "cell", [], n_points=0)
        assert read_roi(path).shape == (0, 2)

    def test_pixels_outside_the_frame_are_dropped(self, tmp_path):
        """ImageJ allows an ROI drawn past the image edge; a region that
        indexed outside the frame would raise deep inside scoring."""
        path = write_roi(tmp_path, "cell", square(8, 8, 6))
        pixels = read_roi(path, shape=(12, 12))
        assert pixels[:, 0].max() < 12 and pixels[:, 1].max() < 12
        assert len(pixels) == 16

    def test_a_pixel_is_never_listed_twice(self, tmp_path):
        """An outline that doubles back repeats a pixel, which would weight
        it twice in the pixel-level metrics."""
        path = write_roi(tmp_path, "cell",
                         [(0, 0), (0, 4), (0, 0), (4, 4), (4, 0)])
        pixels = read_roi(path)
        assert len(np.unique(pixels, axis=0)) == len(pixels)

    def test_the_dtype_matches_the_project_region_form(self, tmp_path):
        path = write_roi(tmp_path, "cell", square(0, 0, 3))
        assert read_roi(path).dtype == np.int32


class TestReadRoiFolder:

    def test_regions_come_back_in_filename_order(self, tmp_path):
        """Centroid matching is greedy in ground-truth order, so an
        unstable order would change the score between runs."""
        write_roi(tmp_path, "c", square(30, 30, 2))
        write_roi(tmp_path, "a", square(10, 10, 2))
        write_roi(tmp_path, "b", square(20, 20, 2))
        regions = read_roi_folder(tmp_path)
        assert [int(r[:, 0].min()) for r in regions] == [10, 20, 30]

    def test_every_file_becomes_a_region(self, tmp_path):
        for index in range(5):
            write_roi(tmp_path, f"cell{index}", square(index * 5, 0, 2))
        assert len(read_roi_folder(tmp_path)) == 5

    def test_an_empty_region_is_not_returned(self, tmp_path):
        write_roi(tmp_path, "real", square(0, 0, 3))
        write_roi(tmp_path, "empty", [], n_points=0)
        assert len(read_roi_folder(tmp_path)) == 1

    def test_a_missing_folder_says_so(self, tmp_path):
        with pytest.raises(ValueError, match="No ROI folder"):
            read_roi_folder(tmp_path / "absent")

    def test_a_folder_without_rois_says_so(self, tmp_path):
        (tmp_path / "notes.txt").write_text("nothing here")
        with pytest.raises(ValueError, match="no .roi files"):
            read_roi_folder(tmp_path)

    def test_strict_refuses_a_bad_file_and_lenient_skips_it(self, tmp_path):
        write_roi(tmp_path, "cell", square(0, 0, 3))
        write_roi(tmp_path, "mark", square(0, 0, 3), roi_type=POINT)
        with pytest.raises(ValueError):
            read_roi_folder(tmp_path)
        assert len(read_roi_folder(tmp_path, strict=False)) == 1

    def test_the_frame_shape_is_passed_through(self, tmp_path):
        write_roi(tmp_path, "cell", square(8, 8, 6))
        regions = read_roi_folder(tmp_path, shape=(12, 12))
        assert regions[0][:, 0].max() < 12


class TestAgainstTheRealLabels:
    """The reader is only useful if it reads the actual files, which are
    not in the repository. Skipped where the data is absent."""

    FOLDER = ("data/mendeley_data/mendeley_data_NLS/ExampleData/"
              "Fish1_Right_Analyzed/Cell_ROIs")

    def test_all_regions_load_and_sit_inside_the_frame(self):
        from pathlib import Path
        folder = Path(__file__).resolve().parent.parent / self.FOLDER
        if not folder.is_dir():
            pytest.skip("external recording not present")

        regions = read_roi_folder(folder, shape=(512, 512))
        assert len(regions) == 396
        pixels = np.vstack(regions)
        assert pixels.min() >= 0
        assert pixels[:, 0].max() < 512 and pixels[:, 1].max() < 512
        areas = np.array([len(r) for r in regions])
        # Nuclei, so compact: a reader bug that merged two cells or dropped
        # the fill would move this by an order of magnitude.
        assert 50 < np.median(areas) < 400
