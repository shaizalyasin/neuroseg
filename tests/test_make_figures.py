"""Tests for the figure scripts.

The figures themselves are not asserted on, because an image comparison test
is brittle and tells you nothing about whether the number drawn is right. What
is tested is the selection logic that decides *which* numbers get drawn, since
that is where a figure could silently disagree with the table it illustrates.
"""
import numpy as np
import pytest

from scripts.make_figures import h1_table
from scripts.overview_figure import cache_path, crop_regions


class TestH1Table:
    """The figures must select runs exactly as the analysis scripts do."""

    def records(self):
        return [
            {"dataset": "02.00", "method": "cellpose", "hypothesis": "h1",
             "f1_centroid": "0.703"},
            {"dataset": "02.00", "method": "correlation", "hypothesis": "h1",
             "f1_centroid": "0.683"},
            {"dataset": "03.00", "method": "cellpose", "hypothesis": "h1",
             "f1_centroid": "0.923"},
            {"dataset": "01.00", "method": "cellpose", "hypothesis": "h2a",
             "f1_centroid": "0.111"},
        ]

    def test_keeps_only_the_named_hypothesis(self):
        """A figure that pooled hypotheses would plot H2a's degraded arms.

        H2a deliberately feeds the pipeline a damaged movie. Those runs are
        the most recent ones for their recordings, so without filtering they
        become the baselines and invert the headline result.
        """
        table = h1_table(self.records())
        assert "01.00" not in table

    def test_excludes_the_saturated_series(self):
        """03.00 scores 0.923 on centroids and 0.164 on IoU-50.

        Both cannot describe the same segmentation. It is excluded from
        pooled results, and a figure that included it would show a number no
        table in the report contains.
        """
        table = h1_table(self.records())
        assert "03.00" not in table
        assert "02.00" in table

    def test_reads_the_requested_metric(self):
        table = h1_table(self.records(), "f1_centroid")
        assert table["02.00"]["cellpose"] == pytest.approx(0.703)
        assert table["02.00"]["correlation"] == pytest.approx(0.683)


class TestCropRegions:
    """Ground truth has to be cropped the same way the pixels are."""

    def test_keeps_regions_wholly_inside_and_shifts_them(self):
        region = np.array([[105, 105], [105, 106], [106, 105]])
        kept = crop_regions([region], offset=(100, 100), shape=(20, 20))
        assert len(kept) == 1
        np.testing.assert_array_equal(kept[0],
                                      [[5, 5], [5, 6], [6, 5]])

    def test_drops_a_region_straddling_the_edge(self):
        """A half-cropped neuron is not a neuron the detector can find.

        Keeping its surviving pixels would move its centroid, and centroid
        matching is the headline metric, so a straddling region would be
        scored against a centre the recording does not have.
        """
        straddling = np.array([[99, 105], [100, 105], [101, 105]])
        assert crop_regions([straddling], offset=(100, 100),
                            shape=(20, 20)) == []

    def test_drops_a_region_past_the_far_edge(self):
        far = np.array([[119, 119], [120, 119]])
        assert crop_regions([far], offset=(100, 100), shape=(20, 20)) == []

    def test_offset_of_zero_is_a_no_op_for_an_interior_region(self):
        region = np.array([[3, 4], [3, 5]])
        kept = crop_regions([region], offset=(0, 0), shape=(10, 10))
        np.testing.assert_array_equal(kept[0], region)


class TestCachePath:
    def test_names_the_cache_after_series_and_crop(self, tmp_path):
        class Args:
            out = tmp_path
            series = "02.00"
            crop = 160

        path = cache_path(Args())
        assert path.name == ".overview_02.00_160.npz"
        assert path.parent == tmp_path

    def test_a_different_crop_is_a_different_cache(self, tmp_path):
        """Reusing a 160 px cache for a 256 px request would be silent.

        The arrays would load, the figure would render, and it would be of
        the wrong crop.
        """
        class Args:
            out = tmp_path
            series = "02.00"
            crop = 160

        class Other(Args):
            crop = 256

        assert cache_path(Args()) != cache_path(Other())
