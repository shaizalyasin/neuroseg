"""Tests for src/segment/correlation.py and src/segment/cellpose.py"""

import numpy as np
import pytest

from src.segment.correlation import (compute_correlation_map,
                                     quantile_threshold,
                                     segment_correlation)


class TestComputeCorrelationMap:
    """Tests for the correlation map computation."""

    def test_output_shape(self):
        """Correlation map should be (H, W)."""
        dff = np.random.randn(50, 20, 30).astype(np.float32)
        result = compute_correlation_map(dff, window=3)
        assert result.shape == (20, 30)

    def test_output_dtype(self):
        """Correlation map should be float32."""
        dff = np.random.randn(30, 10, 10).astype(np.float32)
        result = compute_correlation_map(dff, window=3)
        assert result.dtype == np.float32

    def test_correlated_region_is_brighter(self):
        """A region with correlated time series should have higher values."""
        rng = np.random.RandomState(42)
        dff = rng.randn(100, 30, 30).astype(np.float32) * 0.1

        # Add a correlated signal in a 5x5 patch
        signal = np.sin(np.linspace(0, 6 * np.pi, 100)).astype(np.float32)
        for y in range(10, 15):
            for x in range(10, 15):
                dff[:, y, x] += signal

        corr_map = compute_correlation_map(dff, window=3)

        # Mean correlation in the patch should be higher than background
        patch_mean = corr_map[10:15, 10:15].mean()
        bg_mean = corr_map[:5, :5].mean()
        assert patch_mean > bg_mean

    @pytest.mark.parametrize("tile", [4, 7, 16, 1024])
    def test_tiling_does_not_change_the_result(self, tile):
        """The map is accumulated in spatial tiles to avoid materialising a
        filtered copy of the stack. The temporal filter mixes no pixels, so
        every tile size must give the same map."""
        rng = np.random.default_rng(0)
        dff = rng.standard_normal((40, 37, 53)).astype(np.float32)
        signal = rng.standard_normal(40).astype(np.float32)
        dff[:, 10:18, 10:18] += signal[:, None, None] * 3

        reference = compute_correlation_map(dff, window=5, tile=1024)
        tiled = compute_correlation_map(dff, window=5, tile=tile)
        assert np.abs(reference - tiled).max() < 1e-5

    def test_even_window_rejected(self):
        dff = np.random.randn(10, 10, 10).astype(np.float32)
        with pytest.raises(ValueError, match="must be odd"):
            compute_correlation_map(dff, window=4)

    def test_values_are_bounded_like_correlations(self):
        rng = np.random.default_rng(1)
        dff = rng.standard_normal((60, 20, 20)).astype(np.float32)
        corr_map = compute_correlation_map(dff, window=3)
        assert corr_map.min() >= -1.01
        assert corr_map.max() <= 1.01


class TestSegmentCorrelation:
    """Tests for correlation-based segmentation."""

    def test_output_shape(self):
        """Label image should match input shape."""
        corr_map = np.random.randn(30, 30).astype(np.float32)
        labels = segment_correlation(corr_map)
        assert labels.shape == (30, 30)

    def test_area_filtering(self):
        """ROIs outside area bounds should be removed."""
        # Create a map with one small region and one large region
        corr_map = np.zeros((50, 50), dtype=np.float32)
        corr_map[5:7, 5:7] = 1.0      # area = 4 (too small if min_area=5)
        corr_map[20:30, 20:30] = 1.0   # area = 100

        labels = segment_correlation(corr_map, threshold=0.5,
                                     min_area=5, max_area=500)
        # Small region should be filtered out
        assert labels[6, 6] == 0
        # Large region should be kept
        assert labels[25, 25] > 0

    def test_uniform_map_gives_zero_rois(self):
        """A zero correlation map should produce 0 ROIs."""
        corr_map = np.zeros((20, 20), dtype=np.float32)
        labels = segment_correlation(corr_map)
        assert labels.max() == 0


class TestSegmentCellpose:
    """Tests for Cellpose segmentation.

    These tests are kept lightweight since Cellpose requires
    model download on first run.
    """

    def test_import(self):
        """Cellpose module should be importable."""
        from src.segment.cellpose import segment_cellpose
        assert callable(segment_cellpose)


class TestCellposeIsOptional:
    """Importing the pipeline must not require cellpose or torch.

    Only the morphology detector needs them. Importing them at module level
    meant main.py could not be imported at all without a multi-gigabyte
    install, which broke continuous integration.
    """

    def test_module_has_no_top_level_cellpose_import(self):
        import pathlib
        source = pathlib.Path("src/segment/cellpose.py").read_text()
        for line in source.splitlines():
            if line.startswith(("import cellpose", "from cellpose")):
                raise AssertionError(
                    f"cellpose imported at module level: {line!r}. Import it "
                    f"inside the function that needs it instead.")

    def test_constants_available_without_loading_a_model(self):
        from src.segment.cellpose import DEFAULT_MODEL, model_name
        assert DEFAULT_MODEL == "cpsam"
        assert model_name() == "cpsam"


class TestNullThreshold:
    """A fixed correlation threshold cannot transfer between recordings: 0.15
    is roughly the chance level for a 400-frame recording, and the benchmark
    runs from 1825 to 8000 frames. Calibrating against each recording's own
    chance level is what makes the detector comparable across them."""

    def _field(self, T, amplitude, seed=0, size=64):
        from scipy.ndimage import gaussian_filter1d
        rng = np.random.default_rng(seed)
        dff = rng.standard_normal((T, size, size)).astype(np.float32)
        if amplitude:
            signal = gaussian_filter1d(
                rng.standard_normal(T).astype(np.float32), sigma=5)
            signal /= signal.std()
            dff[:, 20:31, 20:31] += signal[:, None, None] * amplitude
        return dff

    def test_threshold_falls_with_more_timepoints(self):
        """Chance correlation scales as 1/sqrt(T), so a longer recording must
        get a lower threshold -- that is the whole point."""
        from src.segment.correlation import null_threshold
        short = null_threshold(self._field(200, 0), tile=32)
        long = null_threshold(self._field(1600, 0), tile=32)
        assert short > long

    def test_no_signal_yields_no_regions(self):
        """Otsu invents regions on a noise field; this must not."""
        from src.segment.correlation import (compute_correlation_map,
                                             null_threshold, segment_correlation)
        dff = self._field(600, 0)
        threshold = null_threshold(dff, tile=32)
        labels = segment_correlation(compute_correlation_map(dff, tile=1024),
                                     threshold=threshold,
                                     min_area=20, max_area=500)
        assert labels.max() == 0

    def test_weak_signal_is_still_found(self):
        from src.segment.correlation import (compute_correlation_map,
                                             null_threshold, segment_correlation)
        dff = self._field(600, amplitude=0.25)
        threshold = null_threshold(dff, tile=32)
        labels = segment_correlation(compute_correlation_map(dff, tile=1024),
                                     threshold=threshold,
                                     min_area=20, max_area=500)
        assert labels.max() >= 1

    def test_reproducible_for_a_given_seed(self):
        from src.segment.correlation import null_threshold
        dff = self._field(400, amplitude=0.5)
        assert null_threshold(dff, seed=3, tile=32) == null_threshold(
            dff, seed=3, tile=32)

    def test_time_shift_destroys_real_correlation(self):
        """The null must actually remove the planted signal, or the threshold
        it produces would be contaminated by it."""
        from src.segment.correlation import compute_correlation_map
        dff = self._field(600, amplitude=2.0)
        real = compute_correlation_map(dff, tile=1024)
        null = compute_correlation_map(
            dff, tile=32, time_shift_rng=np.random.default_rng(0))
        assert real[20:31, 20:31].mean() > 0.3
        assert null[20:31, 20:31].mean() < 0.1


def two_neurons_joined_by_neuropil():
    """Two cells with a dim correlated bridge between them.

    The bridge is what a permissive threshold catches, fusing both cells into
    one component far larger than any real cell.
    """
    height = width = 64
    yy, xx = np.mgrid[0:height, 0:width]

    def blob(cy, cx, sigma):
        return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))

    field = 0.6 * blob(32, 22, 4.0) + 0.6 * blob(32, 42, 4.0)
    return (field + 0.25 * blob(32, 32, 9.0)).astype(np.float32)


class TestQuantileThreshold:
    def test_keeps_the_requested_fraction_of_pixels(self):
        rng = np.random.default_rng(0)
        corr_map = rng.normal(size=(64, 64)).astype(np.float32)
        threshold = quantile_threshold(corr_map, 90.0)
        kept = np.count_nonzero(corr_map > threshold) / corr_map.size
        assert kept == pytest.approx(0.10, abs=0.01)

    def test_scale_free(self):
        """Ten times the dF/F scale must give ten times the threshold.

        This is the property a fixed threshold lacks, and the reason one
        tuned on an 8000-frame recording found 4 regions on a 400-frame one.
        """
        corr_map = two_neurons_joined_by_neuropil()
        plain = quantile_threshold(corr_map, 92.0)
        scaled = quantile_threshold(corr_map * 10.0, 92.0)
        assert scaled == pytest.approx(plain * 10.0, rel=1e-5)

    def test_rejects_percentiles_outside_the_open_interval(self):
        corr_map = two_neurons_joined_by_neuropil()
        for bad in (0.0, 100.0, -5.0, 101.0):
            with pytest.raises(ValueError):
                quantile_threshold(corr_map, bad)


class TestOversizedSplitting:
    def test_splitting_is_off_by_default(self):
        """Measured worse, so the default must stay off.

        Mean F1 over the 19 series is 0.334 with oversized components
        discarded and 0.296 with them split, worse on 15 of 19. If the
        default flips back, the reported numbers stop matching the code.
        """
        import inspect

        default = inspect.signature(
            segment_correlation).parameters["split_oversized"].default
        assert default is False

    def test_merged_cells_are_discarded_without_splitting(self):
        """The regression this guards against.

        A merged component exceeds max_area and is thrown away whole, so a
        more permissive threshold returns fewer ROIs than a strict one. That
        is what made the null-calibrated threshold return 0 regions on 04.01
        and 29 on 01.00.
        """
        corr_map = two_neurons_joined_by_neuropil()
        strict = segment_correlation(corr_map, threshold=0.45, min_area=20,
                                     max_area=500, split_oversized=False)
        permissive = segment_correlation(corr_map, threshold=0.12, min_area=20,
                                         max_area=500, split_oversized=False)
        assert strict.max() == 2
        assert permissive.max() == 0

    def test_splitting_recovers_both_cells(self):
        corr_map = two_neurons_joined_by_neuropil()
        labels = segment_correlation(corr_map, threshold=0.12, min_area=20,
                                     max_area=500, split_oversized=True)
        assert labels.max() == 2

        centres = sorted(tuple(np.mean(np.argwhere(labels == i), axis=0))
                         for i in range(1, labels.max() + 1))
        for (y, x), (true_y, true_x) in zip(centres, [(32, 22), (32, 42)]):
            assert abs(y - true_y) < 5
            assert abs(x - true_x) < 5

    def test_a_single_genuinely_large_blob_is_still_rejected(self):
        """Splitting must not invent cells where there is only one peak."""
        height = width = 64
        yy, xx = np.mgrid[0:height, 0:width]
        one_big = np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2)
                         / (2 * 18.0 ** 2)).astype(np.float32)
        labels = segment_correlation(one_big, threshold=0.2, min_area=20,
                                     max_area=500, split_oversized=True)
        assert labels.max() == 0

    def test_splitting_never_reduces_the_count(self):
        corr_map = two_neurons_joined_by_neuropil()
        for threshold in (0.10, 0.15, 0.20, 0.30, 0.45):
            without = segment_correlation(corr_map, threshold=threshold,
                                          min_area=20, max_area=500,
                                          split_oversized=False).max()
            with_split = segment_correlation(corr_map, threshold=threshold,
                                             min_area=20, max_area=500,
                                             split_oversized=True).max()
            assert with_split >= without
