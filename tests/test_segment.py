"""Tests for src/segment/correlation.py and src/segment/cellpose.py"""

import numpy as np
import pytest

from src.segment.correlation import compute_correlation_map, segment_correlation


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
