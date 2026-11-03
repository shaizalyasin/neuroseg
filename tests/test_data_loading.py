"""Tests for src/data_loading.py"""

import numpy as np
import pytest
import tempfile
import os

from src.data_loading import (area_bounds_px, load_tif, load_data,
                              pixels_per_micron, summarise)


class TestLoadTif:
    """Tests for TIF loading."""

    def test_load_tif_returns_float32(self, tmp_path):
        """Loaded TIF data should be float32."""
        import tifffile
        # Create a small synthetic TIF
        data = np.random.randint(0, 1000, (10, 32, 32), dtype=np.uint16)
        path = tmp_path / "test.tif"
        tifffile.imwrite(str(path), data)

        result = load_tif(str(path))
        assert result.dtype == np.float32

    def test_load_tif_shape(self, tmp_path):
        """Loaded TIF should preserve shape."""
        import tifffile
        data = np.random.randint(0, 1000, (5, 20, 30), dtype=np.uint16)
        path = tmp_path / "test.tif"
        tifffile.imwrite(str(path), data)

        result = load_tif(str(path))
        assert result.shape == (5, 20, 30)

    def test_load_tif_file_not_found(self):
        """Should raise FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            load_tif("nonexistent.tif")


class TestLoadData:
    """Tests for the format dispatcher."""

    def test_dispatch_tif(self, tmp_path):
        """Should dispatch .tif to load_tif."""
        import tifffile
        data = np.random.randint(0, 100, (3, 10, 10), dtype=np.uint16)
        path = tmp_path / "test.tif"
        tifffile.imwrite(str(path), data, photometric='minisblack')

        result = load_data(str(path))
        assert result.shape == (3, 10, 10)

    def test_dispatch_unsupported(self, tmp_path):
        """Should raise ValueError for unsupported formats."""
        path = tmp_path / "test.xyz"
        path.write_text("dummy")
        with pytest.raises(ValueError, match="Unsupported"):
            load_data(str(path))

    @pytest.mark.parametrize("suffix", [".czi", ".sec"])
    def test_czi_formats_are_dropped(self, suffix):
        """CZI/.sec support was dropped from the main path."""
        with pytest.raises(ValueError, match="Unsupported"):
            load_data(f"nonexistent{suffix}")


class TestFrameRate:
    """The rate comes from info.json and is never defaulted: a silent 6.0 Hz
    fallback previously mis-scored the 8 Hz development set."""

    def test_reads_rate(self):
        from src.data_loading import frame_rate
        assert frame_rate({"rate-hz": 8}) == 8.0

    def test_missing_rate_raises(self):
        from src.data_loading import frame_rate
        with pytest.raises(KeyError, match="must not be guessed"):
            frame_rate({"lab": "Svoboda Lab"})


class TestNeurofinderPathResolution:

    def test_unknown_series_raises_with_hint(self, tmp_path, monkeypatch):
        from src.config import ENV_DATA, neurofinder_path
        monkeypatch.setenv(ENV_DATA, str(tmp_path))
        with pytest.raises(FileNotFoundError, match=ENV_DATA):
            neurofinder_path("99.99")

    def test_finds_flat_layout(self, tmp_path, monkeypatch):
        from src.config import ENV_DATA, neurofinder_path
        monkeypatch.setenv(ENV_DATA, str(tmp_path))
        (tmp_path / "neurofinder.02.00" / "images").mkdir(parents=True)
        assert neurofinder_path("02.00").name == "neurofinder.02.00"

    def test_finds_doubled_layout(self, tmp_path, monkeypatch):
        """Unzipping produces neurofinder.02.00/neurofinder.02.00/."""
        from src.config import ENV_DATA, neurofinder_path
        monkeypatch.setenv(ENV_DATA, str(tmp_path))
        nested = tmp_path / "neurofinder.02.00" / "neurofinder.02.00"
        (nested / "images").mkdir(parents=True)
        assert neurofinder_path("02.00") == nested


class TestSummarise:
    """Tests for the summarise function."""

    def test_summarise_no_error(self, capsys):
        """Should print stats without error."""
        data = np.random.randn(10, 20, 20).astype(np.float32)
        summarise(data, "test_array")
        captured = capsys.readouterr()
        assert "test_array" in captured.out
        assert "shape" in captured.out
        assert "dtype" in captured.out


# Every training-lab recording is at this scale; the held-out ones are not.
REFERENCE_PPM = 1.15


class TestPixelsPerMicron:
    def test_reads_the_field(self):
        assert pixels_per_micron({"pixels-per-micron": 1.7007} ) == 1.7007

    def test_raises_rather_than_guessing(self):
        """A guessed scale silently changes what the area filter means."""
        with pytest.raises(KeyError, match="pixels-per-micron"):
            pixels_per_micron({"rate-hz": 8.0})


class TestAreaBoundsPx:
    def test_identity_at_the_reference_scale(self):
        """Converting must reproduce the pixel bounds it was derived from.

        The physical bounds are defined as 20-500 px at the training labs'
        scale, so at that scale the conversion is a no-op. If this drifts,
        the training-lab numbers stop being comparable to the pixel-bound
        runs they are supposed to match exactly.
        """
        per_px = 1.0 / REFERENCE_PPM ** 2
        bounds = area_bounds_px({"pixels-per-micron": REFERENCE_PPM},
                                20 * per_px, 500 * per_px)
        assert bounds == (20, 500)

    def test_coarser_recordings_get_tighter_pixel_bounds(self):
        """Fewer pixels per micron means a cell covers fewer pixels."""
        per_px = 1.0 / REFERENCE_PPM ** 2
        low, high = area_bounds_px({"pixels-per-micron": 0.8},
                                   20 * per_px, 500 * per_px)
        assert low < 20 and high < 500

    def test_finer_recordings_get_wider_pixel_bounds(self):
        per_px = 1.0 / REFERENCE_PPM ** 2
        low, high = area_bounds_px({"pixels-per-micron": 1.7007},
                                   20 * per_px, 500 * per_px)
        assert low > 20 and high > 500

    def test_bounds_scale_with_the_square_of_the_resolution(self):
        """Area, not length: halving the scale quarters the pixel count."""
        coarse = area_bounds_px({"pixels-per-micron": 1.0}, 100.0, 400.0)
        fine = area_bounds_px({"pixels-per-micron": 2.0}, 100.0, 400.0)
        assert fine[0] == pytest.approx(coarse[0] * 4, rel=0.01)
        assert fine[1] == pytest.approx(coarse[1] * 4, rel=0.01)

    def test_missing_scale_still_raises(self):
        with pytest.raises(KeyError):
            area_bounds_px({}, 15.0, 378.0)
