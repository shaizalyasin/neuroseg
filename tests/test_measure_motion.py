"""Tests for the H2 motion measurement.

H2 compares how the two detectors degrade as motion increases, so the motion
number it is plotted against has to mean something specific. Median
displacement does not: a recording that drifts slowly and one that jumps
frame to frame can have the same median while only the second blurs a
correlation map.
"""

import numpy as np
import pytest
import tifffile

from scripts.measure_motion import (COLUMNS, EDGE_FRACTION, strided_stack,
                                    summarise_motion)


def ramp(n, total=6.0):
    """Steady drift along y, steady frame to frame."""
    return np.column_stack([np.linspace(0, total, n), np.zeros(n)])


class TestSummariseMotion:

    def test_a_still_recording_is_near_zero_everywhere(self):
        shifts = np.random.default_rng(0).normal(0, 0.05, (500, 2))
        stats = summarise_motion(shifts)
        assert stats["median_px"] < 0.2
        assert stats["jitter_px"] < 0.2
        assert stats["drift_px"] < 0.2

    def test_drift_is_the_net_movement_end_to_end(self):
        stats = summarise_motion(ramp(500, total=6.0))
        # Averaged over the end windows, so slightly inside the full range.
        assert stats["drift_px"] == pytest.approx(6.0 * (1 - EDGE_FRACTION),
                                                  rel=0.05)

    def test_steady_drift_has_almost_no_jitter(self):
        """Registration removes drift; what survives it is jitter."""
        stats = summarise_motion(ramp(500))
        assert stats["jitter_px"] < 0.05

    def test_jitter_without_drift_is_detected(self):
        shifts = np.random.default_rng(1).normal(0, 2.0, (500, 2))
        stats = summarise_motion(shifts)
        assert stats["jitter_px"] > 1.0
        assert stats["drift_px"] < 1.0

    def test_median_alone_cannot_separate_the_two(self):
        """Why both columns exist rather than one headline number."""
        drift = summarise_motion(ramp(500, total=6.0))
        jitter = summarise_motion(
            np.random.default_rng(1).normal(0, 2.0, (500, 2)))
        assert abs(drift["median_px"] - jitter["median_px"]) < 1.0
        assert drift["jitter_px"] < jitter["jitter_px"] / 10

    def test_max_is_at_least_the_p95(self):
        shifts = np.random.default_rng(2).normal(0, 1.0, (300, 2))
        stats = summarise_motion(shifts)
        assert stats["max_px"] >= stats["p95_px"] >= stats["median_px"]

    def test_magnitude_is_a_distance_not_a_component(self):
        """A pure diagonal shift of (3, 4) is 5 pixels, not 3 or 4."""
        shifts = np.tile([3.0, 4.0], (50, 1))
        assert summarise_motion(shifts)["median_px"] == pytest.approx(5.0)

    def test_single_frame_does_not_divide_by_zero(self):
        stats = summarise_motion(np.array([[1.0, 1.0]]))
        assert stats["jitter_px"] == 0.0


class TestStridedStack:

    @staticmethod
    def make_series(directory, n_frames, size=8):
        images = directory / "images"
        images.mkdir(parents=True)
        for index in range(n_frames):
            frame = np.full((size, size), index, dtype=np.uint16)
            tifffile.imwrite(str(images / f"frame{index:05d}.tiff"), frame)
        return directory

    def test_reads_every_nth_frame(self, tmp_path):
        folder = self.make_series(tmp_path / "s", 50)
        stack, n_total = strided_stack(folder, stride=10)
        assert n_total == 50
        assert stack.shape[0] == 5

    def test_reports_the_untruncated_frame_count(self, tmp_path):
        """The CSV records how long the recording is, not how much was read."""
        folder = self.make_series(tmp_path / "s", 37)
        _, n_total = strided_stack(folder, stride=7)
        assert n_total == 37

    def test_frames_are_spread_across_the_recording(self, tmp_path):
        """Each frame is filled with its own index, so the values read back
        show which frames were taken."""
        folder = self.make_series(tmp_path / "s", 50)
        stack, _ = strided_stack(folder, stride=10)
        assert [int(frame[0, 0]) for frame in stack] == [0, 10, 20, 30, 40]

    def test_stride_of_one_reads_everything(self, tmp_path):
        folder = self.make_series(tmp_path / "s", 12)
        stack, n_total = strided_stack(folder, stride=1)
        assert stack.shape[0] == n_total == 12

    def test_float32_so_registration_does_not_wrap(self, tmp_path):
        """Frames are uint16 on disk; subtraction on that dtype wraps."""
        folder = self.make_series(tmp_path / "s", 5)
        stack, _ = strided_stack(folder, stride=1)
        assert stack.dtype == np.float32

    def test_missing_images_directory_raises(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(FileNotFoundError):
            strided_stack(tmp_path / "empty", stride=10)


class TestColumns:

    def test_both_kinds_of_motion_are_recorded(self):
        assert "jitter_px" in COLUMNS and "drift_px" in COLUMNS

    def test_stride_is_recorded_so_rows_are_comparable(self):
        assert "stride" in COLUMNS


class TestRegistrationFailures:
    """Phase correlation can lock onto a wrong peak and return hundreds of
    pixels on a field that never moves half a pixel. Three recordings showed
    max displacements of 260, 273 and 232 px against p95 values near 0.4.
    Such frames must be counted and located, not averaged into the motion
    figure H2 is plotted against.
    """

    @staticmethod
    def with_one_failure(n=300, bad_at=137, bad=(260.0, 20.0), seed=0):
        shifts = np.random.default_rng(seed).normal(0, 0.15, (n, 2))
        shifts[bad_at] = bad
        return shifts

    def test_outlier_is_counted(self):
        stats = summarise_motion(self.with_one_failure())
        assert stats["n_outliers"] == 1

    def test_outlier_is_located(self):
        stats = summarise_motion(self.with_one_failure(bad_at=42))
        assert stats["max_frame"] == 42

    def test_robust_statistics_are_unaffected(self):
        clean = np.random.default_rng(0).normal(0, 0.15, (300, 2))
        dirty = clean.copy()
        dirty[137] = [260.0, 20.0]

        before, after = summarise_motion(clean), summarise_motion(dirty)
        # Not exactly equal: replacing one sample moves which value sits at
        # the midpoint. The point is that a 260 px outlier shifts these by a
        # fraction of a percent rather than dominating them.
        assert after["median_px"] == pytest.approx(before["median_px"],
                                                   rel=0.01)
        assert after["p95_px"] == pytest.approx(before["p95_px"], rel=0.05)
        assert after["p99_px"] == pytest.approx(before["p99_px"], rel=0.1)
        assert after["max_px"] > 100 * before["max_px"]

    def test_max_still_reports_the_failure(self):
        """The outlier is flagged, not hidden."""
        stats = summarise_motion(self.with_one_failure())
        assert stats["max_px"] > 200

    def test_a_clean_recording_has_no_outliers(self):
        shifts = np.random.default_rng(1).normal(0, 0.15, (300, 2))
        assert summarise_motion(shifts)["n_outliers"] == 0

    def test_genuine_large_motion_is_not_flagged(self):
        """A recording that really moves has a high p95 too, so the ratio
        test does not fire on it."""
        shifts = np.random.default_rng(2).normal(0, 5.0, (300, 2))
        assert summarise_motion(shifts)["n_outliers"] == 0

    def test_steady_drift_is_not_flagged(self):
        assert summarise_motion(ramp(300, total=20.0))["n_outliers"] == 0

    def test_outlier_columns_are_recorded(self):
        assert "n_outliers" in COLUMNS and "max_frame" in COLUMNS
        assert "p99_px" in COLUMNS
