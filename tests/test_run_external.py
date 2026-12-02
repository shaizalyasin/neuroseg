"""Tests for scripts/run_external.py

The external recording is the only evidence in this project that the
findings survive outside Neurofinder, so its summary numbers have to mean
what they say. The pipeline stages are not retested here -- they are the
same functions the Neurofinder runs use -- only the reporting this script
adds on top.
"""
import numpy as np
import pytest

from scripts.run_external import (ALIGNMENT_GAIN, ALIGNMENT_TOLERANCE_PX,
                                  SHORT_RECORDING_FRAMES, agreement,
                                  corr_threshold_from, describe_regions,
                                  format_snr, label_alignment,
                                  SNR_IMPLAUSIBLE, trace_quality,
                                  warn_if_misaligned)


def block(top, left, size):
    """A square region as filled (y, x) pixels."""
    rows, cols = np.mgrid[top:top + size, left:left + size]
    return np.column_stack([rows.ravel(), cols.ravel()]).astype(np.int32)


class TestDescribeRegions:

    def test_counts_and_sizes(self):
        found = describe_regions([block(0, 0, 2), block(10, 10, 4)])
        assert found["n"] == 2
        assert found["min_area"] == 4 and found["max_area"] == 16
        assert found["median_area"] == 10

    def test_no_regions_is_not_an_error(self):
        """A detector finding nothing is a result to report, not a crash."""
        found = describe_regions([])
        assert found["n"] == 0
        assert np.isnan(found["median_area"])


class TestAgreement:
    """Without labels, the only cross-check is whether two detectors
    reading independent evidence land on the same cells."""

    SHAPE = (64, 64)

    def test_identical_detections_agree_completely(self):
        regions = [block(5, 5, 4), block(30, 30, 4)]
        found = agreement(regions, list(regions), self.SHAPE)
        assert found["f1"] == pytest.approx(1.0)
        assert found["a_also_in_b"] == pytest.approx(1.0)
        assert found["b_also_in_a"] == pytest.approx(1.0)

    def test_disjoint_detections_agree_on_nothing(self):
        found = agreement([block(0, 0, 4)], [block(50, 50, 4)], self.SHAPE)
        assert found["f1"] == pytest.approx(0.0)

    def test_the_two_directions_are_reported_separately(self):
        """One detector finding twice as much is not symmetric, and
        reporting a single number would hide which one over-detects."""
        shared = block(5, 5, 4)
        found = agreement([shared], [shared, block(40, 40, 4)], self.SHAPE)
        assert found["a_also_in_b"] == pytest.approx(1.0)
        assert found["b_also_in_a"] == pytest.approx(0.5)

    def test_an_empty_side_gives_nan_not_zero(self):
        """Absent is not disagreement: a detector that did not run says
        nothing about the other."""
        assert np.isnan(agreement([], [block(0, 0, 4)], self.SHAPE)["f1"])
        assert np.isnan(agreement([block(0, 0, 4)], [], self.SHAPE)["f1"])


class TestCorrThresholdFrom:

    def test_otsu_defers_to_the_segmenter(self):
        assert corr_threshold_from("otsu", np.zeros((4, 4))) is None

    def test_a_quantile_reads_the_map(self):
        corr_map = np.linspace(0, 1, 100).reshape(10, 10)
        assert corr_threshold_from("q90", corr_map) == pytest.approx(
            np.percentile(corr_map, 90))

    def test_a_bare_number_is_used_as_given(self):
        assert corr_threshold_from("0.25", np.zeros((4, 4))) == 0.25


class TestTraceQuality:

    def test_no_labels_gives_no_numbers(self):
        """Reported as absent rather than as zero SNR, which would read as
        a detector that found noise."""
        stack = np.random.default_rng(0).normal(10, 1, (20, 8, 8))
        assert trace_quality(stack, None, 1.0, 4.0) == {}
        assert trace_quality(stack, np.zeros((8, 8), int), 1.0, 4.0) == {}

    def test_a_real_region_yields_a_summary(self):
        rng = np.random.default_rng(0)
        stack = rng.normal(10, 0.1, (60, 8, 8))
        stack[20:30, 2:5, 2:5] += 5.0          # one clear event
        labels = np.zeros((8, 8), dtype=int)
        labels[2:5, 2:5] = 1
        found = trace_quality(stack, labels, 1.0, 4.0)
        assert found
        assert np.isfinite(list(found.values())).any()


class TestShortRecordingGuard:

    def test_the_threshold_is_well_below_neurofinder(self):
        """The guard exists to stop a short recording's weak temporal
        score being read as a failure to generalise. Neurofinder runs at
        roughly 3000 frames."""
        assert 100 <= SHORT_RECORDING_FRAMES <= 1000


class TestLabelAlignment:
    """A dataset often ships several processed copies of one field, and the
    labels belong to exactly one. Scoring against the wrong copy returns
    almost zero, which reads as a detector that does not generalise -- the
    failure this guard exists to make loud."""

    @staticmethod
    def field(regions, shift=(0, 0), size=96):
        """A projection whose bright spots sit under `regions`, shifted."""
        image = np.full((size, size), 1.0)
        for region in regions:
            rows = region[:, 0] + shift[0]
            cols = region[:, 1] + shift[1]
            inside = ((rows >= 0) & (rows < size)
                      & (cols >= 0) & (cols < size))
            image[rows[inside], cols[inside]] = 10.0
        return image

    def test_matched_labels_report_no_offset(self):
        regions = [block(20, 20, 6), block(50, 60, 6)]
        dy, dx, gain = label_alignment(self.field(regions), regions)
        assert (dy, dx) == (0, 0)
        assert gain == pytest.approx(1.0)

    def test_a_displaced_field_is_found_and_measured(self):
        regions = [block(20, 20, 6), block(50, 60, 6)]
        image = self.field(regions, shift=(-8, -4))
        dy, dx, gain = label_alignment(image, regions)
        assert (dy, dx) == (-8, -4)
        assert gain > 1.05

    def test_the_warning_fires_only_when_displaced(self, capsys):
        regions = [block(20, 20, 6), block(50, 60, 6)]
        assert warn_if_misaligned(self.field(regions), regions) is True
        assert "WARNING" not in capsys.readouterr().out

        assert warn_if_misaligned(self.field(regions, (-8, -4)),
                                  regions) is False
        printed = capsys.readouterr().out
        assert "WARNING" in printed and "differently registered" in printed

    def test_no_labels_is_not_a_misalignment(self):
        assert label_alignment(np.ones((32, 32)), []) == (0, 0, 1.0)

    def test_a_featureless_field_reports_no_offset(self):
        """Uniform brightness gives no shift any better than another, so
        the guard must stay quiet rather than pick one at random."""
        regions = [block(10, 10, 4)]
        _, _, gain = label_alignment(np.ones((48, 48)), regions)
        assert gain == pytest.approx(1.0)


class TestAgainstTheRealRecordings:
    """The guard is only worth having if it fires on the case that caused
    it. Skipped where the data is absent."""

    BASE = ("data/mendeley_data/mendeley_data_NLS/ExampleData/"
            "Fish1_Right_Analyzed")

    def load(self, filename):
        import tifffile
        from pathlib import Path
        from src.imagej_roi import read_roi_folder
        root = Path(__file__).resolve().parent.parent / self.BASE
        if not (root / filename).is_file():
            pytest.skip("external recording not present")
        movie = tifffile.imread(root / filename).astype(float)
        truth = read_roi_folder(root / "Cell_ROIs", shape=movie.shape[1:])
        return movie.mean(0), truth

    def test_the_labelled_copy_is_reported_aligned(self):
        projection, truth = self.load("stk_0001_Runs_REGISTERED.tif")
        dy, dx, _ = label_alignment(projection, truth)
        assert (dy, dx) == (0, 0)

    def test_the_other_copy_is_caught(self):
        """8.9 px off, which takes F1 from 1.0 to 0.005 because
        neighbouring cells here are 16.7 px apart."""
        projection, truth = self.load("stk_0001_Untitled_REGISTERED.tif")
        dy, dx, gain = label_alignment(projection, truth)
        assert np.hypot(dy, dx) > ALIGNMENT_TOLERANCE_PX
        assert gain > ALIGNMENT_GAIN


class TestFormatSnr:
    """A collapsed dF/F baseline produces SNR around 1e32. Printed as a
    number it reads as an extraordinarily good result; it means the
    opposite."""

    def test_an_ordinary_value_is_printed(self):
        assert format_snr(8.29) == ("8.29", False)

    def test_an_absent_value_is_a_dash_not_a_zero(self):
        assert format_snr("") == ("-", False)
        assert format_snr(float("nan")) == ("-", False)

    def test_an_exploded_value_is_named_not_printed(self):
        shown, collapsed = format_snr(1.7e32)
        assert shown == "collapsed" and collapsed is True

    def test_the_threshold_is_far_above_any_real_neuron(self):
        assert format_snr(50.0)[1] is False
        assert SNR_IMPLAUSIBLE >= 100
