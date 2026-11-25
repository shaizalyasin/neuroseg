"""Tests for the division-of-labour reading of H1.

The quantity here is a ratio, and a ratio has two ways to lie. A tiny
denominator turns noise into a large effect, and a missing numerator reads
as a detector that found nothing rather than a recording the question could
not be asked on. Both would show up as a confident number with no warning,
so these check that such a recording leaves the comparison instead of
contributing to it.

The other thing worth protecting is the pairing. The claim is that one
detector keeps less of its score than the other on the same recording, so a
recording contributing to one side and not the other is not evidence, and
the log holds runs from three other hypotheses on these same recordings.
"""

import math
import sys

import numpy as np
import pytest

from src.splits import SATURATED_METRIC_SERIES
from scripts.analyse_division import (LENIENT, MIN_LENIENT, PIXEL_RATES,
                                      STRICT, paired, parse_args,
                                      retention, sign_test, tables)


def run(series, method, hypothesis="h1", timestamp="2026-11-20T10:00",
        **metrics):
    record = {"dataset": series, "method": method, "hypothesis": hypothesis,
              "timestamp": timestamp, "uid": f"{series}-{method}-{timestamp}"}
    record.update({key: str(value) for key, value in metrics.items()})
    return record


def both_criteria(series, method, lenient, strict, **kwargs):
    return run(series, method, **{LENIENT: lenient, STRICT[0]: strict},
               **kwargs)


class TestRetention:

    def test_the_ratio_is_strict_over_lenient(self):
        records = [both_criteria("00.00", "correlation", 0.40, 0.18)]
        by_metric = tables(records, "h1", set())
        assert retention(by_metric, STRICT[0], "correlation") == \
            pytest.approx({"00.00": 0.45})

    def test_a_tiny_lenient_score_drops_the_recording(self):
        """Below MIN_LENIENT the denominator is too small for the ratio to
        mean anything, and dividing by it manufactures an effect. 0.02/0.01
        is 50% retention and says nothing about either detector."""
        records = [both_criteria("00.00", "correlation", 0.02, 0.01)]
        by_metric = tables(records, "h1", set())
        assert retention(by_metric, STRICT[0], "correlation") == {}

    def test_the_boundary_is_included(self):
        records = [both_criteria("00.00", "correlation", MIN_LENIENT, 0.01)]
        by_metric = tables(records, "h1", set())
        assert "00.00" in retention(by_metric, STRICT[0], "correlation")

    def test_a_missing_strict_score_drops_the_recording(self):
        """Absent is not zero. A run that logged no IoU score is a run the
        question was not answered on; scoring it zero would say the detector
        delineated nothing."""
        records = [run("00.00", "correlation", **{LENIENT: 0.40})]
        by_metric = tables(records, "h1", set())
        assert retention(by_metric, STRICT[0], "correlation") == {}

    def test_one_method_missing_does_not_affect_the_other(self):
        records = [both_criteria("00.00", "correlation", 0.40, 0.18),
                   run("00.00", "cellpose", **{LENIENT: 0.70})]
        by_metric = tables(records, "h1", set())
        assert list(retention(by_metric, STRICT[0], "correlation")) == \
            ["00.00"]
        assert retention(by_metric, STRICT[0], "cellpose") == {}


class TestTables:
    """02.00 carries runs from the motion sweep and the denoising arm as
    well, with the same methods and the same recording."""

    def test_another_hypothesis_is_excluded(self):
        records = [both_criteria("02.00", "correlation", 0.40, 0.18),
                   both_criteria("02.00", "correlation", 0.99, 0.99,
                                 hypothesis="h2b")]
        by_metric = tables(records, "h1", set())
        assert by_metric[LENIENT]["02.00"]["correlation"] == 0.40

    def test_excluded_series_are_dropped(self):
        records = [both_criteria("03.00", "correlation", 0.40, 0.18)]
        assert tables(records, "h1", {"03.00"})[LENIENT] == {}

    def test_a_rerun_replaces_the_earlier_run(self):
        records = [both_criteria("00.00", "correlation", 0.10, 0.05,
                                 timestamp="2026-11-20T09:00"),
                   both_criteria("00.00", "correlation", 0.40, 0.18,
                                 timestamp="2026-11-20T11:00")]
        by_metric = tables(records, "h1", set())
        assert by_metric[LENIENT]["00.00"]["correlation"] == 0.40

    def test_every_reported_metric_gets_a_table(self):
        by_metric = tables([], "h1", set())
        for metric in (LENIENT,) + STRICT + PIXEL_RATES:
            assert metric in by_metric


class TestPaired:

    def test_only_shared_recordings_contribute(self):
        shared, diffs = paired({"a": 1.0, "b": 2.0}, {"a": 0.5, "c": 9.0})
        assert shared == ["a"]
        assert diffs == [0.5]

    def test_order_is_by_series(self):
        shared, _ = paired({"b": 1.0, "a": 1.0}, {"b": 0.0, "a": 0.0})
        assert shared == ["a", "b"]

    def test_no_overlap_gives_nothing_rather_than_zero(self):
        assert paired({"a": 1.0}, {"b": 1.0}) == ([], [])


class TestSignTest:
    """Reported beside every interval because a mean says how big an effect
    is and this says how consistent it is. Three recordings carrying an
    effect and eighteen sharing it can produce the same mean."""

    def test_unanimous_eighteen(self):
        negative, n, p = sign_test([-1.0] * 18)
        assert (negative, n) == (18, 18)
        assert p == pytest.approx(2.0 / 2 ** 18)

    def test_it_is_two_sided(self):
        assert sign_test([-1.0] * 18)[2] == \
            pytest.approx(sign_test([1.0] * 18)[2])

    def test_ties_are_dropped_from_the_count(self):
        """A recording where the two detectors retain exactly the same share
        is evidence for neither direction. Counting it would dilute the
        test; counting it as agreement would invent support."""
        negative, n, _ = sign_test([-1.0, -1.0, 0.0, 0.0, 1.0])
        assert (negative, n) == (2, 3)

    def test_an_even_split_is_not_significant(self):
        assert sign_test([-1.0] * 9 + [1.0] * 9)[2] == pytest.approx(1.0)

    def test_all_ties_report_no_test(self):
        negative, n, p = sign_test([0.0, 0.0])
        assert (negative, n) == (0, 0)
        assert math.isnan(p)

    def test_non_finite_values_are_dropped(self):
        negative, n, _ = sign_test([-1.0, np.nan, -1.0])
        assert (negative, n) == (2, 2)


class TestDefaults:
    """Both halves of H1 have to be read off the same recordings, or the
    report quotes two results computed on different sets.

    03.00 matters more here than anywhere else. It is excluded *because*
    centroid matching saturates at its neuron density -- centroid F1 0.923
    against IoU-50 F1 0.164 -- and that ratio is the quantity this script
    reports. Pooling it lets the one recording whose lenient score is known
    to be meaningless set the scale of the effect.
    """

    def test_the_saturated_series_is_excluded_by_default(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["analyse_division.py"])
        assert set(parse_args().exclude) == set(SATURATED_METRIC_SERIES)

    def test_include_all_overrides_it(self, monkeypatch):
        monkeypatch.setattr(sys, "argv",
                            ["analyse_division.py", "--include-all"])
        assert parse_args().include_all is True
