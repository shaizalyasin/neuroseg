"""Tests for H3's mechanism test and the loaders it needs.

The loaders carry most of the risk. Per-neuron tables are named after the run
group, not the series or the projection, and the ordinary loader keeps only
the newest table per series -- so a mean/max pair silently becomes whichever
ran last. A wrong pairing here would not fail, it would answer the hypothesis
with two unrelated runs, which is the error class that has already cost this
project two results.
"""

import numpy as np
import pytest

from scripts.check_projection import (runs_by_projection, slope_for,
                                      tables_by_projection)
from scripts.check_visibility import standardised
from src.splits import (ANATOMICAL_LABEL_SERIES, label_protocol,
                        series_name)

HEADER = "n_events,peak_dff,area_px,noise_sigma,detected_cellpose,detected_correlation\n"


def record(uid, method, series, projection="", timestamp="2026-11-18T00:00:00"):
    return {"uid": f"{uid}-{method}", "method": method, "dataset": series,
            "projection": projection, "timestamp": timestamp}


def write_table(directory, group, n=40, detected_from=10):
    """A table whose activity rises with the row index."""
    lines = [HEADER]
    for i in range(n):
        found = "True" if i >= detected_from else "False"
        lines.append(f"{i},{i * 0.1},{50 + i},{0.5},{found},{found}\n")
    path = directory / f"neurons_{group}.csv"
    path.write_text("".join(lines))
    return path


class TestLabelProtocol:

    def test_all_twelve_zero_series_are_anatomical(self):
        assert len(ANATOMICAL_LABEL_SERIES) == 12
        for series in ANATOMICAL_LABEL_SERIES:
            assert label_protocol(series) == "anatomical"

    @pytest.mark.parametrize("series", ["01.00", "02.00", "03.00", "04.01"])
    def test_everything_else_is_hand_drawn(self, series):
        assert label_protocol(series) == "hand_drawn"

    def test_03_00_follows_the_documentation_not_our_measurement(self):
        """It has the highest silent fraction of all 19 (0.370), which looks
        anatomical. The benchmark documents it as hand drawn, and that is
        what the grouping has to report or the group stops meaning one
        thing."""
        assert label_protocol("03.00") == "hand_drawn"

    def test_accepts_a_full_series_directory_name(self):
        assert label_protocol("neurofinder.00.05") == "anatomical"
        assert series_name("neurofinder.00.05") == "00.05"


class TestRunsByProjection:

    def test_projection_comes_from_the_cellpose_record(self):
        """The correlation record leaves the column empty, so taking it from
        whichever record happens to be last would lose it."""
        records = [record("run1", "correlation", "02.00", ""),
                   record("run1", "cellpose", "02.00", "max")]
        assert runs_by_projection(records)["run1"]["projection"] == "max"

    def test_order_does_not_matter(self):
        forward = [record("r", "cellpose", "02.00", "mean"),
                   record("r", "correlation", "02.00", "")]
        assert runs_by_projection(forward)["r"]["projection"] == "mean"
        assert runs_by_projection(forward[::-1])["r"]["projection"] == "mean"

    def test_group_strips_only_the_method_suffix(self):
        records = [record("20261118T1200-j1-t3", "cellpose", "00.04", "max")]
        index = runs_by_projection(records)
        assert "20261118T1200-j1-t3" in index

    def test_records_without_a_series_are_skipped(self):
        assert runs_by_projection([{"uid": "x-cellpose",
                                    "method": "cellpose"}]) == {}

    def test_timestamp_is_the_latest_in_the_group(self):
        records = [record("r", "cellpose", "02.00", "max", "2026-01-01"),
                   record("r", "correlation", "02.00", "", "2026-06-01")]
        assert runs_by_projection(records)["r"]["timestamp"] == "2026-06-01"


class TestTablesByProjection:

    def test_pair_survives_the_loader(self, tmp_path):
        """The whole point: the ordinary loader would keep only one of
        these, because it deduplicates by series alone."""
        records = [record("a", "cellpose", "02.00", "mean"),
                   record("b", "cellpose", "02.00", "max")]
        write_table(tmp_path, "a")
        write_table(tmp_path, "b")
        tables = tables_by_projection(records, tmp_path, set())
        assert set(tables) == {("02.00", "mean"), ("02.00", "max")}

    def test_newest_wins_within_one_projection(self, tmp_path):
        records = [record("old", "cellpose", "02.00", "mean", "2026-01-01"),
                   record("new", "cellpose", "02.00", "mean", "2026-09-01")]
        write_table(tmp_path, "old", n=30)
        write_table(tmp_path, "new", n=50)
        tables = tables_by_projection(records, tmp_path, set())
        assert len(tables) == 1
        assert len(tables[("02.00", "mean")]) == 50

    def test_excluded_series_is_dropped(self, tmp_path):
        records = [record("a", "cellpose", "03.00", "mean")]
        write_table(tmp_path, "a")
        assert tables_by_projection(records, tmp_path, {"03.00"}) == {}

    def test_run_without_a_projection_is_ignored(self, tmp_path):
        """A correlation-only run logs no projection and has no Cellpose
        detections to compare."""
        records = [record("a", "correlation", "02.00", "")]
        write_table(tmp_path, "a")
        assert tables_by_projection(records, tmp_path, set()) == {}

    def test_table_with_no_logged_run_is_ignored(self, tmp_path):
        write_table(tmp_path, "orphan")
        assert tables_by_projection([], tmp_path, set()) == {}

    def test_series_are_not_merged(self, tmp_path):
        records = [record("a", "cellpose", "02.00", "mean"),
                   record("b", "cellpose", "00.04", "mean")]
        write_table(tmp_path, "a")
        write_table(tmp_path, "b")
        tables = tables_by_projection(records, tmp_path, set())
        assert set(tables) == {("02.00", "mean"), ("00.04", "mean")}


class TestSlopeFor:

    def test_rising_detection_gives_a_positive_slope(self, tmp_path):
        path = write_table(tmp_path, "a", n=60, detected_from=30)
        import csv
        rows = list(csv.DictReader(path.open(newline="")))
        assert slope_for(rows, "n_events", "cellpose") > 0

    def test_all_detected_is_not_identifiable(self, tmp_path):
        """Returning 0.0 would read as an unbiased detector."""
        path = write_table(tmp_path, "a", n=20, detected_from=0)
        import csv
        rows = list(csv.DictReader(path.open(newline="")))
        assert np.isnan(slope_for(rows, "n_events", "cellpose"))

    def test_none_detected_is_not_identifiable(self, tmp_path):
        path = write_table(tmp_path, "a", n=20, detected_from=99)
        import csv
        rows = list(csv.DictReader(path.open(newline="")))
        assert np.isnan(slope_for(rows, "n_events", "cellpose"))


class TestStandardised:
    """The step whose absence let the pooled version of the old test go
    wrong: a raw probability map's scale differs from image to image."""

    def test_zero_mean_unit_spread(self):
        out = standardised([1.0, 2.0, 3.0, 4.0])
        assert out.mean() == pytest.approx(0.0, abs=1e-12)
        assert out.std() == pytest.approx(1.0)

    def test_rescaling_the_input_changes_nothing(self):
        plain = standardised([0.1, 0.2, 0.3, 0.4])
        shifted = standardised([10.1, 10.2, 10.3, 10.4])
        scaled = standardised([1.0, 2.0, 3.0, 4.0])
        assert np.allclose(plain, shifted)
        assert np.allclose(plain, scaled)

    def test_constant_input_is_refused_not_divided_by_zero(self):
        assert standardised([2.0, 2.0, 2.0]) is None

    def test_order_is_preserved(self):
        out = standardised([5.0, 1.0, 3.0])
        assert out[0] > out[2] > out[1]


class TestTheMeanHalfComesFromTheRightExperiment:
    """H3 spans two experiments: the max-projection runs are logged under
    h3, and the mean-projection half comes from h1. H2a and H2b also log a
    mean projection, on the same recordings, later -- so the newest table
    for (series, mean) is a deliberately altered movie unless the records
    are filtered before the index is built.

    Getting this wrong compares a max projection against a denoised movie
    and calls the difference a projection effect.
    """

    @staticmethod
    def run(series, method, projection, hypothesis, timestamp):
        return {"uid": f"{timestamp}-{method}", "dataset": series,
                "method": method, "projection": projection,
                "hypothesis": hypothesis, "timestamp": timestamp}

    def records(self):
        return [
            self.run("00.00", "cellpose", "mean", "h1", "2026-11-01T10:00"),
            self.run("00.00", "cellpose", "max", "h3", "2026-11-05T10:00"),
            self.run("00.00", "cellpose", "mean", "h2a", "2026-11-25T10:00"),
        ]

    def test_filtering_keeps_the_h1_mean_run(self):
        kept = [r for r in self.records()
                if r["hypothesis"] in {"h1", "h3"}]
        index = runs_by_projection(kept)
        means = [e for e in index.values() if e["projection"] == "mean"]
        assert len(means) == 1
        assert means[0]["timestamp"] == "2026-11-01T10:00"

    def test_without_filtering_a_later_experiment_adds_a_second_mean(self):
        index = runs_by_projection(self.records())
        means = [e for e in index.values() if e["projection"] == "mean"]
        assert len(means) == 2

    def test_both_projections_survive_the_filter(self):
        kept = [r for r in self.records()
                if r["hypothesis"] in {"h1", "h3"}]
        found = {e["projection"] for e in runs_by_projection(kept).values()}
        assert found == {"mean", "max"}
