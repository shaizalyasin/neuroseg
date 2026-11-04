"""Tests for src/splits.py

Series number is not lab: 00.xx and 02.xx are both Svoboda, so a split on
series would put the same prep and optics on both sides.
"""

import pytest

from src.splits import (
    LAB_BY_SERIES,
    OFF_RATE_SERIES,
    lab_of,
    normalise_lab,
    series_name,
    split_by_lab,
    verify_lab_table,
)


class TestNormaliseLab:

    def test_strips_lab_suffix(self):
        assert normalise_lab("Svoboda Lab") == "svoboda"
        assert normalise_lab("Hausser Lab") == "hausser"

    def test_already_normal(self):
        assert normalise_lab("harvey") == "harvey"


class TestSeriesName:

    def test_strips_prefix(self):
        assert series_name("neurofinder.02.00") == "02.00"
        assert series_name("02.00") == "02.00"


class TestLabTable:

    def test_all_nineteen_series_present(self):
        assert len(LAB_BY_SERIES) == 19

    def test_svoboda_spans_two_series_numbers(self):
        """The reason splits cannot key on series number."""
        assert LAB_BY_SERIES["00.00"] == "svoboda"
        assert LAB_BY_SERIES["02.00"] == "svoboda"

    def test_four_labs(self):
        assert set(LAB_BY_SERIES.values()) == {
            "svoboda", "hausser", "losonczy", "harvey"}

    def test_table_agrees_with_info_json(self):
        """Passes vacuously where data is absent; real check on the cluster."""
        assert verify_lab_table() == {}

    def test_lab_of_accepts_both_forms(self):
        assert lab_of("02.00") == "svoboda"
        assert lab_of("neurofinder.02.00") == "svoboda"

    def test_unknown_series_raises(self):
        with pytest.raises(KeyError):
            lab_of("99.99")


class TestSplitByLab:

    def test_no_lab_appears_in_both_sides(self):
        splits = split_by_lab(list(LAB_BY_SERIES))
        train_labs = {lab_of(s) for s in splits["train"]}
        heldout_labs = {lab_of(s) for s in splits["heldout"]}
        assert train_labs.isdisjoint(heldout_labs)

    def test_svoboda_is_the_training_split(self):
        splits = split_by_lab(list(LAB_BY_SERIES))
        assert all(lab_of(s) == "svoboda" for s in splits["train"])
        assert "02.00" in splits["train"]
        assert "00.00" in splits["train"]

    def test_heldout_covers_the_other_three_labs(self):
        splits = split_by_lab(list(LAB_BY_SERIES))
        assert {lab_of(s) for s in splits["heldout"]} == {
            "hausser", "losonczy", "harvey"}

    def test_off_rate_series_excluded_by_default(self):
        """04.01 runs at 3 Hz against 7-8 Hz elsewhere."""
        splits = split_by_lab(list(LAB_BY_SERIES))
        assert "04.01" in splits["excluded"]
        assert "04.01" not in splits["train"] + splits["heldout"]

    def test_off_rate_can_be_included(self):
        splits = split_by_lab(list(LAB_BY_SERIES), exclude_off_rate=False)
        assert splits["excluded"] == []
        assert "04.01" in splits["heldout"]

    def test_every_series_accounted_for(self):
        splits = split_by_lab(list(LAB_BY_SERIES))
        total = splits["train"] + splits["heldout"] + splits["excluded"]
        assert sorted(total) == sorted(LAB_BY_SERIES)

    def test_off_rate_constant_is_not_empty(self):
        assert OFF_RATE_SERIES


class TestExclusions:
    """Two different reasons, deliberately not merged.

    03.00's measurement is broken, so its numbers are unusable. 04.01's
    measurement is sound and only its temporal regime differs, so its
    numbers are valid but not poolable. Collapsing the two into one
    "excluded" list would lose that distinction.
    """

    def test_saturated_series_is_the_dense_one(self):
        from src.splits import SATURATED_METRIC_SERIES
        assert SATURATED_METRIC_SERIES == ("03.00",)

    def test_off_rate_series_is_separate_from_saturated(self):
        from src.splits import OFF_RATE_SERIES, SATURATED_METRIC_SERIES
        assert not set(OFF_RATE_SERIES) & set(SATURATED_METRIC_SERIES)

    def test_reason_names_the_metric_failure(self):
        from src.splits import exclusion_reason
        reason = exclusion_reason("03.00")
        assert "centroid" in reason and "0.164" in reason

    def test_reason_names_the_rate_difference(self):
        from src.splits import exclusion_reason
        assert "Hz" in exclusion_reason("04.01")

    def test_included_series_have_no_reason(self):
        from src.splits import exclusion_reason
        assert exclusion_reason("02.00") == ""

    def test_reason_accepts_the_prefixed_name(self):
        from src.splits import exclusion_reason
        assert exclusion_reason("neurofinder.03.00")


class TestAnalysisExcludesByDefault:

    def test_default_exclude_matches_the_saturated_list(self):
        """The reported result must not depend on remembering a flag."""
        import sys

        from scripts.analyse_hypotheses import parse_args
        from src.splits import SATURATED_METRIC_SERIES

        argv = sys.argv
        sys.argv = ["analyse_hypotheses.py"]
        try:
            args = parse_args()
        finally:
            sys.argv = argv
        assert args.exclude == list(SATURATED_METRIC_SERIES)
        assert args.include_all is False

    def test_include_all_is_available_for_inspection(self):
        import sys

        from scripts.analyse_hypotheses import parse_args

        argv = sys.argv
        sys.argv = ["analyse_hypotheses.py", "--include-all"]
        try:
            assert parse_args().include_all is True
        finally:
            sys.argv = argv
