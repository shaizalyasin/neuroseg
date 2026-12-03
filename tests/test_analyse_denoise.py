"""Tests for H2a's paired reading of the denoising arm.

The thing most worth protecting here is the pairing. Both arms run the same
recording through the same pipeline and differ in one logged field, so
anything that lets one arm's number stand in for the other's produces a
comparison of a run with itself, which reads as "denoising changes
nothing" and looks exactly like a result. H3 already lost a pair silently
once, when two arrays touched 02.00 and the newest-table rule handed one
job's table to the other, so these check that a half-logged, mismatched or
missing arm is refused rather than absorbed.
"""

import numpy as np
import pytest

from scripts.analyse_denoise import (ARMS, CONTROL_METHOD, METHODS,
                                     TEST_METHOD, arm_of, paired, rescued,
                                     report_difference, report_scores,
                                     runs_by_arm, scores_by_arm,
                                     tables_by_arm)


def run(method, f1, series="00.00", arm="raw", hypothesis="h2a",
        timestamp="2026-11-20T10:00", uid=None):
    record = {"uid": uid or f"{series}-{arm}-{method}", "method": method,
              "dataset": series, "hypothesis": hypothesis,
              "timestamp": timestamp, "f1_centroid": f1,
              "perturbation": "none", "movie_source": ""}
    if arm == "denoised":
        record["perturbation"] = "movie"
        record["movie_source"] = f"/work/denoise/denoised_{series}.tif"
    return record


def both_methods(series, arm, correlation, cellpose, **kwargs):
    return [run(TEST_METHOD, correlation, series, arm, **kwargs),
            run(CONTROL_METHOD, cellpose, series, arm, **kwargs)]


def complete(series="00.00"):
    return (both_methods(series, "raw", 0.60, 0.70)
            + both_methods(series, "denoised", 0.68, 0.71))


class TestArmOf:
    """One logged field separates the arms, and it is the manipulation."""

    def test_a_clean_run_is_the_raw_arm(self):
        assert arm_of({"perturbation": "none"}) == "raw"

    def test_a_missing_perturbation_field_is_the_raw_arm(self):
        assert arm_of({}) == "raw"

    def test_a_swapped_movie_is_the_denoised_arm(self):
        assert arm_of({"perturbation": "movie",
                       "movie_source": "/work/denoised_00.00.tif"}) \
            == "denoised"

    def test_motion_is_neither_arm(self):
        """The motion sweep is a different manipulation on the same
        recordings. Folding it into the raw arm would compare a denoised run
        against a deliberately degraded one and call the difference
        denoising."""
        assert arm_of({"perturbation": "motion", "motion_kind": "drift"}) \
            is None

    def test_a_movie_swap_with_no_source_is_neither(self):
        """Nothing should log that, so if something does, it is a bug rather
        than an arm, and absorbing it would hide the bug."""
        assert arm_of({"perturbation": "movie", "movie_source": ""}) is None

    def test_a_denoised_run_that_also_had_motion_is_neither(self):
        assert arm_of({"perturbation": "movie+motion",
                       "movie_source": "/work/denoised_00.00.tif"}) is None


class TestScoresByArm:

    def test_both_arms_are_collected(self):
        scores = scores_by_arm(complete(), "h2a", "f1_centroid")
        assert set(scores["00.00"]) == set(ARMS)
        assert scores["00.00"]["raw"][TEST_METHOD] == 0.60
        assert scores["00.00"]["denoised"][TEST_METHOD] == 0.68

    def test_another_hypothesis_is_excluded(self):
        """02.00 carries runs from the motion sweep and the projection sweep
        as well, and those are the same recording with the same methods."""
        records = complete("02.00") + both_methods(
            "02.00", "raw", 0.99, 0.99, hypothesis="h2b")
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert scores["02.00"]["raw"][TEST_METHOD] == 0.60

    def test_a_rerun_replaces_the_earlier_run_of_its_arm(self):
        records = (both_methods("00.00", "raw", 0.10, 0.20,
                                timestamp="2026-11-20T09:00")
                   + both_methods("00.00", "raw", 0.60, 0.70,
                                  timestamp="2026-11-20T11:00"))
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert scores["00.00"]["raw"][TEST_METHOD] == 0.60

    def test_a_rerun_does_not_replace_the_other_arm(self):
        """The two arms are logged minutes apart by one array, so a newest
        rule that ignored the arm would overwrite one with the other."""
        records = (both_methods("00.00", "raw", 0.60, 0.70,
                                timestamp="2026-11-20T10:00")
                   + both_methods("00.00", "denoised", 0.68, 0.71,
                                  timestamp="2026-11-20T10:30"))
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert scores["00.00"]["raw"][TEST_METHOD] == 0.60
        assert scores["00.00"]["denoised"][TEST_METHOD] == 0.68

    def test_fused_conditions_are_ignored(self):
        records = complete() + [run("fusion_channels", 0.75)]
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert set(scores["00.00"]["raw"]) == set(METHODS)

    def test_a_non_numeric_score_is_skipped(self):
        records = both_methods("00.00", "raw", "", 0.70)
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert TEST_METHOD not in scores["00.00"]["raw"]


class TestPaired:
    """A recording missing half a pair has to leave the comparison, not
    contribute the half it has."""

    def test_a_complete_recording_is_kept(self):
        scores = scores_by_arm(complete(), "h2a", "f1_centroid")
        assert paired(scores, set()) == ["00.00"]

    def test_a_missing_arm_drops_the_recording(self):
        scores = scores_by_arm(both_methods("00.00", "raw", 0.6, 0.7),
                               "h2a", "f1_centroid")
        assert paired(scores, set()) == []

    def test_a_missing_method_in_one_arm_drops_the_recording(self):
        records = (both_methods("00.00", "raw", 0.60, 0.70)
                   + [run(TEST_METHOD, 0.68, arm="denoised")])
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert paired(scores, set()) == []

    def test_excluded_series_are_dropped(self):
        scores = scores_by_arm(complete("03.00"), "h2a", "f1_centroid")
        assert paired(scores, {"03.00"}) == []

    def test_order_is_by_series(self):
        records = complete("04.00") + complete("00.00") + complete("01.01")
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        assert paired(scores, set()) == ["00.00", "01.01", "04.00"]


class TestRunsByArm:
    """The per-neuron tables are named after the run group, so the arm has to
    be recoverable from the log or the two arms' tables cannot be told
    apart."""

    def test_each_group_gets_its_arm(self):
        index = runs_by_arm(complete(), "h2a")
        arms = sorted(entry["arm"] for entry in index.values())
        assert arms == ["denoised", "raw"]

    def test_the_arm_comes_from_one_method_not_either(self):
        """If a run logged cellpose but died before correlation, the group is
        half there. Taking the arm from whichever record appeared would make
        such a run look complete."""
        index = runs_by_arm([run(TEST_METHOD, 0.68, arm="denoised")], "h2a")
        entry = next(iter(index.values()))
        assert entry["arm"] is None

    def test_other_hypotheses_leave_no_groups(self):
        assert runs_by_arm(both_methods("02.00", "raw", 0.6, 0.7,
                                        hypothesis="h2b"), "h2a") == {}


class TestTablesByArm:

    @staticmethod
    def table(path, detected):
        import csv as csv_module
        with open(path, "w", newline="") as handle:
            writer = csv_module.DictWriter(
                handle, fieldnames=["n_events",
                                    f"detected_{TEST_METHOD}",
                                    f"detected_{CONTROL_METHOD}"])
            writer.writeheader()
            for events, found in detected:
                writer.writerow({"n_events": events,
                                 f"detected_{TEST_METHOD}": found,
                                 f"detected_{CONTROL_METHOD}": True})

    def test_both_arms_tables_survive(self, tmp_path):
        records = complete()
        for arm in ARMS:
            self.table(tmp_path / f"neurons_00.00-{arm}.csv",
                       [(3, True), (1, False)])
        tables = tables_by_arm(records, tmp_path, "h2a", set())
        assert set(tables) == {("00.00", "raw"), ("00.00", "denoised")}

    def test_a_table_with_no_logged_group_is_ignored(self, tmp_path):
        self.table(tmp_path / "neurons_something-else.csv", [(3, True)])
        assert tables_by_arm(complete(), tmp_path, "h2a", set()) == {}

    def test_excluded_series_are_dropped(self, tmp_path):
        records = complete("03.00")
        for arm in ARMS:
            self.table(tmp_path / f"neurons_03.00-{arm}.csv", [(3, True)])
        assert tables_by_arm(records, tmp_path, "h2a", {"03.00"}) == {}


class TestRescued:
    """Which neurons the gain came from. A restored time series should help
    most where the signal was weakest, so the activity of the newly found
    neurons is the part worth reading, not just how many."""

    @staticmethod
    def rows(activity, detected):
        return [{"n_events": a, f"detected_{TEST_METHOD}": d}
                for a, d in zip(activity, detected, strict=True)]

    def test_newly_found_neurons_are_separated_from_the_rest(self):
        raw = self.rows([5, 1, 9, 2], [True, False, True, False])
        denoised = self.rows([5, 1, 9, 2], [True, True, False, False])
        outcome = rescued(raw, denoised, TEST_METHOD, "n_events")
        assert outcome["gained"].tolist() == [1.0]
        assert outcome["lost"].tolist() == [9.0]
        assert outcome["still_missed"].tolist() == [2.0]
        assert outcome["n"] == 4

    def test_mismatched_neuron_counts_are_refused(self):
        """The two arms describe the same labelled regions, so different
        lengths mean the tables are not the pair they look like. Zipping
        them would compare neuron i with neuron j."""
        raw = self.rows([5, 1, 9], [True, False, True])
        denoised = self.rows([5, 1], [True, True])
        assert rescued(raw, denoised, TEST_METHOD, "n_events") is None

    def test_no_change_gives_empty_sets_not_an_error(self):
        rows = self.rows([5, 1], [True, False])
        outcome = rescued(rows, rows, TEST_METHOD, "n_events")
        assert outcome["gained"].size == 0
        assert outcome["lost"].size == 0
        assert outcome["still_missed"].tolist() == [1.0]


class TestTheQuantityIsADifferenceOfGains:
    """Both detectors read the same movie, so anything that improves the
    movie helps both. A shared gain is a fact about the recording, not about
    where either detector's evidence comes from, and reporting it as support
    for H2a would be reporting the confound."""

    def test_a_shared_gain_leaves_no_difference(self):
        records = (both_methods("00.00", "raw", 0.60, 0.70)
                   + both_methods("00.00", "denoised", 0.70, 0.80))
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        entry = scores["00.00"]
        test_gain = (entry["denoised"][TEST_METHOD]
                     - entry["raw"][TEST_METHOD])
        control_gain = (entry["denoised"][CONTROL_METHOD]
                        - entry["raw"][CONTROL_METHOD])
        assert test_gain == pytest.approx(0.10)
        assert test_gain - control_gain == pytest.approx(0.0)

    def test_the_predicted_pattern_leaves_a_positive_difference(self):
        records = (both_methods("00.00", "raw", 0.60, 0.70)
                   + both_methods("00.00", "denoised", 0.70, 0.70))
        scores = scores_by_arm(records, "h2a", "f1_centroid")
        entry = scores["00.00"]
        difference = ((entry["denoised"][TEST_METHOD]
                       - entry["raw"][TEST_METHOD])
                      - (entry["denoised"][CONTROL_METHOD]
                         - entry["raw"][CONTROL_METHOD]))
        assert difference == pytest.approx(0.10)


class TestTheReportsRun:
    """The reporting functions only execute on a full run, so a signature
    mistake in one of them survives every unit test and then crashes after
    the cluster work is finished. These call them on the smallest input
    that reaches every branch."""

    def test_report_scores_runs(self, capsys):
        scores = scores_by_arm(complete(), "h2a", "f1_centroid")
        report_scores(scores, ["00.00"], "f1_centroid")
        assert "00.00" in capsys.readouterr().out

    def test_report_difference_runs(self, capsys):
        gains = {TEST_METHOD: [0.08, 0.05, 0.11],
                 CONTROL_METHOD: [0.01, 0.00, 0.02]}
        differences = np.array([0.07, 0.05, 0.09])
        report_difference(gains, differences)
        assert "difference of the two gains" in capsys.readouterr().out

    def test_report_difference_survives_a_single_recording(self, capsys):
        """One pair has a mean and no spread. bootstrap_ci returns nan
        bounds rather than raising, and the report has to print them."""
        gains = {TEST_METHOD: [0.08], CONTROL_METHOD: [0.01]}
        report_difference(gains, np.array([0.07]))
        assert "difference of the two gains" in capsys.readouterr().out

    def test_report_difference_survives_an_empty_comparison(self, capsys):
        """Running the analysis before the array finishes is normal, and it
        should say nothing rather than crash."""
        gains = {TEST_METHOD: [], CONTROL_METHOD: []}
        report_difference(gains, np.array([]))
        assert capsys.readouterr().out
