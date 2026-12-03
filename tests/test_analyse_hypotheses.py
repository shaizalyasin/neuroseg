"""Tests for the H1 and H3 analysis.

The arithmetic here is what the report's claims rest on, so each test plants
an answer and checks the script recovers it. A bootstrap interval that is
quietly too narrow, or a logistic slope fitted on the wrong column, would
otherwise look like a result.
"""

from pathlib import Path

import numpy as np
import pytest

from src.activity import logistic_bias
from scripts.analyse_hypotheses import (ACTIVITY_BINS, BASELINES,
                                        CONFOUNDS, confound_matrix,
                                        pooled_confounds,
                                        report_paired_slopes,
                                        PRIMARY_FUSION, best_single,
                                        bootstrap_ci, bootstrap_slope,
                                        detected_methods, as_bool, columns,
                                        latest_by_series_and_method,
                                        load_neuron_tables, series_by_run,
                                        paired_differences,
                                        recall_by_activity,
                                        runs_for_hypothesis, split_of)


def run(series, method, f1, timestamp="2026-11-01T00:00:00+00:00"):
    return {"dataset": series, "method": method, "f1_centroid": f1,
            "timestamp": timestamp}


class TestBootstrapCI:

    def test_recovers_a_known_mean(self):
        values = [0.4] * 20
        mean, low, high = bootstrap_ci(values, n=500)
        assert mean == pytest.approx(0.4)
        assert low == pytest.approx(0.4)
        assert high == pytest.approx(0.4)

    def test_interval_brackets_the_mean(self):
        rng = np.random.default_rng(0)
        values = rng.normal(0.5, 0.1, size=40)
        mean, low, high = bootstrap_ci(values, n=2000)
        assert low < mean < high

    def test_interval_narrows_with_more_recordings(self):
        rng = np.random.default_rng(1)
        small = rng.normal(0.5, 0.1, size=6)
        large = rng.normal(0.5, 0.1, size=60)
        _, low_s, high_s = bootstrap_ci(small, n=2000)
        _, low_l, high_l = bootstrap_ci(large, n=2000)
        assert (high_l - low_l) < (high_s - low_s)

    def test_reproducible_for_a_given_seed(self):
        rng = np.random.default_rng(2)
        values = rng.normal(0.5, 0.1, size=20)
        assert bootstrap_ci(values, n=500, seed=7) == \
               bootstrap_ci(values, n=500, seed=7)

    def test_one_value_keeps_the_mean_but_gives_no_interval(self):
        """A zero-width interval from one recording would read as certainty."""
        mean, low, high = bootstrap_ci([0.4], n=100)
        assert mean == pytest.approx(0.4)
        assert np.isnan(low) and np.isnan(high)

    def test_no_values_gives_nothing(self):
        mean, low, high = bootstrap_ci([], n=100)
        assert np.isnan(mean) and np.isnan(low) and np.isnan(high)

    def test_non_finite_values_are_dropped(self):
        mean, _, _ = bootstrap_ci([0.4, 0.6, float("nan")], n=500)
        assert mean == pytest.approx(0.5)


class TestLatestRunWins:

    def test_newest_run_per_series_and_method(self):
        """Runs accumulate as the pipeline changes; only the newest counts."""
        records = [run("02.00", "correlation", 0.441,
                       "2026-10-28T00:00:00+00:00"),
                   run("02.00", "correlation", 0.683,
                       "2026-11-03T00:00:00+00:00")]
        table = latest_by_series_and_method(records, "f1_centroid")
        assert table["02.00"]["correlation"] == pytest.approx(0.683)

    def test_methods_do_not_overwrite_each_other(self):
        records = [run("02.00", "cellpose", 0.70),
                   run("02.00", "correlation", 0.68)]
        table = latest_by_series_and_method(records, "f1_centroid")
        assert set(table["02.00"]) == {"cellpose", "correlation"}

    def test_runs_missing_the_metric_are_skipped(self):
        records = [run("02.00", "cellpose", 0.70),
                   {"dataset": "02.01", "method": "cellpose"}]
        table = latest_by_series_and_method(records, "f1_centroid")
        assert "02.01" not in table

    def test_blank_metric_is_skipped(self):
        """The CSV writes an empty string where a metric does not apply."""
        records = [run("02.00", "cellpose", "")]
        assert latest_by_series_and_method(records, "f1_centroid") == {}

    def test_unparseable_metric_is_skipped(self):
        records = [run("02.00", "cellpose", "n/a")]
        assert latest_by_series_and_method(records, "f1_centroid") == {}


class TestPairing:

    def test_difference_is_fusion_minus_baseline(self):
        table = {"02.00": {PRIMARY_FUSION: 0.75, "cellpose": 0.70}}
        diffs = paired_differences(table, ["02.00"], PRIMARY_FUSION,
                                   "cellpose")
        assert diffs == [pytest.approx(0.05)]

    def test_recordings_missing_one_side_are_not_paired(self):
        table = {"02.00": {PRIMARY_FUSION: 0.75, "cellpose": 0.70},
                 "02.01": {PRIMARY_FUSION: 0.66}}
        diffs = paired_differences(table, ["02.00", "02.01"], PRIMARY_FUSION,
                                   "cellpose")
        assert len(diffs) == 1

    def test_best_single_takes_the_stronger_baseline(self):
        assert best_single({"cellpose": 0.70, "correlation": 0.68}) == 0.70
        assert best_single({"cellpose": 0.30, "correlation": 0.55}) == 0.55

    def test_best_single_ignores_fusion_routes(self):
        """Fusion must be compared against single sources, not itself."""
        assert best_single({"cellpose": 0.40, PRIMARY_FUSION: 0.99}) == 0.40

    def test_best_single_is_none_without_baselines(self):
        assert best_single({PRIMARY_FUSION: 0.80}) is None

    def test_planted_gain_is_recovered_on_every_recording(self):
        """End to end on the quantity H1 turns on."""
        gain = 0.05
        table = {}
        for index, series in enumerate(("00.00", "00.01", "01.00", "02.00")):
            cellpose = 0.40 + 0.01 * index
            correlation = 0.30 + 0.005 * index
            table[series] = {
                "cellpose": cellpose,
                "correlation": correlation,
                PRIMARY_FUSION: max(cellpose, correlation) + gain,
            }
        diffs = [table[s][PRIMARY_FUSION] - best_single(table[s])
                 for s in table]
        assert diffs == pytest.approx([gain] * 4)
        mean, low, high = bootstrap_ci(diffs, n=1000)
        assert mean == pytest.approx(gain)
        assert low == pytest.approx(gain) and high == pytest.approx(gain)


class TestSplitOf:

    def test_training_and_heldout_labs(self):
        assert split_of("02.00") == "train"
        assert split_of("01.00") == "heldout"


class TestNeuronTableParsing:

    def test_methods_read_from_the_detected_columns(self):
        rows = [{"neuron": "1", "n_events": "3",
                 "detected_cellpose": "True",
                 "detected_correlation": "False"}]
        assert detected_methods(rows) == ["cellpose", "correlation"]

    @pytest.mark.parametrize("text,expected",
                             [("True", True), ("true", True), ("1", True),
                              ("yes", True), ("False", False),
                              ("false", False), ("0", False), ("", False)])
    def test_boolean_spellings(self, text, expected):
        """The table is written by csv, so flags arrive as strings."""
        assert as_bool(text) is expected

    def test_columns_reads_the_requested_measure(self):
        rows = [{"n_events": "3", "peak_dff": "1.5",
                 "detected_correlation": "True"},
                {"n_events": "0", "peak_dff": "0.2",
                 "detected_correlation": "False"}]
        events, found = columns(rows, "n_events", "correlation")
        peaks, _ = columns(rows, "peak_dff", "correlation")
        assert list(events) == [3.0, 0.0]
        assert list(peaks) == [1.5, 0.2]
        assert list(found) == [True, False]


def planted_tables(seed=0, n_neurons=200, n_series=3, slope=0.9):
    """Neuron tables where correlation is activity-biased and cellpose is not."""
    rng = np.random.default_rng(seed)
    tables = {}
    for index in range(n_series):
        events = rng.poisson(4.0, size=n_neurons)
        probability = 1.0 / (1.0 + np.exp(-(-2.0 + slope * events)))
        rows = []
        for i in range(n_neurons):
            rows.append({
                "n_events": str(events[i]),
                "peak_dff": f"{0.5 + 0.3 * events[i]:.4f}",
                "detected_correlation": str(rng.random() < probability[i]),
                "detected_cellpose": str(rng.random() < 0.60),
            })
        tables[f"00.0{index}"] = rows
    return tables


class TestActivityBias:

    def test_recall_rises_with_activity_for_the_temporal_detector(self):
        tables = planted_tables()
        pooled, edges = recall_by_activity(tables, ["correlation"], "n_events")
        activity, found = pooled["correlation"]

        lowest = activity <= edges[1]
        highest = activity >= edges[-2]
        assert found[lowest].mean() < found[highest].mean()

    def test_recall_is_flat_for_the_morphological_detector(self):
        tables = planted_tables()
        pooled, edges = recall_by_activity(tables, ["cellpose"], "n_events")
        activity, found = pooled["cellpose"]

        lowest = activity <= edges[1]
        highest = activity >= edges[-2]
        assert abs(found[lowest].mean() - found[highest].mean()) < 0.15

    def test_bin_edges_come_from_the_data(self):
        tables = planted_tables()
        _, edges = recall_by_activity(tables, ["correlation"], "n_events")
        assert edges.size <= ACTIVITY_BINS + 1
        assert np.all(np.diff(edges) > 0)

    def test_pooling_covers_every_recording(self):
        tables = planted_tables(n_series=3, n_neurons=200)
        pooled, _ = recall_by_activity(tables, ["correlation"], "n_events")
        assert pooled["correlation"][0].size == 600

    def test_slope_interval_excludes_zero_when_bias_is_planted(self):
        tables = planted_tables(slope=0.9)
        pooled, _ = recall_by_activity(tables, ["correlation"], "n_events")
        activity, found = pooled["correlation"]
        low, high = bootstrap_slope(activity, found, n=200, seed=0)
        assert low > 0

    def test_unbiased_estimator_on_the_null(self):
        """With no planted bias the slope must centre on zero.

        Checked across seeds rather than on one: a single draw of 600 neurons
        gives a slope with a standard error near 0.1, so one seed can land
        either side of zero without anything being wrong.
        """
        slopes = []
        for seed in range(12):
            pooled, _ = recall_by_activity(planted_tables(seed=seed),
                                           ["cellpose"], "n_events")
            slopes.append(logistic_bias(*pooled["cellpose"])["slope"])

        slopes = np.array(slopes)
        assert abs(slopes.mean()) < 0.1
        assert np.isnan(slopes).sum() == 0

    def test_bias_separates_the_two_methods_by_an_order_of_magnitude(self):
        """H3 as stated: steep for the temporal detector, flat for Cellpose."""
        tables = planted_tables()
        pooled, _ = recall_by_activity(tables, ["cellpose", "correlation"],
                                       "n_events")
        temporal = logistic_bias(*pooled["correlation"])["slope"]
        morphological = logistic_bias(*pooled["cellpose"])["slope"]

        assert temporal > 1.0
        assert abs(morphological) < 0.3
        assert temporal > 5 * abs(morphological)

    def test_slope_is_standardised_per_standard_deviation(self):
        """The reported slope is per SD of activity, not per event.

        That is what makes it comparable across recordings whose activity
        ranges differ. Planting 0.9 per event on Poisson(4) activity, whose
        SD is about 2, must come back near 1.8.
        """
        tables = planted_tables(slope=0.9, n_neurons=4000, n_series=1)
        pooled, _ = recall_by_activity(tables, ["correlation"], "n_events")
        activity, found = pooled["correlation"]
        slope = logistic_bias(activity, found)["slope"]
        assert slope == pytest.approx(0.9 * activity.std(), rel=0.25)

    def test_slope_interval_is_nan_for_too_few_neurons(self):
        low, high = bootstrap_slope(np.array([1.0, 2.0]),
                                    np.array([True, False]), n=100, seed=0)
        assert np.isnan(low) and np.isnan(high)

    def test_all_detected_gives_no_interval_rather_than_zero(self):
        """An unidentifiable slope must not be reported as no bias."""
        activity = np.arange(50, dtype=float)
        found = np.ones(50, dtype=bool)
        low, high = bootstrap_slope(activity, found, n=100, seed=0)
        assert np.isnan(low) and np.isnan(high)


class TestConstants:

    def test_primary_fusion_is_the_channel_route(self):
        """The channel route is the only one fusing evidence rather than
        finished decisions, so it is what H1 is about."""
        assert PRIMARY_FUSION == "fusion_channels"

    def test_baselines_are_the_two_single_source_methods(self):
        assert set(BASELINES) == {"cellpose", "correlation"}


def write_table(directory, group, n_events, detected):
    """A per-neuron table named the way analyse_neurons.py names them."""
    lines = ["neuron,n_events,peak_dff,detected_cellpose,detected_correlation"]
    for i, (events, found) in enumerate(zip(n_events, detected,
                                        strict=True), start=1):
        lines.append(f"{i},{events},{events * 0.3:.3f},True,{found}")
    path = directory / f"neurons_{group}.csv"
    path.write_text("\n".join(lines))
    return path


def record(uid, method, series, timestamp):
    return {"uid": f"{uid}-{method}", "method": method, "dataset": series,
            "timestamp": timestamp, "f1_centroid": 0.5}


class TestSeriesByRun:

    def test_strips_the_method_suffix_to_get_the_run_group(self):
        """The table is named after the run group, not the series."""
        records = [record("20261103T203120-j1862295-t0", "correlation",
                          "00.00", "2026-11-03T20:31:20+00:00")]
        index = series_by_run(records)
        assert index["20261103T203120-j1862295-t0"][0] == "00.00"

    def test_every_method_of_a_run_maps_to_the_same_series(self):
        group = "20261103T203120-j1862295-t0"
        records = [record(group, "cellpose", "00.00", "t1"),
                   record(group, "correlation", "00.00", "t1"),
                   record(group, "fusion_channels", "00.00", "t1")]
        index = series_by_run(records)
        assert len(index) == 1
        assert index[group][0] == "00.00"

    def test_records_without_a_dataset_are_skipped(self):
        records = [{"uid": "x-cellpose", "method": "cellpose"}]
        assert series_by_run(records) == {}


class TestLoadNeuronTables:

    def test_keeps_only_the_newest_table_per_series(self, tmp_path):
        """The bug this guards: tables accumulate across pipeline versions.

        Pooling an old fixed-threshold table with the current one averages
        two different pipelines. It reported 41 recordings where there are
        19, with activity-bias slopes of both signs.
        """
        old_group = "20261103T175620-j1862028-t0"
        new_group = "20261103T203120-j1862295-t0"
        write_table(tmp_path, old_group, [0, 0, 0], ["False"] * 3)
        write_table(tmp_path, new_group, [5, 6, 7, 8], ["True"] * 4)

        records = [record(old_group, "correlation", "00.00",
                          "2026-11-03T17:56:20+00:00"),
                   record(new_group, "correlation", "00.00",
                          "2026-11-03T20:31:20+00:00")]

        tables = load_neuron_tables(tmp_path, set(), records)
        assert list(tables) == ["00.00"]
        assert len(tables["00.00"]) == 4

    def test_one_table_per_series_not_per_run(self, tmp_path):
        groups = {"run-a-t0": "00.00", "run-b-t0": "00.00",
                  "run-c-t1": "00.01"}
        records = []
        for index, (group, series) in enumerate(groups.items()):
            write_table(tmp_path, group, [1, 2], ["True", "False"])
            records.append(record(group, "correlation", series,
                                  f"2026-11-0{index + 1}T00:00:00+00:00"))
        tables = load_neuron_tables(tmp_path, set(), records)
        assert sorted(tables) == ["00.00", "00.01"]

    def test_exclude_works_through_the_uid_mapping(self, tmp_path):
        """--exclude names a series, but the filename holds a uid.

        Before the mapping existed, excluding 03.00 silently did nothing and
        its 621 neurons stayed in the pool.
        """
        group = "20261103T203120-j1862295-t17"
        write_table(tmp_path, group, [1, 2, 3], ["True"] * 3)
        records = [record(group, "correlation", "03.00", "t")]

        assert load_neuron_tables(tmp_path, set(), records)
        assert load_neuron_tables(tmp_path, {"03.00"}, records) == {}

    def test_tables_with_no_logged_run_are_ignored(self, tmp_path, capsys):
        write_table(tmp_path, "orphan-run", [1, 2], ["True", "False"])
        tables = load_neuron_tables(tmp_path, set(), [])
        assert tables == {}
        assert "no logged run at all" in capsys.readouterr().out

    def test_a_table_from_another_hypothesis_is_skipped_quietly(
            self, tmp_path, capsys):
        """Routine, not a problem: most of the log is other experiments.

        The warning above means a table whose run is missing from the log
        entirely. Reporting the ordinary case in the same words made a clean
        run look like it had lost data.
        """
        group = "20261119T125440-j1879983-t17"
        write_table(tmp_path, group, [1, 2], ["True", "False"])
        elsewhere = [record(group, "correlation", "00.00", "t")]

        assert load_neuron_tables(tmp_path, set(), [], elsewhere) == {}
        printed = capsys.readouterr().out
        assert "another hypothesis" in printed
        assert "WARNING" not in printed

    def test_an_orphan_is_still_reported_when_the_full_log_is_given(
            self, tmp_path, capsys):
        write_table(tmp_path, "orphan-run", [1, 2], ["True", "False"])
        elsewhere = [record("some-other-run", "correlation", "00.00", "t")]

        assert load_neuron_tables(tmp_path, set(), [], elsewhere) == {}
        assert "no logged run at all" in capsys.readouterr().out

    def test_a_table_named_after_a_series_still_loads(self, tmp_path):
        """Older tables were named by series; those must not be dropped."""
        write_table(tmp_path, "02.00", [1, 2], ["True", "False"])
        tables = load_neuron_tables(tmp_path, set(), [])
        assert list(tables) == ["02.00"]

    def test_empty_table_is_not_loaded(self, tmp_path):
        (tmp_path / "neurons_02.00.csv").write_text(
            "neuron,n_events,detected_cellpose\n")
        assert load_neuron_tables(tmp_path, set(), []) == {}


class TestConfoundColumns:

    @staticmethod
    def rows(n=5):
        return [{"area_px": str(100 + i), "noise_sigma": f"0.0{i}",
                 "n_events": str(i), "detected_cellpose": "True",
                 "detected_correlation": "False"}
                for i in range(n)]

    def test_builds_one_column_per_confound(self):
        matrix, names = confound_matrix(self.rows())
        assert names == list(CONFOUNDS)
        assert matrix.shape == (5, len(CONFOUNDS))

    def test_absent_confounds_are_skipped(self):
        rows = [{"area_px": "130", "n_events": "2",
                 "detected_cellpose": "True"}]
        matrix, names = confound_matrix(rows)
        assert names == ["area_px"]
        assert matrix.shape == (1, 1)

    def test_no_confounds_at_all_gives_nothing(self):
        rows = [{"n_events": "2", "detected_cellpose": "True"}]
        matrix, names = confound_matrix(rows)
        assert matrix is None and names == []

    def test_mean_dff_is_not_treated_as_a_confound(self):
        """It is an activity measure, so adjusting for it would remove the
        very effect H3 is trying to measure."""
        assert "mean_dff" not in CONFOUNDS

    def test_pooled_rows_match_the_pooled_activity_length(self, tmp_path):
        """The confound matrix is passed alongside pooled activity, so the
        two must be stacked in the same order and length."""
        tables = {"00.00": self.rows(7), "00.01": self.rows(4)}
        matrix, names = pooled_confounds(tables, ["cellpose", "correlation"])
        pooled, _ = recall_by_activity(tables, ["cellpose"], "n_events")
        assert matrix.shape[0] == pooled["cellpose"][0].size == 11

    def test_pooled_confounds_is_none_when_columns_are_missing(self):
        tables = {"00.00": [{"n_events": "1", "detected_cellpose": "True"}]}
        matrix, names = pooled_confounds(tables, ["cellpose"])
        assert matrix is None


class Args:
    bootstrap = 2000
    seed = 0


class TestPairedSlopes:
    """The primary H3 test: one slope per recording per method, paired.

    Preferred over the pooled slope because pooling mixes between-recording
    differences into the fit. On the real data Cellpose pools to 0.71 while
    the mean of its per-recording slopes is 0.31.
    """

    def test_reports_how_many_recordings_favour_the_temporal_method(self, capsys):
        per_method = {"cellpose": [0.1, 0.2, 0.3],
                      "correlation": [0.5, 0.6, 0.7]}
        report_paired_slopes(per_method, Args())
        out = capsys.readouterr().out
        assert "steeper for correlation on 3 of 3" in out

    def test_counts_a_reversal(self, capsys):
        per_method = {"cellpose": [0.1, 0.9, 0.3],
                      "correlation": [0.5, 0.2, 0.7]}
        report_paired_slopes(per_method, Args())
        assert "steeper for correlation on 2 of 3" in capsys.readouterr().out

    def test_paired_difference_is_the_mean_of_differences(self, capsys):
        per_method = {"cellpose": [0.2, 0.2], "correlation": [0.7, 0.7]}
        report_paired_slopes(per_method, Args())
        assert "0.500" in capsys.readouterr().out

    def test_counts_negative_slopes_per_method(self, capsys):
        """Cellpose has genuinely negative slopes on some recordings, and
        that must be visible rather than averaged away."""
        per_method = {"cellpose": [-0.6, -0.1, 0.3],
                      "correlation": [0.7, 0.2, 0.9]}
        report_paired_slopes(per_method, Args())
        out = capsys.readouterr().out
        assert "cellpose positive on 1 of 3" in out
        assert "correlation positive on 3 of 3" in out

    def test_unpaired_lengths_refuse_to_compare(self, capsys):
        """A method unidentifiable on one recording breaks the pairing."""
        per_method = {"cellpose": [0.1, 0.2], "correlation": [0.5]}
        report_paired_slopes(per_method, Args())
        assert "not paired" in capsys.readouterr().out

    def test_silent_without_both_methods(self, capsys):
        report_paired_slopes({"cellpose": [0.1, 0.2]}, Args())
        assert capsys.readouterr().out == ""

    def test_silent_when_a_method_has_no_slopes(self, capsys):
        report_paired_slopes({"cellpose": [], "correlation": [0.5]}, Args())
        assert capsys.readouterr().out == ""


class TestEvidenceFeatures:
    """Candidate predictors of temporal-channel strength.

    These decide whether the evidence-sufficiency hypothesis is worth
    building, so a miscomputed feature would send the project after the
    wrong question.
    """

    @staticmethod
    def rows():
        return [
            {"n_events": "0", "peak_dff": "0.4",
             "detected_correlation": "False"},
            {"n_events": "0", "peak_dff": "0.5",
             "detected_correlation": "True"},
            {"n_events": "5", "peak_dff": "2.1",
             "detected_correlation": "True"},
            {"n_events": "7", "peak_dff": "2.8",
             "detected_correlation": "True"},
        ]

    def test_events_per_neuron_is_the_mean(self):
        from scripts.check_evidence import activity_features
        features = activity_features(self.rows(), 2000, 8.0)
        assert features["events_per_neuron"] == pytest.approx(3.0)

    def test_silent_fraction_counts_zero_event_neurons(self):
        from scripts.check_evidence import activity_features
        features = activity_features(self.rows(), 2000, 8.0)
        assert features["fraction_silent"] == pytest.approx(0.5)

    def test_rate_normalised_events_divide_by_length(self):
        """The hypothesis is about events observed, so a long recording and
        a short one with the same event rate must differ."""
        from scripts.check_evidence import activity_features
        short = activity_features(self.rows(), 1000, 8.0)
        long = activity_features(self.rows(), 4000, 8.0)
        assert short["events_per_neuron"] == long["events_per_neuron"]
        assert (short["events_per_neuron_per_1000f"]
                == pytest.approx(4 * long["events_per_neuron_per_1000f"]))

    def test_duration_uses_the_recording_rate(self):
        from scripts.check_evidence import activity_features
        assert activity_features(self.rows(), 2000, 8.0)["duration_s"] == \
               pytest.approx(250.0)

    def test_duration_is_not_guessed_without_a_rate(self):
        from scripts.check_evidence import activity_features
        features = activity_features(self.rows(), 2000, None)
        assert np.isnan(features["duration_s"])

    def test_recall_on_silent_neurons_is_reported(self):
        """A detector reading temporal evidence should miss neurons with no
        event; whatever it still finds, it is not finding by activity."""
        from scripts.check_evidence import activity_features
        features = activity_features(self.rows(), 2000, 8.0)
        assert features["recall_on_silent"] == pytest.approx(0.5)

    def test_no_silent_neurons_means_no_such_column(self):
        from scripts.check_evidence import activity_features
        rows = [{"n_events": "3", "peak_dff": "1.0",
                 "detected_correlation": "True"}]
        assert "recall_on_silent" not in activity_features(rows, 100, 8.0)

    def test_pearson_handles_degenerate_input(self):
        from scripts.check_evidence import pearson
        assert np.isnan(pearson(np.ones(10), np.arange(10.0))[0])
        assert np.isnan(pearson([1.0, 2.0], [1.0, 2.0])[0])
        assert pearson(np.arange(10.0), 2 * np.arange(10.0))[0] == \
               pytest.approx(1.0)


class TestNoiseControl:
    """Separating activity from signal quality in H2'.

    A recording with poor signal quality has both few detectable events and
    a poor temporal detector, so an activity measure can be standing in for
    noise. Without partialling noise out, the two are indistinguishable.
    """

    @staticmethod
    def planted(seed=0, n=60, activity_effect=0.0):
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 1, n)
        activity = noise + rng.normal(0, 0.4, n)
        outcome = (noise + activity_effect * activity
                   + rng.normal(0, 0.4, n))
        return activity, outcome, noise

    def test_confound_collapses_under_the_control(self):
        from scripts.check_evidence import partial, pearson
        activity, outcome, noise = self.planted(activity_effect=0.0)
        assert pearson(activity, outcome)[0] > 0.6
        assert abs(partial(activity, outcome, noise)[0]) < 0.2

    def test_genuine_effect_survives_the_control(self):
        from scripts.check_evidence import partial
        activity, outcome, noise = self.planted(activity_effect=1.5)
        assert partial(activity, outcome, noise)[0] > 0.6

    def test_constant_control_cannot_be_partialled(self):
        from scripts.check_evidence import residualise
        activity, _, _ = self.planted()
        assert residualise(activity, np.ones(activity.size))[0] is None

    def test_too_few_points_gives_nan(self):
        from scripts.check_evidence import partial
        assert np.isnan(partial([1.0, 2.0], [1.0, 2.0], [1.0, 2.0])[0])

    def test_missing_control_values_are_dropped_not_guessed(self):
        from scripts.check_evidence import partial
        activity, outcome, noise = self.planted(activity_effect=1.5)
        holed = np.where(np.arange(activity.size) < 3, np.nan, noise)
        assert partial(activity, outcome, holed)[0] > 0.5

    def test_noise_is_among_the_predictors(self):
        from scripts.check_evidence import NOISE_CONTROL, PREDICTORS
        assert NOISE_CONTROL in dict(PREDICTORS)


class TestRunsFromOtherExperimentsStayOut:
    """The log spans four experiments that run the same methods on the same
    recordings. `latest_by_series_and_method` keeps the newest run per
    (series, method) and knows nothing about which experiment it came from,
    so without a filter upstream H1's baselines get replaced by whichever
    array logged last.

    That is not hypothetical. H2a's denoised arm scored cellpose 0.282 and
    correlation 0.056 on 00.00 against H1's 0.577 and 0.304, while fusion
    kept its own value because H2a never ran fusion, which turned "fusion
    does not beat the better single detector" into "fusion wins on 17 of
    18", with nothing in the output to show it.
    """

    @staticmethod
    def run(series, method, f1, hypothesis, timestamp):
        return {"uid": f"{timestamp}-{method}", "dataset": series,
                "method": method, "hypothesis": hypothesis,
                "timestamp": timestamp, "f1_centroid": f1}

    def records(self):
        return [
            self.run("00.00", "cellpose", 0.577, "h1", "2026-11-01T10:00"),
            self.run("00.00", "correlation", 0.304, "h1", "2026-11-01T10:00"),
            self.run("00.00", "fusion_channels", 0.613, "h1",
                     "2026-11-01T10:00"),
            # Later, a different experiment, same methods, same recording.
            self.run("00.00", "cellpose", 0.282, "h2a", "2026-11-25T10:00"),
            self.run("00.00", "correlation", 0.056, "h2a",
                     "2026-11-25T10:00"),
        ]

    def test_pooling_every_run_takes_the_newest_experiment(self):
        """The behaviour that caused the bug, pinned so the filter is shown
        to be what prevents it rather than something else."""
        table = latest_by_series_and_method(self.records(), "f1_centroid")
        assert table["00.00"]["cellpose"] == 0.282

    def test_filtering_first_restores_the_experiment_s_own_runs(self):
        kept = [r for r in self.records() if r["hypothesis"] == "h1"]
        table = latest_by_series_and_method(kept, "f1_centroid")
        assert table["00.00"]["cellpose"] == 0.577
        assert table["00.00"]["correlation"] == 0.304
        assert table["00.00"]["fusion_channels"] == 0.613

    def test_a_rerun_within_the_experiment_still_wins(self):
        """Filtering must not freeze the first run: a later H1 run of the
        same recording is still the current one."""
        records = self.records() + [
            self.run("00.00", "cellpose", 0.590, "h1", "2026-11-10T10:00")]
        kept = [r for r in records if r["hypothesis"] == "h1"]
        table = latest_by_series_and_method(kept, "f1_centroid")
        assert table["00.00"]["cellpose"] == 0.590

    def test_the_helper_does_the_same_filtering(self):
        table = latest_by_series_and_method(
            runs_for_hypothesis(self.records(), "h1"), "f1_centroid")
        assert table["00.00"]["cellpose"] == 0.577

    def test_every_script_that_ranks_runs_offers_the_filter(self):
        """The guard that would have caught this in three scripts at once.

        `check_evidence.py` and `check_proxy.py` shipped without the filter
        after it was added to the other two, so both were reporting H2a's
        denoised scores as H1's baselines. A source-level check costs
        nothing and covers scripts written later.
        """
        scripts = Path(__file__).resolve().parent.parent / "scripts"
        unguarded = [path.name for path in sorted(scripts.glob("*.py"))
                     if "latest_by_series_and_method(" in path.read_text()
                     and "--hypothesis" not in path.read_text()]
        assert unguarded == []


class TestRunsForHypothesis:

    @staticmethod
    def records():
        return [{"dataset": "00.00", "hypothesis": "h1"},
                {"dataset": "00.00", "hypothesis": "h2a"},
                {"dataset": "00.00", "hypothesis": "h3"},
                {"dataset": "00.00"}]

    def test_one_name_as_a_string(self):
        kept = runs_for_hypothesis(self.records(), "h1")
        assert [r["hypothesis"] for r in kept] == ["h1"]

    def test_several_names_as_a_set(self):
        kept = runs_for_hypothesis(self.records(), {"h1", "h3"})
        assert sorted(r["hypothesis"] for r in kept) == ["h1", "h3"]

    def test_an_empty_name_pools_everything(self):
        """Only an explicit flag asks for this, and the scripts say loudly
        in their output that the result is not reportable."""
        assert len(runs_for_hypothesis(self.records(), "")) == 4
        assert len(runs_for_hypothesis(self.records(), None)) == 4

    def test_a_record_with_no_hypothesis_is_not_matched_by_a_name(self):
        assert runs_for_hypothesis([{"dataset": "00.00"}], "h1") == []

    def test_the_input_list_is_not_modified(self):
        records = self.records()
        runs_for_hypothesis(records, "h1")
        assert len(records) == 4
