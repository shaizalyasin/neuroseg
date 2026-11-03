"""Tests for src/activity.py"""

import numpy as np
import pytest

from src.activity import (
    count_events,
    logistic_bias,
    detection_flags,
    detection_summary,
    neuron_activity,
    neuron_table,
    robust_sigma,
)


def square(cy, cx, half=2):
    ys, xs = np.mgrid[cy - half:cy + half + 1, cx - half:cx + half + 1]
    return np.column_stack([ys.ravel(), xs.ravel()]).astype(np.int32)


class TestRobustSigma:

    def test_matches_std_for_clean_noise(self):
        rng = np.random.default_rng(0)
        traces = rng.standard_normal((3, 4000)) * 2.0
        sigma = robust_sigma(traces)
        assert np.allclose(sigma, 2.0, rtol=0.1)

    def test_not_inflated_by_transients(self):
        """The point of MAD: events must not raise the noise floor used to
        detect them."""
        rng = np.random.default_rng(1)
        traces = rng.standard_normal((1, 2000))
        traces[0, 500:520] += 50.0
        assert robust_sigma(traces)[0] < 1.5
        assert traces.std() > 2.0

    def test_flat_trace_is_positive(self):
        sigma = robust_sigma(np.ones((2, 50)))
        assert (sigma > 0).all()

    def test_empty(self):
        assert robust_sigma(np.zeros((0, 10))).shape == (0,)


class TestCountEvents:

    def test_counts_one_transient(self):
        rng = np.random.default_rng(2)
        traces = rng.standard_normal((1, 1000)) * 0.1
        traces[0, 300:310] += 5.0
        assert count_events(traces)[0] == 1

    def test_counts_two_separated_transients(self):
        rng = np.random.default_rng(3)
        traces = rng.standard_normal((1, 1000)) * 0.1
        traces[0, 200:210] += 5.0
        traces[0, 600:610] += 5.0
        assert count_events(traces)[0] == 2

    def test_silent_trace_has_no_events(self):
        rng = np.random.default_rng(4)
        traces = rng.standard_normal((1, 1000)) * 0.1
        assert count_events(traces)[0] == 0

    def test_single_sample_spike_rejected(self):
        traces = np.zeros((1, 200), dtype=np.float64)
        traces[0, 100] = 100.0
        assert count_events(traces, min_frames=2)[0] == 0

    def test_long_event_counted_once(self):
        rng = np.random.default_rng(5)
        traces = rng.standard_normal((1, 1000)) * 0.1
        traces[0, 100:500] += 5.0
        assert count_events(traces)[0] == 1

    def test_empty(self):
        assert count_events(np.zeros((0, 10))).shape == (0,)


class TestNeuronActivity:

    def _stack_with_one_active_neuron(self):
        rng = np.random.default_rng(6)
        stack = (rng.random((120, 40, 40)) * 20 + 100).astype(np.float32)
        regions = [square(10, 10), square(25, 25)]
        # Only the first neuron fires.
        for y, x in regions[0]:
            stack[50:60, y, x] += 400.0
        return stack, regions

    def test_keys_and_lengths(self):
        stack, regions = self._stack_with_one_active_neuron()
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        for key in ("peak_dff", "n_events", "event_rate_hz", "noise_sigma",
                    "mean_dff", "area_px"):
            assert len(activity[key]) == len(regions), key

    def test_active_neuron_scores_higher(self):
        stack, regions = self._stack_with_one_active_neuron()
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        assert activity["peak_dff"][0] > activity["peak_dff"][1]
        assert activity["n_events"][0] >= 1
        assert activity["n_events"][1] == 0

    def test_event_rate_uses_duration(self):
        stack, regions = self._stack_with_one_active_neuron()
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        duration = stack.shape[0] / 8.0
        assert activity["event_rate_hz"][0] == pytest.approx(
            activity["n_events"][0] / duration)

    def test_area_recorded(self):
        stack, regions = self._stack_with_one_active_neuron()
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        assert activity["area_px"][0] == 25

    def test_no_regions(self):
        stack = np.ones((10, 8, 8), dtype=np.float32)
        activity = neuron_activity(stack, [], rate_hz=8.0)
        assert len(activity["peak_dff"]) == 0


class TestDetectionFlags:

    def test_none_means_missed(self):
        flags = detection_flags(3, [0, None, 2])
        assert flags.tolist() == [True, False, True]

    def test_zero_index_is_a_detection(self):
        """Index 0 is a real match and must not be read as falsy."""
        assert detection_flags(1, [0])[0]

    def test_all_missed(self):
        assert not detection_flags(3, [None, None, None]).any()


class TestNeuronTable:

    def test_one_row_per_neuron_with_method_columns(self):
        rng = np.random.default_rng(7)
        stack = (rng.random((60, 30, 30)) * 20 + 100).astype(np.float32)
        regions = [square(10, 10), square(20, 20)]
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        rows = neuron_table(regions, activity, {
            "correlation": [0, None],
            "cellpose": [None, 1],
        })

        assert len(rows) == 2
        assert rows[0]["detected_correlation"] is True
        assert rows[0]["detected_cellpose"] is False
        assert rows[1]["detected_correlation"] is False
        assert rows[1]["detected_cellpose"] is True
        assert rows[0]["neuron"] == 1

    def test_centroid_recorded(self):
        rng = np.random.default_rng(8)
        stack = (rng.random((40, 30, 30)) * 20 + 100).astype(np.float32)
        regions = [square(10, 12)]
        activity = neuron_activity(stack, regions, rate_hz=8.0)
        row = neuron_table(regions, activity, {"m": [0]})[0]
        assert row["centroid_y"] == pytest.approx(10.0)
        assert row["centroid_x"] == pytest.approx(12.0)


class TestDetectionSummary:
    """The fusion premise as four numbers. Fusion can only gain recall where
    exactly one method succeeds."""

    def test_partitions_all_neurons(self):
        summary = detection_summary(
            {"a": [0, 1, None, None], "b": [0, None, 2, None]}, 4)
        assert summary["both"] == 1
        assert summary["only_a"] == 1
        assert summary["only_b"] == 1
        assert summary["neither"] == 1
        assert (summary["both"] + summary["only_a"] + summary["only_b"]
                + summary["neither"]) == 4

    def test_disjoint_fraction_and_gain_differ(self):
        """The disjoint fraction overstates what fusion buys. Only neurons
        found by the *weaker* method are a gain over the better one."""
        summary = detection_summary(
            {"a": [0, 1, None, None], "b": [0, None, 2, None]}, 4)
        assert summary["disjoint_fraction"] == pytest.approx(0.5)
        assert summary["union_recall"] == pytest.approx(0.75)
        # Both methods have recall 0.5 here, so the gain is 0.25.
        assert summary["gain_over_best"] == pytest.approx(0.25)

    def test_gain_is_zero_when_one_method_dominates(self):
        """A dominates B entirely: the disjoint fraction is non-zero but
        fusion adds nothing over A."""
        summary = detection_summary(
            {"a": [0, 1, 2, None], "b": [0, None, None, None]}, 4)
        assert summary["disjoint_fraction"] == pytest.approx(0.5)
        assert summary["gain_over_best"] == pytest.approx(0.0)
        assert summary["best_method"] == "a"

    def test_identical_methods_leave_no_headroom(self):
        """If both methods find exactly the same neurons, fusion cannot help."""
        matches = [0, None, 2, None]
        summary = detection_summary({"a": matches, "b": list(matches)}, 4)
        assert summary["disjoint_fraction"] == 0.0
        assert summary["gain_over_best"] == 0.0
        assert summary["union_recall"] == summary["recall_a"]

    def test_complementary_methods_reach_everything(self):
        summary = detection_summary(
            {"a": [0, None], "b": [None, 1]}, 2)
        assert summary["union_recall"] == 1.0
        assert summary["neither"] == 0

    def test_unreachable_fraction(self):
        summary = detection_summary({"a": [None, None], "b": [None, None]}, 2)
        assert summary["unreachable"] == 1.0
        assert summary["union_recall"] == 0.0

    def test_requires_exactly_two_methods(self):
        with pytest.raises(ValueError, match="exactly two methods"):
            detection_summary({"a": [0]}, 1)
        with pytest.raises(ValueError, match="exactly two methods"):
            detection_summary({"a": [0], "b": [0], "c": [0]}, 1)


class TestLogisticBias:
    """The slope is H3's statistic: steep positive for a detector that needs
    activity, near zero for one reading only morphology."""

    def test_strong_positive_bias(self):
        rng = np.random.default_rng(0)
        activity = rng.random(400)
        # Strong but noisy, so the estimate stays finite.
        detected = rng.random(400) < np.clip(activity * 1.6 - 0.3, 0.02, 0.98)
        fit = logistic_bias(activity, detected)
        assert fit["slope"] > 1.0
        assert fit["converged"]

    def test_perfect_separation_is_flagged(self):
        """A clean activity threshold has no finite slope. It must report a
        large slope and converged False rather than crash or overflow."""
        rng = np.random.default_rng(10)
        activity = rng.random(400)
        fit = logistic_bias(activity, activity > 0.5)
        assert fit["slope"] > 2.0
        assert not fit["converged"]
        assert np.isfinite(fit["slope"])

    def test_no_bias_gives_near_zero_slope(self):
        rng = np.random.default_rng(1)
        activity = rng.random(2000)
        detected = rng.random(2000) < 0.5      # independent of activity
        fit = logistic_bias(activity, detected)
        assert abs(fit["slope"]) < 0.3

    def test_negative_bias(self):
        rng = np.random.default_rng(2)
        activity = rng.random(400)
        detected = activity < 0.5
        assert logistic_bias(activity, detected)["slope"] < -2.0

    def test_slope_is_per_standard_deviation(self):
        """Rescaling activity must not change the standardised slope."""
        rng = np.random.default_rng(3)
        activity = rng.random(500)
        detected = rng.random(500) < activity
        a = logistic_bias(activity, detected)["slope"]
        b = logistic_bias(activity * 1000, detected)["slope"]
        assert a == pytest.approx(b, rel=1e-6)

    def test_all_detected_is_not_identifiable(self):
        fit = logistic_bias(np.arange(10.0), np.ones(10, dtype=bool))
        assert np.isnan(fit["slope"])
        assert fit["detection_rate"] == 1.0

    def test_none_detected_is_not_identifiable(self):
        assert np.isnan(logistic_bias(np.arange(10.0),
                                      np.zeros(10, dtype=bool))["slope"])

    def test_constant_activity_is_not_identifiable(self):
        detected = np.array([True, False, True, False])
        assert np.isnan(logistic_bias(np.ones(4), detected)["slope"])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="entries"):
            logistic_bias(np.arange(5.0), np.ones(3, dtype=bool))

    def test_reports_n_and_rate(self):
        activity = np.arange(20.0)
        detected = activity > 9
        fit = logistic_bias(activity, detected)
        assert fit["n"] == 20
        assert fit["detection_rate"] == pytest.approx(0.5)


class TestConfoundAdjustment:
    """Adjusting the activity slope for how visible a neuron is.

    A detector that reads only morphology still looks activity-biased,
    because the cells it misses are small and dim and small dim cells fire
    less. Without this adjustment that confound is indistinguishable from a
    genuine activity dependence, which is the whole of H3.
    """

    @staticmethod
    def planted(seed=0, n=4000, activity_effect=0.0, size_effect=1.5):
        rng = np.random.default_rng(seed)
        size = rng.normal(0, 1, n)
        # Activity is driven by size, which is what creates the confound.
        activity = 1.2 * size + rng.normal(0, 1, n)
        logit = 0.2 + size_effect * size + activity_effect * activity
        detected = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))
        return activity, detected, size

    def test_confound_alone_collapses_to_zero(self):
        activity, detected, size = self.planted(activity_effect=0.0)
        assert logistic_bias(activity, detected)["slope"] > 0.5
        adjusted = logistic_bias(activity, detected, covariates=size)
        assert abs(adjusted["slope"]) < 0.1

    def test_genuine_effect_survives_adjustment(self):
        activity, detected, size = self.planted(activity_effect=1.0)
        adjusted = logistic_bias(activity, detected, covariates=size)
        assert adjusted["slope"] > 0.7

    def test_covariate_coefficient_is_reported(self):
        activity, detected, size = self.planted(size_effect=1.5)
        fit = logistic_bias(activity, detected, covariates=size)
        assert len(fit["covariate_slopes"]) == 1
        assert fit["covariate_slopes"][0] > 0.5

    def test_no_covariates_reports_an_empty_list(self):
        activity, detected, _ = self.planted()
        assert logistic_bias(activity, detected)["covariate_slopes"] == []

    def test_several_covariates(self):
        activity, detected, size = self.planted(activity_effect=1.0)
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 1, activity.size)
        fit = logistic_bias(activity, detected,
                            covariates=np.column_stack([size, noise]))
        assert len(fit["covariate_slopes"]) == 2
        # The irrelevant column must come out near zero.
        assert abs(fit["covariate_slopes"][1]) < 0.15

    def test_constant_covariate_is_dropped_not_fatal(self):
        """A constant column is collinear with the intercept."""
        activity, detected, _ = self.planted(activity_effect=1.0)
        fit = logistic_bias(activity, detected,
                            covariates=np.ones(activity.size))
        assert fit["converged"]
        assert fit["covariate_slopes"] == []

    def test_mismatched_length_raises(self):
        activity, detected, size = self.planted(n=50)
        with pytest.raises(ValueError, match="covariates have"):
            logistic_bias(activity, detected, covariates=size[:10])

    def test_more_columns_than_neurons_is_refused(self):
        """Unidentified, not merely imprecise."""
        activity = np.arange(4.0)
        detected = np.array([True, False, True, False])
        fit = logistic_bias(activity, detected,
                            covariates=np.column_stack([activity] * 4))
        assert not fit["converged"]
        assert np.isnan(fit["slope"])

    def test_one_dimensional_covariate_accepted(self):
        activity, detected, size = self.planted()
        assert logistic_bias(activity, detected,
                             covariates=size).get("covariate_slopes")
