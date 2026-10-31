"""Tests for src/activity.py"""

import numpy as np
import pytest

from src.activity import (
    count_events,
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
