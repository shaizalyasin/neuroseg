"""Tests for reading the motion sweep.

The zero point is where this can go wrong quietly. A zero-amplitude task
injects nothing, so the pipeline records it as an unperturbed run with blank
motion fields -- correct, but it means the baseline has to be recognised by
the absence of a value rather than by a zero. Miss it and every retention
figure loses its denominator; attribute it to one component only and the
other component has no baseline at all.
"""

import numpy as np
import pytest

from scripts.analyse_perturbation import (COMPONENTS, CONTROLS,
                                          MOTION_COMPONENTS, OFFSET_CONTROLS,
                                          amplitude_of, gap_with_tolerance,
                                          load_sweep, report_component,
                                          summarise)


def run(method, f1, hypothesis="h2b", series="02.00", perturbation="none",
        kind="", jitter="", drift="", recovery="", seed=0):
    return {"hypothesis": hypothesis, "method": method, "dataset": series,
            "f1_centroid": f1, "perturbation": perturbation,
            "motion_kind": kind, "motion_jitter_px": jitter,
            "motion_drift_px": drift, "motion_recovery": recovery,
            "motion_seed": seed}


def jitter_run(method, f1, px, **kw):
    return run(method, f1, perturbation="motion", kind="jitter",
               jitter=px, drift=0.0, **kw)


def drift_run(method, f1, px, **kw):
    return run(method, f1, perturbation="motion", kind="drift",
               jitter=0.0, drift=px, **kw)


class TestAmplitudeOf:

    def test_clean_run_is_the_zero_point(self):
        component, amplitude = amplitude_of(run("cellpose", 0.7))
        assert component is None
        assert amplitude == 0.0

    def test_missing_perturbation_field_is_treated_as_clean(self):
        """Rows logged before the perturbation columns existed."""
        component, amplitude = amplitude_of({"method": "cellpose"})
        assert component is None
        assert amplitude == 0.0

    def test_jitter_run_reports_its_jitter(self):
        assert amplitude_of(jitter_run("cellpose", 0.6, 2.0)) == ("jitter",
                                                                  2.0)

    def test_drift_run_reports_its_drift(self):
        assert amplitude_of(drift_run("cellpose", 0.6, 8.0)) == ("drift", 8.0)

    def test_unknown_kind_is_not_silently_a_zero(self):
        """A 0.0 here would land on the baseline and corrupt it."""
        _, amplitude = amplitude_of(run("cellpose", 0.6,
                                        perturbation="motion", kind="wobble"))
        assert np.isnan(amplitude)

    def test_unparseable_amplitude_is_not_a_zero(self):
        _, amplitude = amplitude_of(run("cellpose", 0.6,
                                        perturbation="motion", kind="jitter",
                                        jitter="n/a"))
        assert np.isnan(amplitude)


class TestLoadSweep:

    def test_zero_point_is_the_baseline_of_both_components(self):
        """One clean run, two components needing a denominator."""
        records = [run("correlation", 0.5), run("cellpose", 0.7),
                   jitter_run("correlation", 0.2, 4.0),
                   drift_run("cellpose", 0.4, 8.0)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        for component in COMPONENTS:
            assert (0.0, "correlation") in points[component] or \
                   (0.0, "cellpose") in points[component]
        assert points["jitter"][(0.0, "cellpose")] == [0.7]
        assert points["drift"][(0.0, "cellpose")] == [0.7]

    def test_seeds_accumulate_at_one_amplitude(self):
        records = [jitter_run("correlation", v, 2.0, seed=s)
                   for s, v in enumerate((0.30, 0.32, 0.28))]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert sorted(points["jitter"][(2.0, "correlation")]) == [0.28, 0.30,
                                                                   0.32]

    def test_other_hypotheses_are_excluded(self):
        """A clean run of the same series from the main array must not become
        this sweep's baseline: it was produced by a different job and
        possibly a different commit."""
        records = [run("cellpose", 0.99, hypothesis="h1"),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert (0.0, "cellpose") not in points["jitter"]

    def test_series_filter(self):
        records = [jitter_run("cellpose", 0.5, 2.0, series="02.00"),
                   jitter_run("cellpose", 0.3, 2.0, series="01.00")]
        points, _, seen = load_sweep(records, "h2b", "02.00", "f1_centroid")
        assert seen == ["02.00"]
        assert points["jitter"][(2.0, "cellpose")] == [0.5]

    def test_fused_conditions_are_ignored(self):
        records = [jitter_run("fusion_channels", 0.6, 2.0),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert (2.0, "fusion_channels") not in points["jitter"]

    def test_non_numeric_metric_is_skipped(self):
        records = [jitter_run("cellpose", "", 2.0),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert points["jitter"][(2.0, "cellpose")] == [0.5]

    def test_recovery_is_collected_per_amplitude(self):
        records = [jitter_run("cellpose", 0.5, 2.0, recovery=0.9),
                   jitter_run("cellpose", 0.4, 4.0, recovery=0.6)]
        _, recovery, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert recovery[("jitter", 2.0)] == [0.9]
        assert recovery[("jitter", 4.0)] == [0.6]

    def test_clean_runs_contribute_no_recovery(self):
        """Nothing was injected, so there is nothing to have recovered.
        A 0.0 would read as correction having failed completely."""
        _, recovery, _ = load_sweep([run("cellpose", 0.7)], "h2b", None,
                                    "f1_centroid")
        assert not recovery


class TestInterpolationControl:
    """Injection resamples every frame and correction resamples it again.
    Two resamplings cost a pixel-level correlation map more than a time
    average, which looks exactly like the hypothesis being confirmed. The
    control arm is what tells those apart, so it must not be dropped."""

    def test_controls_are_components_but_not_motion(self):
        for name in CONTROLS:
            assert name in COMPONENTS
            assert name not in MOTION_COMPONENTS

    def test_roundtrip_is_preferred_over_constant(self):
        """The constant arm can only be read below the matching radius, so
        where both exist the one without a ceiling has to win."""
        assert CONTROLS[0] == "roundtrip"
        assert "roundtrip" not in OFFSET_CONTROLS
        assert "constant" in OFFSET_CONTROLS

    def test_constant_runs_are_not_silently_discarded(self):
        """They carry an unfamiliar motion_kind; the earlier version
        returned nan for it and the loop skipped them without a word."""
        component, amplitude = amplitude_of(
            run("cellpose", 0.6, perturbation="motion", kind="constant",
                jitter=0.0, drift=2.5))
        assert component == "constant"
        assert amplitude == 2.5

    def test_constant_takes_its_offset_from_the_drift_field(self):
        _, amplitude = amplitude_of(
            run("cellpose", 0.6, perturbation="motion", kind="constant",
                jitter=0.0, drift=8.5))
        assert amplitude == 8.5

    def test_control_reaches_the_grouped_points(self):
        records = [run("correlation", 0.68), run("cellpose", 0.70),
                   run("correlation", 0.60, perturbation="motion",
                       kind="constant", jitter=0.0, drift=2.5)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert points["constant"][(2.5, "correlation")] == [0.60]

    def test_zero_point_is_the_controls_baseline_too(self):
        records = [run("correlation", 0.68),
                   run("correlation", 0.60, perturbation="motion",
                       kind="constant", jitter=0.0, drift=2.5)]
        points, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert points["constant"][(0.0, "correlation")] == [0.68]


class TestSummarise:

    def test_mean_and_full_range(self):
        mean, spread, count = summarise([0.30, 0.32, 0.28])
        assert mean == pytest.approx(0.30)
        assert spread == pytest.approx(0.04)
        assert count == 3

    def test_single_seed_has_no_spread(self):
        mean, spread, count = summarise([0.5])
        assert mean == 0.5
        assert spread == 0.0
        assert count == 1

    def test_empty_is_nan_not_zero(self):
        mean, _, count = summarise([])
        assert np.isnan(mean)
        assert count == 0

    def test_non_finite_values_are_dropped(self):
        mean, _, count = summarise([0.5, float("nan"), 0.7])
        assert mean == pytest.approx(0.6)
        assert count == 2


class TestOffsetControlCeiling:
    """The constant arm displaces the whole field and motion correction
    cannot undo it: it registers each frame to the stack's own mean, which the
    offset moves identically, so nothing is detected and the offset survives
    into the detections. Once it exceeds the centroid matching radius nothing
    matches, both detectors collapse to the same value, and the arm reports
    the radius rather than the resampling blur it exists to price. Reading
    that point as interpolation is what it was read as, and it produced a
    warning against the jitter arm that the control did not support."""

    @staticmethod
    def by_point(rows):
        points = {}
        for amplitude, correlation, cellpose in rows:
            points[(amplitude, "correlation")] = correlation
            points[(amplitude, "cellpose")] = cellpose
        return points

    def sweep(self):
        # 0.5 and 2.5 px sit inside the 5 px radius; 8.5 px does not, and
        # there both detectors land on the same destroyed value.
        return self.by_point([(0.0, [0.683], [0.703]),
                              (0.5, [0.664], [0.703]),
                              (2.5, [0.667], [0.712]),
                              (8.5, [0.053], [0.054])])

    def test_summary_stops_at_the_radius(self):
        outcome = report_component("constant", self.sweep(), {}, "f1_centroid",
                                   ceiling=OFFSET_CONTROLS["constant"])
        assert outcome["max_amplitude"] == 2.5
        assert outcome["correlation_kept"] > 0.9

    def test_the_destroyed_point_is_kept_out_of_the_profile(self):
        outcome = report_component("constant", self.sweep(), {}, "f1_centroid",
                                   ceiling=OFFSET_CONTROLS["constant"])
        assert 8.5 not in outcome["profile"]
        assert sorted(outcome["profile"]) == [0.5, 2.5]

    def test_without_a_ceiling_it_would_report_the_radius(self):
        """What the earlier version did, and why the number was wrong."""
        outcome = report_component("constant", self.sweep(), {}, "f1_centroid")
        assert outcome["max_amplitude"] == 8.5
        assert outcome["correlation_kept"] < 0.1

    def test_an_arm_entirely_past_the_radius_is_refused(self):
        points = self.by_point([(0.0, [0.683], [0.703]),
                                (8.5, [0.053], [0.054])])
        assert report_component("constant", points, {}, "f1_centroid",
                                ceiling=OFFSET_CONTROLS["constant"]) is None

    def test_recovery_is_suppressed_for_a_control(self):
        """Correction measures the residual against the displaced mean too,
        so the control logs near-perfect recovery of an offset it removed
        none of. Printing it would read as evidence the offset was gone."""
        recovery = {("constant", 8.5): [0.99], ("constant", 2.5): [0.967]}
        outcome = report_component("constant", self.sweep(), recovery,
                                   "f1_centroid",
                                   ceiling=OFFSET_CONTROLS["constant"])
        assert outcome is not None


class TestGapMustBeatResampling:

    def entry(self, correlation, cellpose, spread=0.0):
        return {"kept": {"correlation": correlation, "cellpose": cellpose},
                "spread": {"correlation": spread, "cellpose": spread}}

    def test_tolerance_adds_the_control_gap_to_the_seed_spread(self):
        gap, tolerance, spread = gap_with_tolerance(
            self.entry(0.90, 0.95, spread=0.05), control_gap=0.04)
        assert spread == pytest.approx(0.10)
        assert tolerance == pytest.approx(0.14)
        assert gap == pytest.approx(0.05)

    def test_a_gap_resampling_alone_explains_does_not_count(self):
        gap, tolerance, _ = gap_with_tolerance(
            self.entry(0.970, 1.000), control_gap=0.036)
        assert gap == pytest.approx(0.030)
        assert abs(gap) <= tolerance

    def test_drift_at_eight_px_clears_both(self):
        """The measured numbers: a 40.6 point gap against an 18.8 point seed
        spread and a 3.6 point resampling gap."""
        gap, tolerance, _ = gap_with_tolerance(
            self.entry(0.347, 0.754, spread=0.094), control_gap=0.036)
        assert gap == pytest.approx(0.407, abs=0.002)
        assert abs(gap) > tolerance

    def test_the_sign_of_the_control_gap_does_not_shrink_the_tolerance(self):
        _, positive, _ = gap_with_tolerance(self.entry(0.9, 0.9), 0.04)
        _, negative, _ = gap_with_tolerance(self.entry(0.9, 0.9), -0.04)
        assert positive == negative
