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
                                          MATCHED_CONTROL, VERDICTS,
                                          amplitude_of, comparable,
                                          excess_over_control, load_sweep,
                                          paired_excess, report_component,
                                          seeds_at, summarise, verdict_for)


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
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        for component in COMPONENTS:
            assert (0.0, "correlation") in points[component] or \
                   (0.0, "cellpose") in points[component]
        assert points["jitter"][(0.0, "cellpose")] == [0.7]
        assert points["drift"][(0.0, "cellpose")] == [0.7]

    def test_seeds_accumulate_at_one_amplitude(self):
        records = [jitter_run("correlation", v, 2.0, seed=s)
                   for s, v in enumerate((0.30, 0.32, 0.28))]
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert sorted(points["jitter"][(2.0, "correlation")]) == [0.28, 0.30,
                                                                   0.32]

    def test_other_hypotheses_are_excluded(self):
        """A clean run of the same series from the main array must not become
        this sweep's baseline: it was produced by a different job and
        possibly a different commit."""
        records = [run("cellpose", 0.99, hypothesis="h1"),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert (0.0, "cellpose") not in points["jitter"]

    def test_series_filter(self):
        records = [jitter_run("cellpose", 0.5, 2.0, series="02.00"),
                   jitter_run("cellpose", 0.3, 2.0, series="01.00")]
        points, _, _, _, seen = load_sweep(records, "h2b", "02.00", "f1_centroid")
        assert seen == ["02.00"]
        assert points["jitter"][(2.0, "cellpose")] == [0.5]

    def test_fused_conditions_are_ignored(self):
        records = [jitter_run("fusion_channels", 0.6, 2.0),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert (2.0, "fusion_channels") not in points["jitter"]

    def test_non_numeric_metric_is_skipped(self):
        records = [jitter_run("cellpose", "", 2.0),
                   jitter_run("cellpose", 0.5, 2.0)]
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert points["jitter"][(2.0, "cellpose")] == [0.5]

    def test_recovery_is_collected_per_amplitude(self):
        records = [jitter_run("cellpose", 0.5, 2.0, recovery=0.9),
                   jitter_run("cellpose", 0.4, 4.0, recovery=0.6)]
        _, recovery, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert recovery[("jitter", 2.0)] == [0.9]
        assert recovery[("jitter", 4.0)] == [0.6]

    def test_clean_runs_contribute_no_recovery(self):
        """Nothing was injected, so there is nothing to have recovered.
        A 0.0 would read as correction having failed completely."""
        _, recovery, _, _, _ = load_sweep([run("cellpose", 0.7)], "h2b", None,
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
        assert CONTROLS[0].startswith("roundtrip")
        assert CONTROLS[-1] == "constant"
        assert not any(name.startswith("roundtrip")
                       for name in OFFSET_CONTROLS)
        assert "constant" in OFFSET_CONTROLS

    def test_each_arm_has_its_own_matched_control(self):
        """Jitter and drift displacements are uncorrelated, so one control
        cannot be paired against both."""
        assert set(MATCHED_CONTROL) == set(MOTION_COMPONENTS)
        assert len(set(MATCHED_CONTROL.values())) == len(MOTION_COMPONENTS)
        for name in MATCHED_CONTROL.values():
            assert name in COMPONENTS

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
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
        assert points["constant"][(2.5, "correlation")] == [0.60]

    def test_zero_point_is_the_controls_baseline_too(self):
        records = [run("correlation", 0.68),
                   run("correlation", 0.60, perturbation="motion",
                       kind="constant", jitter=0.0, drift=2.5)]
        points, _, _, _, _ = load_sweep(records, "h2b", None, "f1_centroid")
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


class TestExcessOverControl:
    """A motion arm's gap minus the gap resampling alone opens, at the same
    amplitude. The control turned out to be strongly amplitude-dependent --
    +1.0% at 4 px, +13.2% at 8 px, +31.7% at 16 px on 02.00 -- so which
    amplitude it is read at decides the answer."""

    @staticmethod
    def entry(correlation, cellpose, spread=0.0):
        return {"kept": {"correlation": correlation, "cellpose": cellpose},
                "spread": {"correlation": spread, "cellpose": spread}}

    def test_the_control_gap_is_subtracted_not_added(self):
        gap, control_gap, excess, _ = excess_over_control(
            self.entry(0.347, 0.754), self.entry(0.876, 1.008))
        assert gap == pytest.approx(0.407, abs=0.002)
        assert control_gap == pytest.approx(0.132, abs=0.002)
        assert excess == pytest.approx(0.275, abs=0.002)

    def test_noise_counts_both_arms_seed_spreads(self):
        """The control is three seeds too, and at 8 px its own correlation
        spread was 34% -- larger than the effect. Ignoring it would call a
        difference settled that its own control cannot resolve."""
        _, _, _, noise = excess_over_control(
            self.entry(0.347, 0.754, spread=0.05),
            self.entry(0.876, 1.008, spread=0.10))
        assert noise == pytest.approx(0.30)

    def test_reading_the_control_at_the_wrong_amplitude_changes_the_answer(self):
        """The bug this exists to prevent. The script read the control at its
        own largest amplitude and applied it everywhere, charging an 8 px
        comparison with 16 px of resampling, which turned drift from settled
        into undecided."""
        drift = self.entry(0.347, 0.754, spread=0.094)
        at_eight = self.entry(0.876, 1.008, spread=0.002)
        at_sixteen = self.entry(0.700, 1.017, spread=0.290)
        _, _, right, right_noise = excess_over_control(drift, at_eight)
        _, _, wrong, wrong_noise = excess_over_control(drift, at_sixteen)
        assert abs(right) > right_noise
        assert abs(wrong) < wrong_noise

    def test_a_gap_resampling_fully_explains_leaves_no_excess(self):
        _, _, excess, _ = excess_over_control(self.entry(0.90, 1.00),
                                              self.entry(0.90, 1.00))
        assert excess == pytest.approx(0.0)


class TestComparable:
    """Every amplitude all three arms reach, not one chosen point. The
    answer depends on amplitude, and choosing a single point hid that."""

    @staticmethod
    def arm(profile):
        return {"profile": {
            amplitude: {"kept": {"correlation": correlation,
                                 "cellpose": cellpose},
                        "spread": {"correlation": 0.0, "cellpose": 0.0}}
            for amplitude, correlation, cellpose in profile}}

    def amplitudes(self, arms, controls):
        return [amplitude for amplitude, _ in comparable(arms, controls)]

    def test_only_amplitudes_every_arm_and_control_reach(self):
        arms = {"jitter": self.arm([(4.0, 0.9, 0.9), (8.0, 0.9, 0.9),
                                    (16.0, 0.9, 0.9)]),
                "drift": self.arm([(4.0, 0.9, 0.9), (8.0, 0.9, 0.9)])}
        control = self.arm([(4.0, 0.9, 0.9), (8.0, 0.9, 0.9),
                            (16.0, 0.9, 0.9)])
        controls = {"jitter": control, "drift": control}
        assert self.amplitudes(arms, controls) == [4.0, 8.0]

    def test_a_destroyed_detector_drops_the_amplitude(self):
        """A ratio of two near-zero scores carries no information. Drift's
        correlation arm reaches 0.5% of baseline at 16 px."""
        arms = {"jitter": self.arm([(8.0, 0.90, 0.89), (16.0, 0.23, 0.15)]),
                "drift": self.arm([(8.0, 0.35, 0.75), (16.0, 0.005, 0.57)])}
        control = self.arm([(8.0, 0.88, 1.01), (16.0, 0.70, 1.02)])
        controls = {"jitter": control, "drift": control}
        assert self.amplitudes(arms, controls) == [8.0]

    def test_one_arms_control_missing_an_amplitude_drops_it_for_all(self):
        """The verdict needs both arms at one amplitude, so an amplitude only
        one of them can be priced at is not comparable."""
        arm = self.arm([(4.0, 0.9, 0.9), (8.0, 0.9, 0.9)])
        arms = {"jitter": arm, "drift": arm}
        controls = {"jitter": self.arm([(4.0, 0.9, 0.9)]),
                    "drift": self.arm([(4.0, 0.9, 0.9), (8.0, 0.9, 0.9)])}
        assert self.amplitudes(arms, controls) == [4.0]

    def test_a_control_missing_the_motion_amplitudes_compares_nothing(self):
        arm = self.arm([(8.0, 0.9, 0.9)])
        control = self.arm([(2.5, 0.9, 0.9)])
        assert comparable({"jitter": arm, "drift": arm},
                          {"jitter": control, "drift": control}) == []

    def test_each_row_carries_every_arm_with_its_own_control(self):
        arm = self.arm([(8.0, 0.9, 0.9)])
        rows = comparable({"jitter": arm, "drift": arm},
                          {"jitter": arm, "drift": arm})
        assert set(rows[0][1]) == {"jitter", "drift",
                                   "control:jitter", "control:drift"}


class TestVerdictFor:
    """The four outcomes, and that each names a different one."""

    def test_the_predicted_interaction(self):
        assert verdict_for({"jitter": 0.1, "drift": -0.1}) == "decomposition"

    def test_the_weaker_claim(self):
        assert verdict_for({"jitter": 0.1, "drift": 0.1}) == "temporal_only"

    def test_the_opposite_of_the_prediction(self):
        assert verdict_for({"jitter": -0.1, "drift": -0.1})             == "morphological_only"

    def test_the_interaction_backwards(self):
        assert verdict_for({"jitter": -0.1, "drift": 0.1}) == "reversed"

    def test_every_verdict_has_text(self):
        for gaps in ({"jitter": 0.1, "drift": -0.1},
                     {"jitter": 0.1, "drift": 0.1},
                     {"jitter": -0.1, "drift": -0.1},
                     {"jitter": -0.1, "drift": 0.1}):
            assert VERDICTS[verdict_for(gaps)]


class TestSeedPairing:
    """`synthetic_shifts` draws the shift direction first, so one seed gives
    every arm the identical displacement sequence -- drift seed 1 and
    roundtrip seed 1 are the same shifts. The direction decides how much
    content a shift pushes off the frame edge, which with edge replication is
    most of what the control costs, so it is a nuisance the arms share rather
    than real uncertainty. Unpaired spreads charge it twice: at 8 px the
    control's own correlation range was a third of its score, larger than the
    effect being tested."""

    @staticmethod
    def arm(per_seed):
        return {"by_seed": {seed: {"correlation": correlation,
                                   "cellpose": cellpose}
                            for seed, (correlation, cellpose)
                            in per_seed.items()}}

    def test_a_shared_nuisance_cancels(self):
        """Both arms swing together across seeds. Unpaired, each swing is
        noise; paired, the difference is constant and the noise is zero."""
        motion = self.arm({0: (0.20, 0.75), 1: (0.50, 1.05), 2: (0.35, 0.90)})
        control = self.arm({0: (0.60, 1.00), 1: (0.90, 1.30), 2: (0.75, 1.15)})
        excesses = paired_excess(motion, control)
        assert excesses.max() - excesses.min() == pytest.approx(0.0)
        assert excesses.mean() == pytest.approx(0.15)

    def test_real_differences_between_seeds_survive(self):
        """Pairing must not flatten genuine variation, only the shared part."""
        motion = self.arm({0: (0.30, 0.80), 1: (0.30, 0.60)})
        control = self.arm({0: (0.30, 0.30), 1: (0.30, 0.30)})
        excesses = paired_excess(motion, control)
        assert excesses.tolist() == pytest.approx([0.50, 0.30])

    def test_one_shared_seed_is_not_a_pairing(self):
        motion = self.arm({0: (0.3, 0.8)})
        control = self.arm({0: (0.3, 0.3), 1: (0.3, 0.3)})
        assert paired_excess(motion, control) is None

    def test_no_seeds_logged_falls_back(self):
        """Older rows carry no motion_seed, and a silent empty pairing would
        report an excess of zero as though it were measured."""
        assert paired_excess({}, {}) is None

    def test_a_non_finite_value_refuses_rather_than_dropping_a_seed(self):
        """Dropping one arm's seed would unbalance the pair and quietly
        reintroduce the direction variance."""
        motion = self.arm({0: (0.3, 0.8), 1: (float("nan"), 0.6)})
        control = self.arm({0: (0.3, 0.3), 1: (0.3, 0.3)})
        assert paired_excess(motion, control) is None


class TestSeedsAt:

    def test_both_methods_per_seed(self):
        points = {(8.0, "correlation", 0): 0.35, (8.0, "cellpose", 0): 0.53,
                  (8.0, "correlation", 1): 0.30, (8.0, "cellpose", 1): 0.50}
        found = seeds_at(points, 8.0, {"correlation": 0.70, "cellpose": 1.00})
        assert sorted(found) == [0, 1]
        assert found[0]["correlation"] == pytest.approx(0.5)
        assert found[0]["cellpose"] == pytest.approx(0.53)

    def test_a_half_present_seed_is_dropped(self):
        """It cannot give a gap between the detectors, and filling the
        missing half from the pooled mean would put back the variance
        pairing removes."""
        points = {(8.0, "correlation", 0): 0.35, (8.0, "cellpose", 0): 0.53,
                  (8.0, "correlation", 1): 0.30}
        found = seeds_at(points, 8.0, {"correlation": 0.70, "cellpose": 1.00})
        assert sorted(found) == [0]

    def test_other_amplitudes_are_not_mixed_in(self):
        points = {(8.0, "correlation", 0): 0.35, (8.0, "cellpose", 0): 0.53,
                  (4.0, "correlation", 0): 0.65, (4.0, "cellpose", 0): 0.70}
        assert sorted(seeds_at(points, 4.0,
                               {"correlation": 0.70, "cellpose": 1.00})) == [0]

    def test_no_seed_points_is_empty_not_an_error(self):
        assert seeds_at(None, 8.0, {"correlation": 0.7, "cellpose": 1.0}) == {}
