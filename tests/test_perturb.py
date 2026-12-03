"""Tests for the controlled perturbations behind H2.

The round-trip tests are the ones that matter. A sweep reports its amplitudes
in the units `summarise_motion` uses on the real recordings, so that a result
can be placed against them; if the generator and the measurement disagree,
every amplitude in the sweep is mislabelled and the comparison with real
motion is wrong. These check the two against each other directly.
"""

import numpy as np
import pytest

from scripts.measure_motion import summarise_motion
from src.perturb import (MOTION_KINDS, apply_roundtrip, apply_shifts,
                         recovery_fraction, synthetic_shifts)

N_FRAMES = 400


class TestRoundTrip:
    """What the generator is asked for is what the measurement reports."""

    def test_jitter_is_recovered(self):
        shifts = synthetic_shifts(N_FRAMES, jitter_px=2.0, kind="jitter")
        assert summarise_motion(shifts)["jitter_px"] == pytest.approx(2.0,
                                                                      rel=0.05)

    def test_drift_is_recovered(self):
        shifts = synthetic_shifts(N_FRAMES, drift_px=5.0, kind="drift")
        assert summarise_motion(shifts)["drift_px"] == pytest.approx(5.0,
                                                                     rel=0.05)

    def test_both_components_survive_being_summed(self):
        """Each is calibrated alone, so together they interfere a little."""
        shifts = synthetic_shifts(N_FRAMES, jitter_px=1.5, drift_px=4.0,
                                  kind="both")
        measured = summarise_motion(shifts)
        assert measured["jitter_px"] == pytest.approx(1.5, rel=0.15)
        assert measured["drift_px"] == pytest.approx(4.0, rel=0.15)

    @pytest.mark.parametrize("jitter", [0.5, 2.0, 8.0])
    def test_jitter_scales_across_the_sweep_range(self, jitter):
        shifts = synthetic_shifts(N_FRAMES, jitter_px=jitter, kind="jitter")
        assert summarise_motion(shifts)["jitter_px"] == pytest.approx(
            jitter, rel=0.05)


class TestComponentSeparation:
    """The point of splitting them: one must not smuggle in the other."""

    def test_pure_jitter_does_not_drift(self):
        shifts = synthetic_shifts(N_FRAMES, jitter_px=3.0, kind="jitter")
        assert summarise_motion(shifts)["drift_px"] < 1.0

    def test_pure_drift_is_steady_frame_to_frame(self):
        shifts = synthetic_shifts(N_FRAMES, drift_px=6.0, kind="drift")
        assert summarise_motion(shifts)["jitter_px"] < 0.1

    def test_kind_selects_the_component(self):
        drift_only = synthetic_shifts(N_FRAMES, jitter_px=3.0, drift_px=5.0,
                                      kind="drift")
        assert summarise_motion(drift_only)["jitter_px"] < 0.1

    def test_constant_has_no_relative_motion(self):
        shifts = synthetic_shifts(N_FRAMES, drift_px=4.0, kind="constant")
        measured = summarise_motion(shifts)
        assert measured["jitter_px"] == 0.0
        assert measured["drift_px"] == pytest.approx(0.0, abs=1e-9)
        assert np.linalg.norm(shifts[0]) == pytest.approx(4.0)


class TestDeterminism:

    def test_same_seed_gives_the_same_shifts(self):
        a = synthetic_shifts(N_FRAMES, jitter_px=2.0, drift_px=3.0, seed=7)
        b = synthetic_shifts(N_FRAMES, jitter_px=2.0, drift_px=3.0, seed=7)
        assert np.array_equal(a, b)

    def test_different_seeds_differ(self):
        a = synthetic_shifts(N_FRAMES, jitter_px=2.0, drift_px=3.0, seed=0)
        b = synthetic_shifts(N_FRAMES, jitter_px=2.0, drift_px=3.0, seed=1)
        assert not np.array_equal(a, b)

    def test_seeds_change_direction_not_magnitude(self):
        """Several seeds per amplitude are an error bar, not a sweep."""
        for seed in range(4):
            shifts = synthetic_shifts(N_FRAMES, drift_px=5.0, kind="drift",
                                      seed=seed)
            assert summarise_motion(shifts)["drift_px"] == pytest.approx(
                5.0, rel=0.05)


class TestZeroPoint:
    """A sweep's zero must equal the unperturbed run exactly, not nearly."""

    def test_zero_amplitude_gives_zero_shifts(self):
        shifts = synthetic_shifts(N_FRAMES)
        assert not np.any(shifts)

    def test_zero_shifts_leave_the_stack_untouched(self):
        stack = np.random.default_rng(0).normal(
            10, 1, (8, 16, 16)).astype(np.float32)
        out = apply_shifts(stack, np.zeros((8, 2)))
        assert np.array_equal(out, stack)

    def test_zero_shifts_do_not_resample(self):
        """Resampling a frame blurs it, so the zero point must skip it."""
        stack = np.zeros((4, 16, 16), dtype=np.float32)
        stack[:, 8, 8] = 1.0
        out = apply_shifts(stack, np.zeros((4, 2)))
        assert out[:, 8, 8].min() == 1.0


class TestApplyShifts:

    @staticmethod
    def spot_stack(n_frames=6):
        stack = np.zeros((n_frames, 32, 32), dtype=np.float32)
        stack[:, 16, 16] = 100.0
        return stack

    def test_integer_shift_moves_the_image(self):
        stack = self.spot_stack()
        shifts = np.tile([3.0, -2.0], (stack.shape[0], 1))
        out = apply_shifts(stack, shifts)
        assert out[0, 19, 14] == pytest.approx(100.0, rel=1e-3)

    def test_each_frame_gets_its_own_shift(self):
        stack = self.spot_stack(3)
        shifts = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]])
        out = apply_shifts(stack, shifts)
        for frame, expected_row in zip(out, (16, 20, 24), strict=True):
            assert np.unravel_index(frame.argmax(), frame.shape)[0] == \
                expected_row

    def test_in_place_writes_into_the_input(self):
        stack = self.spot_stack()
        shifts = np.tile([2.0, 0.0], (stack.shape[0], 1))
        out = apply_shifts(stack, shifts, in_place=True)
        assert out is stack
        assert np.unravel_index(stack[0].argmax(), stack[0].shape)[0] == 18

    def test_not_in_place_leaves_the_input_alone(self):
        stack = self.spot_stack()
        original = stack.copy()
        apply_shifts(stack, np.tile([2.0, 0.0], (stack.shape[0], 1)))
        assert np.array_equal(stack, original)

    def test_wrong_shift_count_is_refused(self):
        with pytest.raises(ValueError, match="one"):
            apply_shifts(self.spot_stack(6), np.zeros((5, 2)))

    def test_two_dimensional_input_is_refused(self):
        with pytest.raises(ValueError, match="stack"):
            apply_shifts(np.zeros((16, 16)), np.zeros((16, 2)))

    def test_edges_do_not_become_zero(self):
        """mode='nearest' matches motion_correct; a zero border would read as
        empty tissue and change what the detectors see at the rim."""
        stack = np.full((3, 16, 16), 7.0, dtype=np.float32)
        out = apply_shifts(stack, np.tile([5.0, 5.0], (3, 1)))
        assert out.min() == pytest.approx(7.0)


class TestArgumentChecking:

    def test_unknown_kind_is_refused(self):
        with pytest.raises(ValueError, match="kind"):
            synthetic_shifts(10, jitter_px=1.0, kind="wobble")

    def test_negative_amplitude_is_refused(self):
        with pytest.raises(ValueError, match="negative"):
            synthetic_shifts(10, jitter_px=-1.0)

    def test_empty_recording_is_refused(self):
        with pytest.raises(ValueError, match="frame"):
            synthetic_shifts(0, jitter_px=1.0)

    def test_single_frame_has_no_jitter_to_scale(self):
        shifts = synthetic_shifts(1, jitter_px=2.0, kind="jitter")
        assert shifts.shape == (1, 2)

    def test_every_kind_runs(self):
        for kind in MOTION_KINDS:
            shifts = synthetic_shifts(50, jitter_px=1.0, drift_px=1.0,
                                      kind=kind)
            assert shifts.shape == (50, 2)
            assert np.isfinite(shifts).all()


class TestRecoveryFraction:
    """Turns a degradation curve into something readable: whether correction
    held or broke down."""

    def test_perfect_recovery_is_one(self):
        injected = synthetic_shifts(100, jitter_px=2.0, kind="jitter")
        assert recovery_fraction(injected, np.zeros_like(injected)) == \
            pytest.approx(1.0)

    def test_no_recovery_is_zero(self):
        injected = synthetic_shifts(100, jitter_px=2.0, kind="jitter")
        assert recovery_fraction(injected, injected) == pytest.approx(0.0)

    def test_partial_recovery_sits_between(self):
        injected = synthetic_shifts(100, jitter_px=2.0, kind="jitter")
        assert recovery_fraction(injected, injected * 0.25) == \
            pytest.approx(0.75)

    def test_nothing_injected_is_undefined_not_perfect(self):
        """Reporting 1.0 would claim correction fixed motion that was never
        there."""
        zeros = np.zeros((10, 2))
        assert np.isnan(recovery_fraction(zeros, zeros))

    def test_shape_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="mismatch"):
            recovery_fraction(np.zeros((10, 2)), np.zeros((9, 2)))


class TestRoundtripControl:
    """The control the constant arm cannot be above the matching radius.

    A motion arm resamples each frame twice, once injecting and once
    correcting, and that alone costs the detectors something. Pricing it
    needs a stack put through the same two resamplings with no motion left
    and no offset from the ground truth, which is what applying a
    displacement and then its negative gives."""

    @staticmethod
    def stack(n_frames=24, size=96):
        """Blobs on a background, not white noise. Phase correlation needs
        structure to lock onto, and so does the pipeline."""
        rng = np.random.default_rng(0)
        grid = np.arange(size)
        base = np.full((size, size), 100.0)
        for _ in range(12):
            cy, cx = rng.integers(12, size - 12, size=2)
            radius = rng.uniform(3.0, 6.0)
            distance = ((grid[:, None] - cy) ** 2
                        + (grid[None, :] - cx) ** 2) / (2 * radius ** 2)
            base += 400.0 * np.exp(-distance)
        return np.repeat(base[None].astype(np.float32), n_frames, axis=0)

    def test_kind_is_offered(self):
        assert "roundtrip" in MOTION_KINDS

    def test_it_returns_the_drift_arms_ramp(self):
        """So the control resamples with the same subpixel phases as the arm
        it is pricing, rather than phases of its own."""
        ramp = synthetic_shifts(500, drift_px=8.0, kind="roundtrip", seed=1)
        drift = synthetic_shifts(500, drift_px=8.0, kind="drift", seed=1)
        np.testing.assert_allclose(ramp, drift)

    def test_it_round_trips_jitter_too(self):
        """Each motion arm needs a control built from its OWN displacement.
        Jitter draws independent per-frame offsets and drift a ramp along one
        direction; at the same seed the two are uncorrelated, so a drift
        round trip prices nothing about the jitter arm."""
        ramp = synthetic_shifts(500, jitter_px=8.0, kind="roundtrip", seed=1)
        jitter = synthetic_shifts(500, jitter_px=8.0, kind="jitter", seed=1)
        np.testing.assert_allclose(ramp, jitter)

    def test_the_two_arms_controls_are_not_interchangeable(self):
        """Measured at |r| < 0.02. Pairing an arm against the wrong control
        cancels nothing while still shrinking a three-seed range by chance,
        which is how an 8 px jitter row came to look settled."""
        jitter = synthetic_shifts(2000, jitter_px=8.0, kind="jitter", seed=0)
        drift_control = synthetic_shifts(2000, drift_px=8.0,
                                         kind="roundtrip", seed=0)
        correlation = np.corrcoef(jitter.ravel(), drift_control.ravel())[0, 1]
        assert abs(correlation) < 0.05

    def test_the_field_comes_back_to_where_it_started(self):
        """On the original coordinates, so the ground truth still describes
        the frames, at 12 px, well past the 5 px matching radius where the
        constant arm stops being readable. That is the whole point of it."""
        from skimage.registration import phase_cross_correlation
        stack = self.stack()
        shifts = synthetic_shifts(len(stack), drift_px=12.0,
                                  kind="roundtrip", seed=0)
        out = apply_roundtrip(stack, shifts)
        offset, _, _ = phase_cross_correlation(stack.mean(axis=0),
                                               out.mean(axis=0),
                                               upsample_factor=10)
        assert np.linalg.norm(offset) < 0.5

    def test_the_constant_arm_does_not(self):
        """The reason this control exists. A constant offset leaves the field
        displaced by its full amplitude, and motion correction cannot undo it
        because it registers to the stack's own mean, which the offset moves
        identically. Past the 5 px matching radius the arm reports the radius
        rather than the resampling it was meant to price."""
        from skimage.registration import phase_cross_correlation
        from src.data_preprocessing import motion_correct
        from src.evaluate import CENTROID_THRESHOLD_PX
        stack = self.stack()
        shifts = synthetic_shifts(len(stack), drift_px=12.0,
                                  kind="constant", seed=0)
        corrected = motion_correct(apply_shifts(stack, shifts))
        offset, _, _ = phase_cross_correlation(stack.mean(axis=0),
                                               corrected.mean(axis=0),
                                               upsample_factor=10)
        # Every detection lands this far from its labelled centroid, so past
        # the radius none of them match and both detectors fall together.
        assert np.linalg.norm(offset) > CENTROID_THRESHOLD_PX

    def test_it_does_resample_rather_than_doing_nothing(self):
        """A control that silently returned the stack untouched would price
        resampling at zero and quietly licence every motion arm."""
        stack = self.stack()
        shifts = synthetic_shifts(len(stack), drift_px=12.0,
                                  kind="roundtrip", seed=0)
        out = apply_roundtrip(stack, shifts)
        assert not np.array_equal(out, stack)
        assert out.std() < stack.std()

    def test_in_place_matches_the_copy(self):
        shifts = synthetic_shifts(24, drift_px=6.0, kind="roundtrip", seed=0)
        copied = apply_roundtrip(self.stack(), shifts)
        scratch = self.stack()
        in_place = apply_roundtrip(scratch, shifts, in_place=True)
        assert in_place is scratch
        np.testing.assert_allclose(in_place, copied)

    def test_zero_amplitude_is_the_untouched_stack(self):
        """Shared zero point with every other arm: nothing injected has to
        mean nothing resampled, or the sweeps would not share a baseline."""
        stack = self.stack()
        shifts = synthetic_shifts(len(stack), drift_px=0.0,
                                  kind="roundtrip", seed=0)
        assert apply_roundtrip(stack, shifts) is stack

    def test_recovery_is_undefined_rather_than_zero(self):
        """Nothing is left for correction to remove, so there is no fraction
        of it to report. A 0.0 would read as correction having failed."""
        zeros = np.zeros((10, 2))
        assert np.isnan(recovery_fraction(zeros, zeros))
