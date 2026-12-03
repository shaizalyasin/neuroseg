"""Tests for src/data_preprocessing.py"""

import numpy as np
import pytest

from src.data_preprocessing import (
    baseline_floor,
    compute_dff,
    dff_window_frames,
    frame_displacements,
    motion_correct,
    preprocess,
    subtract_background,
)


class TestDffWindowFrames:
    """The window is given in seconds, so the same setting must mean
    the same duration at every frame rate."""

    def test_converts_with_rate(self):
        assert dff_window_frames(4.0, 8.0) == 32
        assert dff_window_frames(4.0, 7.5) == 30
        assert dff_window_frames(4.0, 3.0) == 12

    def test_rates_differ(self):
        """04.01 at 3 Hz must not get the same frame count as an 8 Hz set."""
        assert dff_window_frames(4.0, 3.0) != dff_window_frames(4.0, 8.0)

    def test_minimum_two_frames(self):
        assert dff_window_frames(0.01, 1.0) == 2


class TestMotionCorrect:

    def test_output_shape(self):
        stack = np.random.randn(10, 20, 20).astype(np.float32)
        assert motion_correct(stack).shape == stack.shape

    def test_invalid_reference(self):
        stack = np.random.randn(5, 10, 10).astype(np.float32)
        with pytest.raises(ValueError, match="Unknown reference"):
            motion_correct(stack, reference="median")

    def test_recovers_a_known_shift(self):
        rng = np.random.default_rng(0)
        base = np.zeros((32, 32), dtype=np.float32)
        base[12:20, 12:20] = 10.0
        base += rng.standard_normal((32, 32)).astype(np.float32) * 0.1

        stack = np.stack([base, np.roll(base, 3, axis=0)])
        corrected = motion_correct(stack, reference="first")

        # The rolled frame should end up closer to the reference than it was.
        before = np.abs(stack[1] - base).mean()
        after = np.abs(corrected[1] - base).mean()
        assert after < before


class TestFrameDisplacements:
    """Used to pick the stillest recording for the H2 motion sweep."""

    def test_shape(self):
        stack = np.random.randn(8, 16, 16).astype(np.float32)
        assert frame_displacements(stack).shape == (8, 2)

    def test_detects_a_known_shift(self):
        base = np.zeros((32, 32), dtype=np.float32)
        base[12:20, 12:20] = 10.0
        stack = np.stack([base, np.roll(base, 4, axis=1)])
        shifts = frame_displacements(stack, reference="first")
        assert abs(abs(shifts[1, 1]) - 4) < 0.5


class TestSubtractBackground:

    def test_output_shape(self):
        stack = np.random.randn(5, 30, 30).astype(np.float32)
        assert subtract_background(stack, sigma=5).shape == stack.shape

    def test_removes_a_constant_offset(self):
        stack = np.ones((3, 40, 40), dtype=np.float32) * 50.0
        result = subtract_background(stack, sigma=10)
        assert np.abs(result).max() < 1.0

    def test_in_place_writes_into_input(self):
        stack = np.random.randn(3, 20, 20).astype(np.float32) + 10
        result = subtract_background(stack, sigma=5, in_place=True)
        assert result is stack

    def test_not_in_place_leaves_input_alone(self):
        stack = (np.random.randn(3, 20, 20).astype(np.float32) + 10)
        original = stack.copy()
        subtract_background(stack, sigma=5, in_place=False)
        assert np.array_equal(stack, original)


class TestBaselineFloor:

    def test_taken_from_positive_values(self):
        baseline = np.array([[0.0, 0.0], [10.0, 20.0]], dtype=np.float32)
        assert baseline_floor(baseline) > 0

    def test_all_zero_baseline(self):
        assert baseline_floor(np.zeros((4, 4), dtype=np.float32)) == 1.0


class TestComputeDff:

    def test_output_shape(self):
        stack = np.random.randn(20, 10, 10).astype(np.float32) + 100
        assert compute_dff(stack, rate_hz=8.0, window_seconds=1.0).shape == stack.shape

    def test_constant_signal_is_zero(self):
        stack = np.ones((20, 10, 10), dtype=np.float32) * 100
        assert np.abs(compute_dff(stack, rate_hz=8.0, window_seconds=1.0)).max() < 1e-5

    def test_not_clipped_by_default(self):
        """Clipping at [-1, 20] destroyed the peak amplitudes H3 measures."""
        stack = np.ones((20, 10, 10), dtype=np.float32) * 100
        stack[10] = 100000.0
        # A 1000-fold transient is far outside anything real, so the
        # collapsing-baseline warning firing here is the guard working.
        with pytest.warns(UserWarning, match="99th percentile"):
            result = compute_dff(stack, rate_hz=8.0, window_seconds=1.0)
        assert result.max() > 20.0

    def test_clip_when_asked(self):
        stack = np.ones((20, 10, 10), dtype=np.float32) * 100
        stack[10] = 100000.0
        result = compute_dff(stack, rate_hz=8.0, window_seconds=1.0,
                            clip=(-1.0, 20.0))
        assert result.max() <= 20.0
        assert result.min() >= -1.0

    def test_survives_zero_baseline_pixels(self):
        """The 10th percentile of raw Neurofinder pixels is often exactly 0."""
        stack = np.zeros((20, 8, 8), dtype=np.float32)
        stack[:, 4, 4] = 100.0           # one bright pixel
        stack[15, 2, 2] = 500.0          # one transient on a dark pixel
        result = compute_dff(stack, rate_hz=8.0, window_seconds=1.0)
        assert np.isfinite(result).all()

    def test_dark_pixels_do_not_dominate(self):
        """A dark pixel with a small blip must not outrank a real transient."""
        rng = np.random.default_rng(0)
        stack = rng.random((40, 16, 16)).astype(np.float32) * 2
        stack[:, 8, 8] += 100.0
        stack[20, 8, 8] += 50.0
        result = compute_dff(stack, rate_hz=8.0, window_seconds=1.0)
        assert np.percentile(result, 99) < 50

    def test_in_place_writes_into_input(self):
        stack = np.random.randn(20, 8, 8).astype(np.float32) + 100
        result = compute_dff(stack, rate_hz=8.0, window_seconds=1.0, in_place=True)
        assert result is stack

    def test_not_in_place_by_default(self):
        stack = np.random.randn(20, 8, 8).astype(np.float32) + 100
        original = stack.copy()
        compute_dff(stack, rate_hz=8.0, window_seconds=1.0)
        assert np.array_equal(stack, original)

    def test_unknown_baseline_mode(self):
        stack = np.ones((10, 5, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="Unknown baseline mode"):
            compute_dff(stack, rate_hz=8.0, window_seconds=1.0,
                        baseline="rolling")

    def test_global_baseline_matches_untiled_percentile(self):
        rng = np.random.default_rng(2)
        stack = rng.random((30, 70, 90)).astype(np.float32) * 100 + 50
        result = compute_dff(stack, baseline="global")

        expected_baseline = np.percentile(stack, 10.0, axis=0)
        floor = baseline_floor(expected_baseline)
        expected_baseline = np.maximum(expected_baseline, floor)
        expected = (stack - expected_baseline) / expected_baseline
        assert np.abs(result - expected).max() < 1e-4


class TestSlidingBaseline:
    """Kept so the change away from it can be measured, not just asserted."""

    def test_requires_rate_and_window(self):
        stack = np.ones((10, 5, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="must not be guessed"):
            compute_dff(stack, baseline="sliding")
        with pytest.raises(ValueError, match="must not be guessed"):
            compute_dff(stack, baseline="sliding", rate_hz=8.0)

    def test_explicit_frames_still_allowed(self):
        stack = np.random.randn(20, 8, 8).astype(np.float32) + 100
        assert compute_dff(stack, baseline="sliding",
                           dff_window=6).shape == stack.shape

    def test_rate_changes_the_window(self):
        rng = np.random.default_rng(1)
        stack = rng.standard_normal((60, 8, 8)).astype(np.float32) * 5 + 100
        slow = compute_dff(stack, baseline="sliding", rate_hz=3.0,
                           window_seconds=4.0)
        # The same 4 s is 32 frames at 8 Hz, over half this 60-frame
        # fixture, so the window-too-long warning is expected here and is
        # itself the rate conversion being applied.
        with pytest.warns(UserWarning, match="more than half the recording"):
            fast = compute_dff(stack, baseline="sliding", rate_hz=8.0,
                               window_seconds=4.0)
        assert not np.allclose(slow, fast)


class TestPreprocess:

    def test_output_is_3d(self):
        stack = np.random.randn(30, 16, 16).astype(np.float32) + 100
        result = preprocess(stack, rate_hz=8.0, do_motion_correct=False,
                            background_stage="none")
        assert result.ndim == 3
        assert result.shape == stack.shape

    def test_edge_crop_zeroes_border(self):
        stack = np.random.randn(20, 20, 20).astype(np.float32) + 100
        result = preprocess(stack, rate_hz=8.0, do_motion_correct=False,
                            background_stage="none", edge_crop=3)
        assert np.all(result[:, :3, :] == 0)
        assert np.all(result[:, -3:, :] == 0)
        assert np.all(result[:, :, :3] == 0)
        assert np.all(result[:, :, -3:] == 0)

    def test_does_not_modify_input_when_steps_disabled(self):
        stack = np.random.randn(20, 12, 12).astype(np.float32) + 100
        original = stack.copy()
        preprocess(stack, rate_hz=8.0, do_motion_correct=False,
                   background_stage="none")
        assert np.array_equal(stack, original)

    def test_does_not_modify_input_with_background_subtraction(self):
        """in_place is only safe on an array preprocess allocated itself."""
        stack = np.random.randn(20, 12, 12).astype(np.float32) + 100
        original = stack.copy()
        preprocess(stack, rate_hz=8.0, do_motion_correct=False,
                   background_stage="after_dff")
        assert np.array_equal(stack, original)

    def test_full_chain_runs(self):
        stack = np.random.randn(20, 16, 16).astype(np.float32) + 100
        result = preprocess(stack, rate_hz=8.0, window_seconds=1.0)
        assert result.shape == stack.shape
        assert np.isfinite(result).all()


class TestDegenerateBaselineGuard:
    """An unsmoothed baseline on photon-starved data produced positive but
    denormal values (9.1e-16 measured), making the floor useless and sending
    dF/F to ~1e18. The floor is anchored to the brightest baseline so a
    collapse stays bounded."""

    def test_floor_is_anchored_to_scale(self):
        baseline = np.zeros((10, 10), dtype=np.float32)
        baseline[0, 0] = 1000.0
        baseline[1, 1] = 1e-15
        floor = baseline_floor(baseline)
        assert floor >= 1000.0 * 1e-3

    def test_degenerate_stack_stays_bounded(self):
        rng = np.random.default_rng(0)
        stack = (rng.random((40, 16, 16)) < 0.8).astype(np.float32) * 0.0
        stack[:, 8, 8] = 1000.0
        stack[5, 2, 2] = 1e-14
        result = compute_dff(stack, baseline="global")
        assert np.isfinite(result).all()
        assert np.abs(result).max() < 1e7


class TestMotionCorrectInPlace:
    """Both evidence paths must see the same corrected data, so main corrects
    once in place and shares the result."""

    def test_in_place_returns_the_same_array(self):
        stack = np.random.randn(6, 16, 16).astype(np.float32)
        assert motion_correct(stack, in_place=True) is stack

    def test_not_in_place_leaves_input_alone(self):
        base = np.zeros((24, 24), dtype=np.float32)
        base[8:16, 8:16] = 10.0
        stack = np.stack([base, np.roll(base, 2, axis=0)])
        original = stack.copy()
        motion_correct(stack, in_place=False)
        assert np.array_equal(stack, original)

    def test_in_place_matches_copying(self):
        base = np.zeros((24, 24), dtype=np.float32)
        base[8:16, 8:16] = 10.0
        stack = np.stack([base, np.roll(base, 2, axis=0),
                          np.roll(base, -1, axis=1)])
        copied = motion_correct(stack.copy(), in_place=False)
        in_place = motion_correct(stack.copy(), in_place=True)
        assert np.abs(copied - in_place).max() < 1e-5

    def test_first_reference_survives_in_place(self):
        """With reference='first' the reference must be copied before frame 0
        is overwritten."""
        base = np.zeros((20, 20), dtype=np.float32)
        base[6:12, 6:12] = 8.0
        stack = np.stack([base, np.roll(base, 3, axis=0)])
        result = motion_correct(stack.copy(), reference="first", in_place=True)
        assert np.abs(result[0] - base).max() < 1e-5
