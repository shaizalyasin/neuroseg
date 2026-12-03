"""Preprocessing chain, frozen across all conditions.

Order is motion correction, then dF/F, then background subtraction.
Time-based parameters are given in seconds and converted using the recording's
frame rate from info.json: a fixed frame count means different things at 3, 7
and 8 Hz.
"""
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, shift, uniform_filter1d
from skimage.registration import phase_cross_correlation
from tqdm import tqdm

from src.data_loading import subsample_for_stats

DFF_WINDOW_SECONDS = 4.0
BACKGROUND_SIGMA_PX = 50.0
BACKGROUND_STAGE = "after_dff"
EDGE_CROP_PX = 5


def motion_correct(stack: np.ndarray, reference: str = "mean",
                   in_place: bool = False) -> np.ndarray:
    """Align every frame to a reference using phase cross correlation.

    Parameters
    stack : np.ndarray
        Input array of shape (T, H, W).
    reference : str
        How to compute the reference image: 'mean' or 'first'.
    in_place : bool
        Write corrected frames back into `stack` instead of allocating a
        second one, which at 8000 x 512 x 512 float32 saves ~8 GB. Safe
        because the reference image is computed up front and each frame is
        shifted into a temporary before being written back.

    Returns
    np.ndarray
        Motion-corrected stack of shape (T, H, W).
    """

    if reference == "mean":
        ref_image = np.mean(stack, axis=0)
    elif reference == "first":
        ref_image = stack[0].copy()
    else:
        raise ValueError(f"Unknown reference type: {reference}")

    corrected = stack if in_place else np.empty_like(stack)

    for i in tqdm(range(stack.shape[0]), desc="Motion correction"):
        # shift, error, phase_diff
        detected_shift, _, _ = phase_cross_correlation(
            ref_image, stack[i], upsample_factor=10
        )
        corrected[i] = shift(stack[i], detected_shift, mode="nearest")

    return corrected


def frame_displacements(stack: np.ndarray, reference: str = "mean") -> np.ndarray:
    """Per-frame displacement from the reference, in pixels.

    Used to pick the stillest recording as the base for the H2 motion sweep,
    since the metadata does not report motion.

    Returns
    -------
    np.ndarray
        (T, 2) array of (dy, dx) shifts.
    """
    ref_image = np.mean(stack, axis=0) if reference == "mean" else stack[0]
    shifts = np.zeros((stack.shape[0], 2), dtype=np.float64)
    for i in tqdm(range(stack.shape[0]), desc="Measuring motion"):
        detected, _, _ = phase_cross_correlation(ref_image, stack[i],
                                                 upsample_factor=10)
        shifts[i] = detected
    return shifts


def subtract_background(stack: np.ndarray, sigma: float = BACKGROUND_SIGMA_PX,
                        in_place: bool = False) -> np.ndarray:
    """Remove slow spatial background using Gaussian blur subtraction.

    Parameters
    stack : np.ndarray
        Input array of shape (T, H, W).
    sigma : float
        Standard deviation of the Gaussian kernel.
    in_place : bool
        Write into `stack` instead of allocating a second full stack. At
        512x512 a full float32 copy of a Neurofinder recording is ~8 GB.

    Returns
    np.ndarray
        Background-subtracted stack.
    """

    result = stack if in_place else np.empty_like(stack)

    for i in tqdm(range(stack.shape[0]), desc="Background subtraction"):
        background = gaussian_filter(stack[i], sigma=sigma)
        result[i] = stack[i] - background

    return result


def dff_window_frames(window_seconds: float, rate_hz: float) -> int:
    """Convert a baseline window in seconds to frames for a given rate.

    Only used by the sliding baseline. The default global baseline has no
    window, but the conversion stays here because the sliding mode is kept
    for comparison and must still be specified in seconds.
    """
    frames = int(round(window_seconds * rate_hz))
    return max(frames, 2)


def baseline_floor(baseline: np.ndarray, quantile: float = 1.0,
                   max_fraction: float = 1e-3) -> float:
    """Smallest baseline value worth dividing by.

    Normally the low end of the *positive* baselines present, so the floor
    sits on the scale of real dim-pixel fluorescence rather than being an
    arbitrary fraction of the brightest pixel.

    The `max_fraction` term is a guard against a degenerate baseline. When the
    baseline collapses, its positive values can themselves be denormal, and a
    floor of 9.1e-16 was measured on an unsmoothed baseline, which sent dF/F
    to ~1e18. Anchoring to the brightest baseline keeps the floor on the scale
    of real fluorescence no matter how bad the low end gets. It is a safety
    net, not the fix: the fix is to smooth before taking the percentile.
    """
    positive = baseline[baseline > 0]
    if positive.size == 0:
        return 1.0
    low = float(np.percentile(positive, quantile))
    guard = float(baseline.max()) * max_fraction
    return max(low, guard)


def _global_baseline(stack: np.ndarray, percentile: float,
                     smooth_frames: int = 1, tile: int = 64) -> np.ndarray:
    """Per-pixel baseline over the whole recording, computed in tiles.

    With `smooth_frames > 1` each pixel's time series is averaged over that
    many frames before the percentile is taken. This is what makes a low
    percentile usable on photon-starved data: 24.6% of raw Neurofinder values
    are exactly 0, so the unsmoothed 10th percentile is 0 for 97% of pixels.
    Averaging over about a second lifts the resting level above the shot-noise
    zeros while still sitting below the transients.

    Tiled because `np.percentile` along the time axis copies its input, so
    taking it over a whole 8000 x 512 x 512 stack would allocate another
    ~8 GB. Smoothing runs along time only, so tiling in space is exact.
    """
    T, H, W = stack.shape
    baseline = np.empty((H, W), dtype=np.float32)
    starts = [(y, x) for y in range(0, H, tile) for x in range(0, W, tile)]
    for y0, x0 in tqdm(starts, desc="dF/F baseline"):
        y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
        block = stack[:, y0:y1, x0:x1]
        if smooth_frames > 1:
            block = uniform_filter1d(block.astype(np.float32),
                                     size=smooth_frames, axis=0)
        baseline[y0:y1, x0:x1] = np.percentile(block, percentile, axis=0)
    return baseline


def _sliding_baseline_dff(stack, window_frames, percentile, min_baseline):
    """Original sliding-window dF/F, kept for comparison against the default."""
    T = stack.shape[0]
    half = window_frames // 2
    dff = np.zeros_like(stack, dtype=np.float32)
    for t in tqdm(range(T), desc="dF/F (sliding)"):
        start = max(0, t - half)
        end = min(T, t + half + 1)
        baseline = np.percentile(stack[start:end], percentile, axis=0)
        baseline = np.maximum(baseline, min_baseline)
        dff[t] = (stack[t] - baseline) / baseline
    return dff


def compute_dff(stack, rate_hz: float = None, window_seconds: float = None,
                dff_window: int = None, percentile: float = 10.0,
                baseline: str = "smoothed", in_place: bool = False,
                clip: tuple = None):
    """dF/F with a per-pixel baseline taken over the whole recording.

    The baseline is the given percentile per pixel across all frames, taken
    after averaging each pixel over `window_seconds`, floored at
    `baseline_floor`, and the result is not clipped.

    This feeds the correlation map, where Pearson correlation is invariant to
    per-pixel rescaling, so the exact baseline matters little. Per-neuron
    activity for H3 should NOT be read off this stack: a single pixel in a
    single frame is shot-noise dominated here. Use `src.traces.trace_dff` on
    ROI-averaged raw traces instead, where spatial averaging makes the
    baseline well defined.

    The previous sliding-window version was degenerate on this data. The 10th
    percentile of raw Neurofinder fluorescence over a 4 s window is frequently
    exactly 0, so the baseline collapsed to a tiny constant floor and the
    ratio saturated: measured on 02.00, 22% of values pinned to the lower clip
    bound and 30% to the upper one. Clipping at [-1, 20] then destroyed the
    very peak amplitudes H3's activity score is built from.

    Parameters
    ----------
    stack : np.ndarray, shape (T, H, W)
        Input fluorescence stack.
    rate_hz, window_seconds : float
        Only needed for `baseline='sliding'`, which converts them to frames.
    dff_window : int, optional
        Sliding window directly in frames, bypassing the conversion.
    percentile : float
        Percentile used for baseline estimation (default 10th).
    baseline : {'smoothed', 'global', 'sliding'}
        'smoothed' takes one baseline per pixel over the whole recording,
        after averaging each pixel over `window_seconds`. 'global' skips the
        smoothing, which collapses to zero on this data. 'sliding' is the old
        windowed behaviour. The latter two are kept so the change can be
        measured rather than asserted.
    in_place : bool
        Write the result into `stack`. Avoids a second full-size array; only
        safe on an array the caller owns.
    clip : tuple, optional
        (low, high) bounds. None by default: clipping hid the problem above.

    Returns
    -------
    np.ndarray
        dF/F stack, float32.
    """
    T, H, W = stack.shape

    if baseline == "sliding":
        if dff_window is not None:
            window_frames = max(int(dff_window), 2)
            seconds_note = (f"{window_frames / rate_hz:.2f} s"
                            if rate_hz else "unknown duration")
        else:
            if rate_hz is None or window_seconds is None:
                raise ValueError(
                    "compute_dff needs rate_hz and window_seconds (or an "
                    "explicit dff_window in frames) for the sliding baseline. "
                    "The frame rate must not be guessed."
                )
            window_frames = dff_window_frames(window_seconds, rate_hz)
            seconds_note = f"{window_seconds:.2f} s"

        if window_frames > T // 2:
            warnings.warn(
                f"Baseline window ({window_frames} frames) "
                f"is more than half the recording ({T} frames). "
                "Consider a shorter window.", stacklevel=2
            )

        print(f"  dF/F: sliding window={window_frames} frames "
              f"({seconds_note}), percentile={percentile}")
        floor = baseline_floor(np.percentile(stack, percentile, axis=0))
        result = _sliding_baseline_dff(stack, window_frames, percentile, floor)

    elif baseline in ("global", "smoothed"):
        smooth_frames = 1
        if baseline == "smoothed":
            if rate_hz is None or window_seconds is None:
                raise ValueError(
                    "compute_dff needs rate_hz and window_seconds for the "
                    "smoothed baseline. The frame rate must not be guessed."
                )
            smooth_frames = dff_window_frames(window_seconds, rate_hz)
            print(f"  dF/F: per-pixel baseline, percentile={percentile}, "
                  f"smoothed over {smooth_frames} frames "
                  f"({window_seconds:.2f} s)")
        else:
            print(f"  dF/F: global per-pixel baseline, "
                  f"percentile={percentile}, no smoothing")

        baseline_image = _global_baseline(stack, percentile,
                                          smooth_frames=smooth_frames)
        floor = baseline_floor(baseline_image)
        n_floored = int(np.count_nonzero(baseline_image < floor))
        np.maximum(baseline_image, floor, out=baseline_image)
        print(f"  dF/F: baseline floor={floor:.4g} "
              f"({n_floored} of {H * W} pixels floored, "
              f"{n_floored / (H * W):.1%})")

        result = stack if in_place else stack.astype(np.float32, copy=True)
        result -= baseline_image
        result /= baseline_image

    else:
        raise ValueError(f"Unknown baseline mode: {baseline}")

    if clip is not None:
        np.clip(result, clip[0], clip[1], out=result)

    # On a subsample: the boolean mask and the extracted copy together would
    # allocate about 10 GB on a full recording, right when memory is tightest.
    sample = subsample_for_stats(result)
    finite = sample[np.isfinite(sample)]
    if finite.size:
        p99 = float(np.percentile(finite, 99))
        print(f"  dF/F: p1={np.percentile(finite, 1):.3f} "
              f"p50={np.percentile(finite, 50):.3f} p99={p99:.3f} "
              f"max={finite.max():.3f}")
        if p99 > 50:
            warnings.warn(
                f"dF/F 99th percentile is {p99:.1f}, which suggests the "
                "baseline is still collapsing on dim pixels.", stacklevel=2
            )

    return result


def preprocess(stack,
               rate_hz: float = None,
               do_motion_correct: bool = True,
               background_stage: str = BACKGROUND_STAGE,
               baseline: str = "smoothed",
               window_seconds: float = DFF_WINDOW_SECONDS,
               dff_window: int = None,
               background_sigma: float = BACKGROUND_SIGMA_PX,
               edge_crop: int = EDGE_CROP_PX) -> np.ndarray:
    """Motion correct, dF/F, subtract background, crop edges.

    This order is frozen across all conditions and hypotheses.

    Background subtraction runs *after* dF/F, not before. Subtracting a
    blurred copy centres the data near zero and makes it partly negative, and
    dF/F then divides by a negative baseline: measured on 02.00 the baseline
    came out at -155 and 64% of the output pinned to the lower clip bound.
    Applied to the dF/F stack instead, the same operation removes the shared
    slow component (neuropil and scattered light) with the arithmetic intact.

    Parameters
    ----------
    stack : np.ndarray, shape (T, H, W)
    rate_hz : float
        Frame rate in Hz, from info.json. Never defaulted.
    do_motion_correct : bool
    background_stage : {'after_dff', 'before_dff', 'none'}
        Where background subtraction runs. 'before_dff' reproduces the broken
        order and exists only so the comparison can be rerun.
    baseline : {'global', 'sliding'}
        dF/F baseline mode; see `compute_dff`.
    window_seconds : float
        dF/F baseline window in seconds, for the sliding baseline only.
    dff_window : int, optional
        Baseline window in frames, bypassing the seconds/rate conversion.
    background_sigma : float
        Gaussian sigma for background estimation, in pixels.
    edge_crop : int
        Pixels to zero at each edge.
    """
    if background_stage not in ("after_dff", "before_dff", "none"):
        raise ValueError(f"Unknown background_stage: {background_stage}")

    if do_motion_correct:
        print("Motion correction ...")
        result = motion_correct(stack)
        owned = True
    else:
        result = stack
        owned = False

    if background_stage == "before_dff":
        print("Background subtraction (before dF/F) ...")
        result = subtract_background(result, sigma=background_sigma,
                                     in_place=owned)
        owned = True

    print("Computing dF/F ...")
    result = compute_dff(result, rate_hz=rate_hz,
                         window_seconds=window_seconds,
                         dff_window=dff_window,
                         baseline=baseline,
                         in_place=owned)

    if background_stage == "after_dff":
        print("Background subtraction (on dF/F) ...")
        result = subtract_background(result, sigma=background_sigma,
                                     in_place=True)

    if edge_crop > 0:
        print(f"Edge cropping ({edge_crop} px) ...")
        result[:, :edge_crop, :] = 0
        result[:, -edge_crop:, :] = 0
        result[:, :, :edge_crop] = 0
        result[:, :, -edge_crop:] = 0

    return result
