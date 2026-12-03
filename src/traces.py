"""Per-neuron fluorescence traces and their signal-to-noise ratio.

Traces are extracted from the raw stack, not the per-pixel dF/F stack, and
converted here. The reason is in `trace_dff`: a single pixel in a single
frame is shot-noise dominated in this data, so a per-pixel baseline is
ill-defined, while an ROI mean is not.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d


def trace_dff(traces: np.ndarray,
              rate_hz: float,
              window_seconds: float = 4.0,
              percentile: float = 10.0) -> np.ndarray:
    """dF/F of ROI-averaged raw traces.

    This is the right place to measure activity amplitude, not the per-pixel
    dF/F stack. Raw Neurofinder data is photon-starved (24.6% of pixel values
    are exactly 0), so a single pixel's dF/F is shot-noise dominated and its
    baseline is ill-defined. Averaging over an ROI first raises the signal
    well clear of that noise, and only then is a per-trace baseline
    meaningful.

    Parameters
    ----------
    traces : np.ndarray
        (N, T) array of RAW mean fluorescence per ROI, not dF/F.
    rate_hz : float
        Frame rate, from info.json.
    window_seconds : float
        Smoothing applied before the baseline percentile, matching the
        per-pixel chain.
    percentile : float
        Percentile taken as the resting baseline F0.

    Returns
    -------
    np.ndarray
        (N, T) dF/F traces, unclipped.
    """
    if traces.size == 0:
        return traces.astype(np.float32)

    smooth_frames = max(2, int(round(window_seconds * rate_hz)))
    smoothed = uniform_filter1d(traces.astype(np.float32),
                                size=smooth_frames, axis=1)
    baseline = np.percentile(smoothed, percentile, axis=1, keepdims=True)

    # A baseline at or below zero would flip the sign of the ratio, so the
    # floor is anchored to the dimmest baseline that is still positive.
    positive = baseline[baseline > 0]
    floor = float(np.percentile(positive, 1)) if positive.size else 1.0
    baseline = np.maximum(baseline, floor)

    return (traces - baseline) / baseline


def extract_traces(stack: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean fluorescence over time for each labelled ROI.

    Parameters
    ----------
    stack : np.ndarray
        (T, H, W) stack, raw or dF/F.
    labels : np.ndarray
        (H, W) integer label image, 0 = background, 1..N = ROIs.

    Returns
    -------
    np.ndarray
        (N, T) float32 traces, row i-1 belonging to label i.
    """
    n_neurons = int(labels.max())
    n_frames = stack.shape[0]

    traces = np.zeros((n_neurons, n_frames), dtype=np.float32)
    for index in range(1, n_neurons + 1):
        traces[index - 1] = stack[:, labels == index].mean(axis=1)

    print(f"  Extracted {n_neurons} traces, {n_frames} time points each")
    return traces


def compute_snr(traces: np.ndarray,
                baseline_percentile: float = 20.0,
                noise_fraction: float = 0.2) -> np.ndarray:
    """Signal-to-noise ratio per trace, as (peak - baseline) / noise.

    Noise is the standard deviation of the quietest window of the trace
    rather than of its first frames, because a neuron that happens to fire
    early would otherwise have its own transient counted as noise.

    Parameters
    ----------
    traces : np.ndarray
        (N, T) dF/F traces.
    baseline_percentile : float
        Percentile of the whole trace taken as its resting level.
    noise_fraction : float
        Window length over which noise is measured, as a fraction of T.

    Returns
    -------
    np.ndarray
        (N,) SNR values. NaN where the quietest window is flat, which would
        otherwise divide by zero and report an infinitely good trace.
    """
    n_traces, n_frames = traces.shape
    baseline = np.percentile(traces, baseline_percentile, axis=1)

    window = max(1, int(n_frames * noise_fraction))
    noise_std = np.empty(n_traces)
    for index in range(n_traces):
        windows = sliding_window_view(traces[index], window)
        noise_std[index] = windows.std(axis=-1).min()
    noise_std = np.where(noise_std > 1e-6, noise_std, np.nan)

    return (traces.max(axis=1) - baseline) / noise_std
