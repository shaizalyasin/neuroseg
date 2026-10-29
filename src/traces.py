import numpy as np
from scipy.ndimage import uniform_filter1d


def trace_dff(traces: np.ndarray,
              rate_hz: float,
              window_seconds: float = 4.0,
              percentile: float = 10.0) -> np.ndarray:
    """dF/F of ROI-averaged raw traces.

    This is the right place to measure activity amplitude, not the per-pixel
    dF/F stack. Raw Neurofinder data is photon-starved -- 24.6% of pixel
    values are exactly 0 -- so a single pixel's dF/F is shot-noise dominated
    and its baseline is ill-defined. Averaging over an ROI first raises the
    signal well clear of that noise, and only then is a per-trace baseline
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

    positive = baseline[baseline > 0]
    floor = float(np.percentile(positive, 1)) if positive.size else 1.0
    baseline = np.maximum(baseline, floor)

    return (traces - baseline) / baseline


def extract_traces(stack: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Extract mean fluorescence trace for each neuron ROI.

    Parameters
    stack : np.ndarray
        dF/F or raw stack of shape (T, H, W).
    labels : np.ndarray
        Integer label image of shape (H, W) where 0 = background.

    Returns
    np.ndarray
        Traces array of shape (N, T) where N is the number of ROIs.
    """

    n_neurons = labels.max()
    T = stack.shape[0]

    traces = np.zeros((n_neurons, T), dtype=np.float32)

    for i in range(1, n_neurons + 1):
        mask = labels == i
        traces[i - 1] = stack[:, mask].mean(axis=1)

    print(f"  Extracted {n_neurons} traces, {T} time points each")
    return traces


def compute_snr(traces: np.ndarray,
                baseline_percentile: float = 20.0,
                noise_fraction: float = 0.2) -> np.ndarray:
    """
    SNR = (peak - baseline) / noise_std
    
    Baseline is the baseline_percentile of the entire trace.
    Noise is estimated as the standard deviation of the quietest noise_fraction
    of the trace (based on moving window), not just the first frames.
    """
    N, T = traces.shape
    baseline = np.percentile(traces, baseline_percentile, axis=1)
    
    window = max(1, int(T * noise_fraction))
    noise_std = np.zeros(N)
    for i in range(N):
        min_std = np.inf
        for start in range(T - window + 1):
            seg = traces[i, start:start+window]
            std_seg = np.std(seg)
            if std_seg < min_std:
                min_std = std_seg
        noise_std[i] = min_std
    noise_std = np.where(noise_std > 1e-6, noise_std, np.nan)
    
    peak = traces.max(axis=1)
    snr = (peak - baseline) / noise_std
    return snr