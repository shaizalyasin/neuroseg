"""Tests for src/traces.py"""

import numpy as np
import pytest

from src.traces import compute_snr, extract_traces, trace_dff


class TestExtractTraces:
    """Tests for trace extraction."""

    def test_output_shape(self):
        """Should return (N, T) array."""
        stack = np.random.randn(50, 20, 20).astype(np.float32)
        labels = np.zeros((20, 20), dtype=np.int32)
        labels[5:10, 5:10] = 1
        labels[12:17, 12:17] = 2

        traces = extract_traces(stack, labels)
        assert traces.shape == (2, 50)

    def test_output_dtype(self):
        """Traces should be float32."""
        stack = np.random.randn(10, 15, 15).astype(np.float32)
        labels = np.zeros((15, 15), dtype=np.int32)
        labels[2:5, 2:5] = 1
        traces = extract_traces(stack, labels)
        assert traces.dtype == np.float32

    def test_trace_is_mean_of_roi(self):
        """Each trace should be the spatial mean within its ROI."""
        stack = np.zeros((10, 5, 5), dtype=np.float32)
        stack[:, 0:2, 0:2] = 3.0  # ROI 1: all pixels = 3.0

        labels = np.zeros((5, 5), dtype=np.int32)
        labels[0:2, 0:2] = 1

        traces = extract_traces(stack, labels)
        assert np.allclose(traces[0], 3.0)


class TestComputeSNR:
    """Tests for SNR calculation."""

    def test_output_shape(self):
        """Should return (N,) array."""
        traces = np.random.randn(5, 100).astype(np.float32)
        snr = compute_snr(traces)
        assert snr.shape == (5,)

    def test_high_snr_for_clean_signal(self):
        """A trace with a clear peak should have high SNR."""
        traces = np.zeros((1, 100), dtype=np.float32)
        traces[0, 50] = 10.0  # big spike, rest is zero
        # Add tiny noise
        traces += np.random.randn(1, 100).astype(np.float32) * 0.01

        snr = compute_snr(traces)
        assert snr[0] > 10.0  # should be very high

    def test_low_snr_for_noisy_signal(self):
        """A noisy trace with no clear peak should have low SNR."""
        rng = np.random.RandomState(42)
        traces = rng.randn(1, 100).astype(np.float32)
        snr = compute_snr(traces)
        # SNR should be relatively low for pure noise
        assert snr[0] < 10.0

    def test_zero_noise_returns_nan(self):
        """Zero-noise trace should return NaN SNR."""
        traces = np.zeros((1, 100), dtype=np.float32)
        snr = compute_snr(traces)
        assert np.isnan(snr[0])


class TestTraceDff:
    """Activity amplitude for H3 is measured here, not on the per-pixel dF/F
    stack: raw Neurofinder pixels are photon-starved, so a single pixel's
    baseline is ill-defined. ROI averaging comes first."""

    def test_output_shape(self):
        traces = np.random.rand(5, 100).astype(np.float32) * 100 + 50
        assert trace_dff(traces, rate_hz=8.0).shape == (5, 100)

    def test_constant_trace_is_flat(self):
        traces = np.ones((2, 80), dtype=np.float32) * 120
        assert np.abs(trace_dff(traces, rate_hz=8.0)).max() < 1e-4

    def test_transient_is_positive(self):
        traces = np.ones((1, 160), dtype=np.float32) * 100
        traces[0, 80:90] = 400
        result = trace_dff(traces, rate_hz=8.0, window_seconds=2.0)
        assert result[0, 85] > 1.0
        assert abs(result[0, 10]) < 0.2

    def test_not_clipped(self):
        traces = np.ones((1, 160), dtype=np.float32) * 10
        traces[0, 80] = 100000
        assert trace_dff(traces, rate_hz=8.0).max() > 20.0

    def test_survives_zero_baseline(self):
        traces = np.zeros((2, 120), dtype=np.float32)
        traces[0] = 80.0
        result = trace_dff(traces, rate_hz=8.0)
        assert np.isfinite(result).all()

    def test_empty(self):
        assert trace_dff(np.zeros((0, 10), dtype=np.float32),
                         rate_hz=8.0).shape == (0, 10)

    def test_amplitude_ordering_preserved(self):
        """H3 ranks neurons by activity, so relative amplitude must survive."""
        traces = np.ones((2, 200), dtype=np.float32) * 100
        traces[0, 100:110] = 200    # weak
        traces[1, 100:110] = 600    # strong
        result = trace_dff(traces, rate_hz=8.0, window_seconds=2.0)
        assert result[1].max() > result[0].max()
