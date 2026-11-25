"""Tests for the denoised-movie sanity check.

This check exists because H2a's whole design is "swap one input, change
nothing else". If the swapped movie is on a different intensity scale, the
pipeline still runs end to end and still produces scores -- they are just
scores for a different computation. The failure is silent, which is why it
needs a test that distinguishes it from an honest one.

Two failure modes have to stay distinguishable, because the remedies
differ. A movie that was rescaled still carries its traces and can be put
back; a movie whose traces were flattened has lost the signal and has to be
produced again.
"""

import numpy as np
import pytest

from scripts.check_denoised import (FLAT_CONTRAST, describe,
                                    trace_correlation, verdict)


@pytest.fixture
def movie():
    """Pixels that fluctuate over time, which is what the check reads."""
    rng = np.random.default_rng(0)
    return rng.normal(100.0, 5.0, (40, 8, 8))


def rescaled(stack, low=0.0, high=65535.0):
    """The affine normalisation an inference stage typically applies."""
    span = stack.max() - stack.min()
    return (stack - stack.min()) / span * (high - low) + low


def result(series, raw, denoised):
    return {"series": series, "raw": describe(raw),
            "denoised": describe(denoised),
            "agreement": trace_correlation(raw, denoised)}


class TestTraceCorrelation:
    """Per pixel and then averaged, never over the flattened stack.

    A stack-wide correlation is dominated by the static image: two movies
    can agree almost perfectly on which pixels are bright while disagreeing
    completely about when they brighten. Only the second is the evidence
    H2a claims to strengthen, so only the second may be measured.
    """

    def test_a_movie_agrees_with_itself(self, movie):
        assert trace_correlation(movie, movie) == pytest.approx(1.0)

    def test_an_affine_rescale_still_agrees(self, movie):
        """Rescaling keeps every trace's shape, so this must stay near 1 and
        let the baseline check be the one that fires. If it dropped too, a
        recoverable problem would be reported as an unrecoverable one."""
        assert trace_correlation(movie, rescaled(movie)) == \
            pytest.approx(1.0)

    def test_flattening_destroys_agreement(self, movie):
        flat = np.repeat(movie.mean(axis=0)[None], len(movie), axis=0)
        assert abs(trace_correlation(movie, flat)) < 1e-6

    def test_it_is_not_dominated_by_the_static_image(self):
        """Same bright pixels, unrelated timing. A stack-wide correlation
        would be high here; this has to be near zero."""
        rng = np.random.default_rng(1)
        brightness = rng.uniform(50, 500, (6, 6))
        left = brightness + rng.normal(0, 5, (60, 6, 6))
        right = brightness + rng.normal(0, 5, (60, 6, 6))
        assert abs(trace_correlation(left, right)) < 0.2

    def test_a_static_movie_gives_nan_not_a_crash(self):
        still = np.ones((10, 4, 4))
        assert np.isnan(trace_correlation(still, still))


class TestDescribe:

    def test_baseline_is_the_typical_pixel_not_the_global_mean(self):
        """dF/F divides by a per-pixel baseline, so the statistic that
        matters is the typical pixel's own level. One very bright pixel
        moves a global mean and must not move this."""
        stack = np.ones((5, 4, 4))
        stack[:, 0, 0] = 1000.0
        assert describe(stack)["baseline"] == pytest.approx(1.0)

    def test_relative_contrast_is_scale_free(self, movie):
        """The point of reporting it: an honest denoiser should hold or
        raise relative contrast, and a rescale alone must not change it."""
        plain = describe(movie)["relative"]
        doubled = describe(movie * 2.0)["relative"]
        assert doubled == pytest.approx(plain, rel=1e-9)

    def test_a_flat_movie_has_no_contrast(self, movie):
        flat = np.repeat(movie.mean(axis=0)[None], len(movie), axis=0)
        assert describe(flat)["relative"] < FLAT_CONTRAST


class TestVerdict:

    def test_an_unchanged_movie_passes(self, movie, capsys):
        verdict([result("00.00", movie, movie.copy())])
        assert "survive" in capsys.readouterr().out

    def test_a_rescale_is_reported_as_recoverable(self, movie, capsys):
        verdict([result("00.00", movie, rescaled(movie))])
        out = capsys.readouterr().out
        assert "baseline moved" in out
        assert "Traces disagree" not in out

    def test_a_flattened_movie_is_reported_as_flat(self, movie, capsys):
        flat = np.repeat(movie.mean(axis=0)[None], len(movie), axis=0)
        verdict([result("00.00", movie, flat)])
        assert "flat" in capsys.readouterr().out

    def test_nothing_to_compare_is_not_a_pass(self, capsys):
        verdict([None])
        out = capsys.readouterr().out
        assert "Nothing to compare" in out
        assert "survive" not in out
