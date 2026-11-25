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

from scripts.check_denoised import (FLAT_CONTRAST, KEPT_SEPARATION,
                                    SATURATION_MARGIN, describe,
                                    evidence_separation,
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


CEILING = 65535.0


def result(series, raw, denoised, ceiling=None):
    described = describe(denoised, ceiling=ceiling)
    level = float("nan")
    if ceiling is not None:
        on = np.asarray(denoised) >= ceiling * SATURATION_MARGIN
        if on.any():
            level = float(np.asarray(raw)[on].mean())
    return {"series": series, "raw": describe(raw),
            "denoised": described,
            "agreement": trace_correlation(raw, denoised),
            "ceiling_raw_level": level}


def wrapped_cast(stack, below=2.0):
    """What an unsigned cast does to a denoised movie whose dim pixels
    landed just under zero: -1 becomes the largest value the type holds."""
    shifted = stack - np.percentile(stack, below)
    return np.where(shifted < 0, 65536 + shifted, shifted).astype(np.uint16)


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


class TestWrappedCast:
    """The failure that leaves every level check passing.

    Denoising pushes dim background pixels slightly below zero; casting to
    an unsigned type turns -1 into 65535. The median is untouched, so mean
    and baseline look right, while the pixels that make up most of the
    field become bright spikes. It has to be told apart from genuine
    saturation, because the remedies differ: one is a bug where the movie
    is written, the other is a property of the recording.
    """

    def test_dim_voxels_on_the_ceiling_are_reported_as_wrapping(
            self, movie, capsys):
        verdict([result("00.00", movie, wrapped_cast(movie), CEILING)])
        assert "wrapping" in capsys.readouterr().out

    def test_bright_voxels_on_the_ceiling_are_not(self, movie, capsys):
        """Genuine saturation sits on the brightest pixels, not the dimmest,
        and is a different problem with a different fix."""
        bright = movie.copy()
        bright[bright > np.percentile(bright, 98)] = CEILING
        verdict([result("00.00", bright, bright, CEILING)])
        assert "wrapping" not in capsys.readouterr().out

    def test_the_saturated_fraction_is_measured(self, movie):
        stats = describe(wrapped_cast(movie, below=5.0), ceiling=CEILING)
        assert stats["saturated"] == pytest.approx(0.05, abs=0.01)

    def test_a_clean_movie_has_nothing_on_the_ceiling(self, movie):
        assert describe(movie, ceiling=CEILING)["saturated"] == 0.0


class TestDisagreementAloneIsNotDamage:
    """A denoiser is supposed to remove the noise that dominates a single
    pixel's trace, so raw and denoised traces of a background pixel SHOULD
    decorrelate. Reporting that as destruction would condemn every working
    denoiser, so the check also requires the temporal range to have gone."""

    def test_low_agreement_with_contrast_kept_is_not_flagged(self, capsys):
        rng = np.random.default_rng(3)
        raw = rng.normal(100.0, 20.0, (60, 12, 12))
        # Same level and most of the range, but unrelated timing.
        denoised = rng.normal(100.0, 18.0, (60, 12, 12))
        verdict([result("00.00", raw, denoised)])
        out = capsys.readouterr().out
        assert "Traces disagree" not in out
        assert "survive" in out

    def test_low_agreement_with_the_range_gone_is_flagged(self, capsys):
        rng = np.random.default_rng(4)
        raw = rng.normal(100.0, 20.0, (60, 12, 12))
        denoised = rng.normal(100.0, 0.5, (60, 12, 12))
        verdict([result("00.00", raw, denoised)])
        assert "Traces disagree" in capsys.readouterr().out


def synthetic_field(seed=0, shape=(120, 64, 64), centres=((18, 18), (44, 44))):
    """Background noise plus patches whose pixels share a time course.

    The minimum that makes a neighbour-correlation map meaningful: inside a
    patch neighbouring pixels rise and fall together, outside they do not.
    """
    rng = np.random.default_rng(seed)
    frames, height, width = shape
    stack = rng.normal(100.0, 20.0, shape)
    regions = []
    for cy, cx in centres:
        ys, xs = np.mgrid[cy - 4:cy + 5, cx - 4:cx + 5]
        coords = np.stack([ys.ravel(), xs.ravel()], axis=1)
        regions.append(coords)
        stack[:, coords[:, 0], coords[:, 1]] += rng.normal(0, 60, frames)[:, None]
    return stack, regions, (height, width)


class TestEvidenceSeparation:
    """The decisive measurement: not whether the movie changed, but whether
    the quantity the temporal detector thresholds still distinguishes a
    neuron from background."""

    def test_neurons_separate_from_background(self):
        stack, regions, shape = synthetic_field()
        result = evidence_separation(stack, regions, shape)
        assert result["inside"] > result["outside"]
        assert result["separation"] > 2.0

    def test_spatial_smoothing_collapses_the_separation(self):
        """The failure this exists to catch. Smoothing in space makes
        neighbouring traces alike everywhere, so the map rises towards 1
        and stops distinguishing anything -- while still looking like a
        sensible movie by every other measure."""
        from scipy.ndimage import gaussian_filter
        stack, regions, shape = synthetic_field()
        smoothed = gaussian_filter(stack, sigma=(2, 3, 3))
        before = evidence_separation(stack, regions, shape)
        after = evidence_separation(smoothed, regions, shape)
        assert after["outside"] > 0.5 > before["outside"]
        assert after["separation"] < KEPT_SEPARATION * before["separation"]

    def test_no_labelled_pixels_gives_nothing_rather_than_zero(self):
        stack, _, shape = synthetic_field()
        assert evidence_separation(stack, [], shape) is None

    def test_everything_labelled_gives_nothing(self):
        """With no background there is no separation to measure, and the
        difference of a set with the empty set is not zero."""
        stack, _, shape = synthetic_field()
        ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
        whole = [np.stack([ys.ravel(), xs.ravel()], axis=1)]
        assert evidence_separation(stack, whole, shape) is None


class TestVerdictOnTheMap:

    @staticmethod
    def with_maps(before, after):
        rng = np.random.default_rng(0)
        movie = rng.normal(100.0, 20.0, (30, 8, 8))
        return {"series": "00.00", "raw": describe(movie),
                "denoised": describe(movie), "agreement": 1.0,
                "ceiling_raw_level": float("nan"),
                "maps": {"raw": {"separation": before, "inside": 0.6,
                                 "outside": 0.0, "gap": 0.6, "spread": 0.1},
                         "denoised": {"separation": after, "inside": 0.9,
                                      "outside": 0.8, "gap": 0.1,
                                      "spread": 0.1}}}

    def test_a_flattened_map_is_reported(self, capsys):
        verdict([self.with_maps(4.7, 1.3)])
        assert "no longer separates" in capsys.readouterr().out

    def test_an_improved_map_is_reported_as_the_premise_holding(self, capsys):
        verdict([self.with_maps(3.0, 4.1)])
        assert "separates neurons BETTER" in capsys.readouterr().out

    def test_a_held_map_is_neither(self, capsys):
        out_text = capsys
        verdict([self.with_maps(3.0, 2.9)])
        out = out_text.readouterr().out
        assert "no longer separates" not in out
        assert "BETTER" not in out

    def test_a_missing_map_is_not_treated_as_flat(self, capsys):
        """--skip-map leaves no map, and absent must not read as destroyed."""
        rng = np.random.default_rng(0)
        movie = rng.normal(100.0, 20.0, (30, 8, 8))
        verdict([{"series": "00.00", "raw": describe(movie),
                  "denoised": describe(movie), "agreement": 1.0,
                  "ceiling_raw_level": float("nan"), "maps": {}}])
        assert "no longer separates" not in capsys.readouterr().out
