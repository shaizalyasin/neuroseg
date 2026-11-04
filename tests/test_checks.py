"""Tests for the two checks that close H1 and H3.

H1's open item is whether anything computable without labels predicts the
fusion gain; H3's is why a morphological detector is activity-biased at all.
Both answers are read off these functions, so a wrong one would decide a
hypothesis incorrectly rather than merely report a bad number.
"""

import numpy as np
import pytest

from scripts.check_proxy import (PROXIES, candidate_statistics,
                                 map_shape_statistics,
                                 morphology_disagreement)
from scripts.check_visibility import region_means
from src.activity import logistic_bias
from src.segment.correlation import quantile_threshold, segment_correlation

HEIGHT = WIDTH = 128


def blobby_field(n_cells, amplitude, seed=0, sigma=3.5):
    """A correlation map with bright blobs on a noise floor."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    field = np.random.default_rng(seed).normal(
        0, 0.02, (HEIGHT, WIDTH)).astype(np.float32)
    placer = np.random.default_rng(seed + 1)
    for _ in range(n_cells):
        cy = placer.integers(10, HEIGHT - 10)
        cx = placer.integers(10, WIDTH - 10)
        field += amplitude * np.exp(
            -((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    return field


def labelled(field, percentile=88.0):
    return segment_correlation(field,
                               threshold=quantile_threshold(field, percentile),
                               min_area=20, max_area=500)


class TestMapShapeStatistics:

    def test_skewness_falls_with_weaker_signal(self):
        strong = map_shape_statistics(blobby_field(40, 0.6))
        weak = map_shape_statistics(blobby_field(40, 0.08))
        none = map_shape_statistics(blobby_field(0, 0.0))
        assert strong["skewness"] > weak["skewness"] > none["skewness"]

    def test_peakedness_falls_with_weaker_signal(self):
        strong = map_shape_statistics(blobby_field(40, 0.6))
        none = map_shape_statistics(blobby_field(0, 0.0))
        assert strong["peakedness"] > none["peakedness"]

    def test_scale_free(self):
        """Recordings differ tenfold in dF/F scale, so a proxy that tracks
        scale rather than structure would be useless."""
        field = blobby_field(30, 0.5)
        plain = map_shape_statistics(field)
        scaled = map_shape_statistics(field * 10.0)
        assert scaled["skewness"] == pytest.approx(plain["skewness"], rel=1e-4)
        assert scaled["peakedness"] == pytest.approx(plain["peakedness"],
                                                     rel=1e-4)

    def test_pure_noise_is_not_skewed(self):
        stats = map_shape_statistics(
            np.random.default_rng(3).normal(0, 1, (HEIGHT, WIDTH)))
        assert abs(stats["skewness"]) < 0.2

    def test_non_finite_values_are_ignored(self):
        field = blobby_field(20, 0.5)
        field[0, 0] = np.nan
        field[0, 1] = np.inf
        assert np.isfinite(map_shape_statistics(field)["skewness"])


class TestCandidateStatistics:

    def test_contrast_falls_with_weaker_signal(self):
        results = []
        for amplitude in (0.6, 0.08):
            field = blobby_field(40, amplitude)
            stats = map_shape_statistics(field)
            results.append(candidate_statistics(field, labelled(field),
                                                stats)["contrast"])
        assert results[0] > results[1] > 0

    def test_no_candidates_reports_zeros_not_nan(self):
        """A recording the detector finds nothing in is a data point, not a
        missing value."""
        field = blobby_field(0, 0.0)
        stats = map_shape_statistics(field)
        values = candidate_statistics(field, labelled(field), stats)
        assert values["n_candidates"] == 0
        assert values["contrast"] == 0.0
        assert values["candidate_pixel_fraction"] == 0.0

    def test_counts_match_the_label_image(self):
        field = blobby_field(25, 0.6)
        labels = labelled(field)
        stats = map_shape_statistics(field)
        values = candidate_statistics(field, labels, stats)
        assert values["n_candidates"] == labels.max()

    def test_pixel_fraction_is_a_fraction(self):
        field = blobby_field(25, 0.6)
        stats = map_shape_statistics(field)
        fraction = candidate_statistics(field, labelled(field),
                                        stats)["candidate_pixel_fraction"]
        assert 0.0 < fraction < 1.0

    def test_area_median_is_within_the_filter_bounds(self):
        field = blobby_field(25, 0.6)
        stats = map_shape_statistics(field)
        area = candidate_statistics(field, labelled(field),
                                    stats)["candidate_area_median"]
        assert 20 <= area <= 500


class TestMorphologyDisagreement:

    def test_full_agreement_is_zero(self):
        field = blobby_field(30, 0.6)
        assert morphology_disagreement(labelled(field), field) == 0.0

    def test_full_disagreement_is_one(self):
        field = blobby_field(30, 0.6)
        assert morphology_disagreement(labelled(field), -field) == 1.0

    def test_absent_probability_map_is_not_a_zero(self):
        """Reporting 0 would read as perfect agreement."""
        field = blobby_field(30, 0.6)
        assert np.isnan(morphology_disagreement(labelled(field), None))

    def test_no_candidates_is_undefined(self):
        field = blobby_field(30, 0.6)
        assert np.isnan(morphology_disagreement(np.zeros((HEIGHT, WIDTH),
                                                         dtype=int), field))

    def test_mismatched_shapes_do_not_crash(self):
        field = blobby_field(30, 0.6)
        assert np.isnan(morphology_disagreement(labelled(field),
                                                np.zeros((8, 8))))

    def test_independent_of_the_probability_scale(self):
        """Measured against the map's own median, so a rescaled probability
        map must give the same answer."""
        field = blobby_field(30, 0.6)
        labels = labelled(field)
        other = blobby_field(30, 0.6, seed=9)
        plain = morphology_disagreement(labels, other)
        scaled = morphology_disagreement(labels, other * 7.0 + 3.0)
        assert plain == scaled


class TestProxyList:

    def test_every_proxy_is_computed(self):
        """A name in PROXIES with no value would print as a silent nan."""
        field = blobby_field(30, 0.6)
        labels = labelled(field)
        stats = map_shape_statistics(field)
        values = {"peakedness": stats["peakedness"],
                  "skewness": stats["skewness"]}
        values.update(candidate_statistics(field, labels, stats))
        values["morphology_disagreement"] = morphology_disagreement(labels,
                                                                    field)
        for name, _ in PROXIES:
            assert name in values, name

    def test_no_proxy_needs_ground_truth(self):
        """The whole point: these must be computable on a new recording."""
        names = {name for name, _ in PROXIES}
        for forbidden in ("f1", "recall", "precision", "gt", "iou"):
            assert not any(forbidden in name for name in names)


class TestRegionMeans:

    def test_averages_inside_each_region(self):
        probability = np.zeros((10, 10), dtype=np.float32)
        probability[2:4, 2:4] = 0.8
        probability[6:8, 6:8] = 0.2
        regions = [np.array([[2, 2], [2, 3], [3, 2], [3, 3]]),
                   np.array([[6, 6], [6, 7], [7, 6], [7, 7]])]
        values = region_means(probability, regions)
        assert values[0] == pytest.approx(0.8, abs=1e-6)
        assert values[1] == pytest.approx(0.2, abs=1e-6)

    def test_out_of_bounds_coordinates_are_clipped(self):
        probability = np.zeros((10, 10), dtype=np.float32)
        assert region_means(probability, [np.array([[99, 99]])])[0] == 0.0

    def test_one_value_per_region_in_order(self):
        probability = np.arange(100, dtype=np.float32).reshape(10, 10)
        regions = [np.array([[0, 0]]), np.array([[5, 5]]), np.array([[9, 9]])]
        values = region_means(probability, regions)
        assert len(values) == 3
        assert list(values) == [0.0, 55.0, 99.0]


class TestMediation:
    """The inference H3's answer rests on.

    If a morphological detector's activity bias is inherited from its input --
    active neurons being brighter in a time average -- then holding its own
    probability map fixed should flatten the slope. A direct dependence on
    activity should survive.
    """

    @staticmethod
    def planted(direct, mediated, seed=0, n=4000):
        rng = np.random.default_rng(seed)
        activity = rng.normal(0, 1, n)
        visibility = mediated * activity + rng.normal(0, 0.5, n)
        logit = 0.2 + direct * activity + 2.0 * visibility
        detected = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))
        return activity, detected, visibility

    def test_mediated_bias_collapses(self):
        activity, detected, visibility = self.planted(direct=0.0,
                                                      mediated=1.0)
        assert logistic_bias(activity, detected)["slope"] > 1.0
        held = logistic_bias(activity, detected, covariates=visibility)
        assert abs(held["slope"]) < 0.3

    def test_direct_bias_survives(self):
        activity, detected, visibility = self.planted(direct=1.5,
                                                      mediated=0.0)
        plain = logistic_bias(activity, detected)["slope"]
        held = logistic_bias(activity, detected, covariates=visibility)
        assert held["slope"] == pytest.approx(plain, rel=0.2)

    def test_partly_mediated_bias_shrinks_without_vanishing(self):
        activity, detected, visibility = self.planted(direct=1.0,
                                                      mediated=1.0)
        plain = logistic_bias(activity, detected)["slope"]
        held = logistic_bias(activity, detected,
                             covariates=visibility)["slope"]
        assert 0.2 < held < plain
