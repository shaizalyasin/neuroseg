"""Tests for src/evaluate.py

The expected values in TestAgainstReference were produced by running the real
`neurofinder` 1.1.1 package (with its `numpy.NaN` import patched, that being
its only numpy-2 incompatibility) on the same inputs. They pin our
reimplementation to the published benchmark's behaviour, so they must not be
adjusted to match a code change — a disagreement means the code is wrong.
"""

import numpy as np
import pytest

from src.evaluate import (
    centroid_scores,
    iou_matrix,
    iou_scores,
    match_centroids,
    score,
)


def square(cy, cx, half=2):
    """A filled (2*half+1)^2 region centred on (cy, cx)."""
    ys, xs = np.mgrid[cy - half:cy + half + 1, cx - half:cx + half + 1]
    return np.column_stack([ys.ravel(), xs.ravel()]).astype(np.int32)


def pixel(y, x):
    return np.array([[y, x]], dtype=np.int32)


def dense_cluster():
    """12 regions packed 3 px apart, inside the 5 px matching threshold."""
    return [square(100, 100 + i * 3) for i in range(12)]


class TestMatchCentroids:

    def test_identical_regions_all_match(self):
        regions = dense_cluster()
        matches = match_centroids(regions, regions)
        assert matches == list(range(12))

    def test_threshold_is_strict(self):
        """A distance exactly equal to the threshold must not match."""
        gt = [pixel(0, 0)]
        pred = [pixel(0, 5)]
        assert match_centroids(gt, pred, threshold=5.0) == [None]
        assert match_centroids(gt, pred, threshold=5.001) == [0]

    def test_one_to_one(self):
        """A prediction already taken cannot match a second ground truth."""
        gt = [pixel(0, 0), pixel(0, 1)]
        pred = [pixel(0, 0)]
        matches = match_centroids(gt, pred)
        assert matches == [0, None]

    def test_greedy_is_order_dependent(self):
        """Documented property of the benchmark's rule, not a bug."""
        gt = [pixel(0, 0), pixel(0, 5)]
        pred = [pixel(0, 4), pixel(0, 20)]

        forward = match_centroids(gt, pred)
        reversed_gt = match_centroids(list(reversed(gt)), pred)

        assert forward == [0, None]
        assert reversed_gt == [0, None]
        # Same count, but the pairing is to a different ground-truth region.
        assert forward[0] == 0 and reversed_gt[0] == 0

    def test_greedy_can_lose_a_match_optimal_keeps(self):
        """Greedy takes the nearest prediction even when another region needs it.

        A is nearest to X, but X is B's only candidate within threshold, and A
        also had Y available. Greedy scores 1 match, optimal assignment 2.
        Published scores use greedy, so greedy stays the default.
        """
        gt = [pixel(0, 0), pixel(5, 0)]
        pred = [pixel(1, 0), pixel(0, 4)]

        greedy = match_centroids(gt, pred, method="greedy")
        optimal = match_centroids(gt, pred, method="optimal")

        assert sum(m is not None for m in greedy) == 1
        assert sum(m is not None for m in optimal) == 2

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown matching method"):
            match_centroids([pixel(0, 0)], [pixel(0, 0)], method="hungarian")

    def test_empty_inputs(self):
        assert match_centroids([], [pixel(0, 0)]) == []
        assert match_centroids([pixel(0, 0)], []) == [None]


class TestCentroidScores:

    def test_perfect_prediction(self):
        regions = dense_cluster()
        result = centroid_scores(regions, regions, shape=(200, 200))
        assert result["recall"] == 1.0
        assert result["precision"] == 1.0
        assert result["f1"] == 1.0
        assert result["inclusion"] == 1.0
        assert result["exclusion"] == 1.0

    def test_no_overlap_scores_zero(self):
        gt = [square(10, 10)]
        pred = [square(100, 100)]
        result = centroid_scores(gt, pred, shape=(200, 200))
        assert result["f1"] == 0.0
        assert result["n_matched"] == 0

    def test_precision_counts_spurious_predictions(self):
        gt = [square(10, 10)]
        pred = [square(10, 10), square(100, 100), square(150, 150)]
        result = centroid_scores(gt, pred, shape=(200, 200))
        assert result["recall"] == 1.0
        assert result["precision"] == pytest.approx(1 / 3)

    def test_empty_prediction_does_not_raise(self):
        """The real package raises IndexError here; we return zeros."""
        result = centroid_scores(dense_cluster(), [], shape=(200, 200))
        assert result["recall"] == 0.0
        assert result["precision"] == 0.0
        assert result["f1"] == 0.0

    def test_both_empty(self):
        result = centroid_scores([], [], shape=(200, 200))
        assert result["f1"] == 0.0

    def test_matches_are_returned(self):
        """H1's recall decomposition and H3's curves need the per-region list."""
        regions = dense_cluster()
        result = centroid_scores(regions, regions, shape=(200, 200))
        assert len(result["matches"]) == len(regions)

    def test_inclusion_exclusion_asymmetry(self):
        """A prediction much larger than the truth includes it but is impure."""
        gt = [square(50, 50, half=1)]
        pred = [square(50, 50, half=5)]
        result = centroid_scores(gt, pred, shape=(200, 200))
        assert result["inclusion"] == 1.0
        assert result["exclusion"] == pytest.approx(9 / 121)


class TestAgainstReference:
    """Values produced by the genuine neurofinder package. Do not edit."""

    def test_dense_cluster_offset_by_one_pixel(self):
        gt = dense_cluster()
        pred = [square(101, 100 + i * 3 + 1) for i in range(12)][::-1]
        result = centroid_scores(gt, pred, shape=(200, 200))
        assert result["recall"] == pytest.approx(1.0)
        assert result["precision"] == pytest.approx(1.0)
        assert result["inclusion"] == pytest.approx(0.64)
        assert result["exclusion"] == pytest.approx(0.64)

    def test_half_the_regions_predicted(self):
        gt = dense_cluster()
        pred = dense_cluster()[:6]
        result = centroid_scores(gt, pred, shape=(200, 200))
        assert result["recall"] == pytest.approx(0.5)
        assert result["precision"] == pytest.approx(1.0)
        assert result["inclusion"] == pytest.approx(1.0)
        assert result["exclusion"] == pytest.approx(1.0)


class TestIouMatrix:

    def test_identical_regions_give_one(self):
        regions = [square(10, 10), square(30, 30)]
        iou = iou_matrix(regions, regions, shape=(50, 50))
        assert iou[0, 0] == pytest.approx(1.0)
        assert iou[1, 1] == pytest.approx(1.0)
        assert iou[0, 1] == 0.0

    def test_partial_overlap(self):
        gt = [np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)]
        pred = [np.array([[0, 0], [0, 1]], dtype=np.int32)]
        iou = iou_matrix(gt, pred, shape=(10, 10))
        assert iou[0, 0] == pytest.approx(0.5)

    def test_empty(self):
        assert iou_matrix([], [], shape=(10, 10)).shape == (0, 0)
        assert iou_matrix([square(5, 5)], [], shape=(20, 20)).shape == (1, 0)


class TestIouScores:

    def test_perfect(self):
        regions = [square(10, 10), square(30, 30)]
        result = iou_scores(regions, regions, shape=(50, 50))
        assert result["f1"] == 1.0
        assert result["mean_iou_matched"] == pytest.approx(1.0)

    def test_threshold_rejects_weak_overlap(self):
        gt = [square(10, 10, half=2)]          # 25 px
        pred = [square(10, 10, half=1)]        # 9 px, IoU = 9/25 = 0.36
        assert iou_scores(gt, pred, shape=(50, 50),
                          iou_threshold=0.5)["n_matched"] == 0
        assert iou_scores(gt, pred, shape=(50, 50),
                          iou_threshold=0.3)["n_matched"] == 1

    def test_order_independent(self):
        gt = [square(10, 10), square(30, 30)]
        forward = iou_scores(gt, gt, shape=(50, 50))
        backward = iou_scores(gt, list(reversed(gt)), shape=(50, 50))
        assert forward["f1"] == backward["f1"]


class TestScore:

    def test_flat_keys_for_the_log(self):
        regions = dense_cluster()
        result = score(regions, regions, shape=(200, 200))
        for key in ("f1_centroid", "precision_centroid", "recall_centroid",
                    "inclusion", "exclusion", "f1_iou50", "f1_iou30",
                    "n_gt", "n_pred"):
            assert key in result, key
        assert result["f1_centroid"] == 1.0
        assert result["f1_iou50"] == 1.0

    def test_centroid_is_more_forgiving_than_iou(self):
        """A prediction offset by 2 px still matches by centre, not by IoU."""
        gt = [square(50, 50)]
        pred = [square(52, 52)]
        result = score(gt, pred, shape=(100, 100))
        assert result["f1_centroid"] == 1.0
        assert result["f1_iou50"] == 0.0


class TestIouWithOverlappingRegions:
    """Ground truth may claim a pixel for two neurons, and the fusion
    condition may emit overlapping regions. Intersections must still be
    counted per pair, not per pixel."""

    def test_self_iou_is_one_for_overlapping_set(self):
        regions = dense_cluster()          # 5x5 squares only 3 px apart
        iou = iou_matrix(regions, regions, shape=(200, 200))
        assert np.allclose(np.diag(iou), 1.0)

    def test_overlapping_predictions_both_counted(self):
        gt = [square(50, 50, half=2)]
        pred = [square(50, 50, half=2), square(51, 51, half=2)]
        iou = iou_matrix(gt, pred, shape=(100, 100))
        assert iou[0, 0] == pytest.approx(1.0)
        assert iou[0, 1] > 0.0

    def test_matches_naive_pairwise_iou(self):
        rng = np.random.default_rng(3)
        gt = [square(int(y), int(x), half=2) for y, x in
              rng.integers(5, 45, size=(8, 2))]
        pred = [square(int(y), int(x), half=3) for y, x in
                rng.integers(5, 45, size=(6, 2))]
        fast = iou_matrix(gt, pred, shape=(60, 60))

        for i, g in enumerate(gt):
            gset = {tuple(p) for p in g.tolist()}
            for j, p in enumerate(pred):
                pset = {tuple(q) for q in p.tolist()}
                inter = len(gset & pset)
                union = len(gset | pset)
                assert fast[i, j] == pytest.approx(inter / union, abs=1e-6)
