"""Tests for src/fuse.py"""

import numpy as np
import pytest

from src.fuse import (
    find_duplicates,
    fuse_decision,
    fuse_scores,
    fusion_channels,
    normalise_image,
    projections,
)


def square(cy, cx, half=2):
    ys, xs = np.mgrid[cy - half:cy + half + 1, cx - half:cx + half + 1]
    return np.column_stack([ys.ravel(), xs.ravel()]).astype(np.int32)


class TestProjections:

    def test_keys_and_shape(self):
        stack = np.random.rand(20, 30, 40).astype(np.float32)
        out = projections(stack)
        assert set(out) == {"mean", "std", "max"}
        for image in out.values():
            assert image.shape == (30, 40)

    @pytest.mark.parametrize("tile", [3, 16, 1024])
    def test_tiling_matches_untiled(self, tile):
        """Tiled because std(axis=0) would allocate another ~8 GB at full
        length; every tile size must give the same answer."""
        rng = np.random.default_rng(0)
        stack = rng.random((25, 37, 53)).astype(np.float32)
        out = projections(stack, tile=tile)
        assert np.abs(out["mean"] - stack.mean(axis=0)).max() < 1e-5
        assert np.abs(out["std"] - stack.std(axis=0)).max() < 1e-5
        assert np.abs(out["max"] - stack.max(axis=0)).max() == 0


class TestNormaliseImage:

    def test_scales_to_unit_range(self):
        rng = np.random.default_rng(1)
        image = rng.random((50, 50)) * 1000
        out = normalise_image(image)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_constant_image_is_zero(self):
        assert np.all(normalise_image(np.full((10, 10), 7.0)) == 0.0)

    def test_handles_nan_and_inf(self):
        image = np.array([[0.0, np.nan], [np.inf, 1.0]])
        out = normalise_image(image)
        assert np.isfinite(out).all()

    def test_monotonic(self):
        image = np.arange(100, dtype=np.float64).reshape(10, 10)
        out = normalise_image(image)
        flat = out.ravel()
        assert np.all(np.diff(flat) >= 0)


class TestFusionChannels:

    def test_three_channels_last_axis(self):
        """cpsam's patch embedding takes exactly 3 input channels."""
        mean = np.random.rand(32, 32)
        std = np.random.rand(32, 32)
        corr = np.random.rand(32, 32)
        out = fusion_channels(mean, std, corr)
        assert out.shape == (32, 32, 3)
        assert out.dtype == np.float32

    def test_channel_order_is_mean_std_correlation(self):
        mean = np.full((8, 8), 0.0)
        mean[0, 0] = 1.0
        std = np.full((8, 8), 0.0)
        std[1, 1] = 1.0
        corr = np.full((8, 8), 0.0)
        corr[2, 2] = 1.0
        out = fusion_channels(mean, std, corr, normalise=False)
        assert out[0, 0, 0] == 1.0
        assert out[1, 1, 1] == 1.0
        assert out[2, 2, 2] == 1.0

    def test_normalisation_puts_channels_on_one_scale(self):
        """Raw channels differ by orders of magnitude; without normalising,
        the brightest would dominate."""
        mean = np.random.rand(16, 16) * 5000
        std = np.random.rand(16, 16) * 50
        corr = np.random.rand(16, 16)
        out = fusion_channels(mean, std, corr)
        maxima = [out[..., c].max() for c in range(3)]
        assert all(0.9 <= m <= 1.0 for m in maxima)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="share a shape"):
            fusion_channels(np.zeros((8, 8)), np.zeros((8, 9)),
                            np.zeros((8, 8)))


class TestFindDuplicates:

    def test_identical_region_is_duplicate(self):
        a = [square(10, 10)]
        assert find_duplicates(a, list(a), shape=(50, 50)).tolist() == [True]

    def test_distant_region_is_not(self):
        a = [square(10, 10)]
        b = [square(40, 40)]
        assert find_duplicates(a, b, shape=(60, 60)).tolist() == [False]

    def test_close_centre_without_overlap_counts(self):
        """Two detections of one neuron can have near-coincident centres but
        little pixel overlap when one is much larger."""
        a = [square(20, 20, half=1)]
        b = [square(21, 21, half=8)]
        iou = 9 / (17 * 17)
        assert iou < 0.3
        assert find_duplicates(a, b, shape=(60, 60)).tolist() == [True]

    def test_overlap_with_distant_centre_counts(self):
        """Substantial overlap is enough on its own, with the centre test
        effectively disabled."""
        a = [square(20, 20, half=6)]          # spans 14..26
        b = [square(23, 23, half=6)]          # spans 17..29
        intersection = 10 * 10
        union = 169 + 169 - intersection
        assert intersection / union > 0.3     # 0.42
        assert find_duplicates(a, b, shape=(60, 60),
                               distance_threshold=1.0).tolist() == [True]

    def test_empty_inputs(self):
        assert find_duplicates([], [square(5, 5)], shape=(20, 20)).tolist() == [False]
        assert find_duplicates([square(5, 5)], [], shape=(20, 20)).tolist() == []


class TestFuseDecision:

    def test_disjoint_detections_are_both_kept(self):
        a = [square(10, 10)]
        b = [square(40, 40)]
        merged, counts = fuse_decision(a, b, shape=(60, 60))
        assert len(merged) == 2
        assert counts["n_added"] == 1
        assert counts["n_duplicate"] == 0

    def test_duplicate_is_dropped(self):
        a = [square(10, 10)]
        merged, counts = fuse_decision(a, [square(10, 10)], shape=(60, 60))
        assert len(merged) == 1
        assert counts["n_added"] == 0
        assert counts["n_duplicate"] == 1

    def test_primary_regions_always_survive(self):
        """Primary shapes are preserved, which the pixel-level inclusion and
        exclusion scores depend on."""
        a = [square(10, 10, half=3), square(30, 30, half=3)]
        merged, _ = fuse_decision(a, [square(10, 10, half=1)], shape=(60, 60))
        assert len(merged[0]) == 49
        assert len(merged[1]) == 49

    def test_union_recall_is_reachable(self):
        """Fusing must find every neuron that either method found."""
        from src.evaluate import centroid_scores

        gt = [square(10, 10), square(30, 30), square(50, 50)]
        found_by_a = [square(10, 10)]
        found_by_b = [square(30, 30)]

        merged, _ = fuse_decision(found_by_a, found_by_b, shape=(70, 70))
        fused = centroid_scores(gt, merged, shape=(70, 70))
        only_a = centroid_scores(gt, found_by_a, shape=(70, 70))
        only_b = centroid_scores(gt, found_by_b, shape=(70, 70))

        assert fused["recall"] == pytest.approx(2 / 3)
        assert fused["recall"] > only_a["recall"]
        assert fused["recall"] > only_b["recall"]

    def test_fusing_a_subset_adds_nothing(self):
        """If one detector's output is contained in the other's, fusion cannot
        gain recall -- the case that decides whether fusion is worthwhile."""
        a = [square(10, 10), square(30, 30)]
        b = [square(10, 10)]
        merged, counts = fuse_decision(a, b, shape=(60, 60))
        assert len(merged) == 2
        assert counts["n_added"] == 0

    def test_counts_reported(self):
        a = [square(10, 10), square(20, 20)]
        b = [square(10, 10), square(40, 40), square(50, 50)]
        _, counts = fuse_decision(a, b, shape=(60, 60))
        assert counts["n_primary"] == 2
        assert counts["n_secondary"] == 3
        assert counts["n_added"] == 2
        assert counts["n_duplicate"] == 1


class TestFuseScores:

    def test_weight_zero_is_cellpose_alone(self):
        prob = np.random.rand(16, 16)
        corr = np.random.rand(16, 16)
        out = fuse_scores(prob, corr, weight=0.0)
        assert np.abs(out - normalise_image(prob)).max() < 1e-6

    def test_weight_one_is_correlation_alone(self):
        prob = np.random.rand(16, 16)
        corr = np.random.rand(16, 16)
        out = fuse_scores(prob, corr, weight=1.0)
        assert np.abs(out - normalise_image(corr)).max() < 1e-6

    def test_midpoint_lies_between(self):
        prob = np.zeros((8, 8))
        prob[0, 0] = 1.0
        corr = np.zeros((8, 8))
        corr[7, 7] = 1.0
        out = fuse_scores(prob, corr, weight=0.5, normalise=False)
        assert out[0, 0] == pytest.approx(0.5)
        assert out[7, 7] == pytest.approx(0.5)

    def test_invalid_weight(self):
        with pytest.raises(ValueError, match="weight must be"):
            fuse_scores(np.zeros((4, 4)), np.zeros((4, 4)), weight=1.5)

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            fuse_scores(np.zeros((4, 4)), np.zeros((5, 5)))

    def test_normalisation_prevents_one_map_dominating(self):
        """Cell probability is logit-scaled, correlation is in [-1, 1]."""
        prob = np.random.rand(16, 16) * 100 - 50
        corr = np.random.rand(16, 16) * 2 - 1
        out = fuse_scores(prob, corr, weight=0.5)
        assert 0.0 <= out.min() and out.max() <= 1.0
