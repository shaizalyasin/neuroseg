"""Tests for src/regions.py"""

import numpy as np
import pytest

from src.regions import (
    labels_to_regions,
    region_centroids,
    regions_from_json,
    regions_to_labels,
)


class TestRegionsFromJson:

    def test_parses_coordinates(self):
        data = [{"coordinates": [[1, 2], [1, 3]]}]
        regions = regions_from_json(data)
        assert len(regions) == 1
        assert regions[0].shape == (2, 2)
        assert regions[0].tolist() == [[1, 2], [1, 3]]

    def test_preserves_order(self):
        """Centroid matching is greedy in ground-truth order, so the order
        in regions.json is part of the metric."""
        data = [{"coordinates": [[i, i]]} for i in range(5)]
        regions = regions_from_json(data)
        assert [int(r[0, 0]) for r in regions] == [0, 1, 2, 3, 4]

    def test_empty_region(self):
        regions = regions_from_json([{"coordinates": []}])
        assert regions[0].shape == (0, 2)

    def test_missing_key(self):
        regions = regions_from_json([{}])
        assert regions[0].shape == (0, 2)


class TestRegionsToLabels:

    def test_rasterises(self):
        regions = [np.array([[0, 0], [0, 1]]), np.array([[5, 5]])]
        labels = regions_to_labels(regions, (10, 10))
        assert labels[0, 0] == 1
        assert labels[0, 1] == 1
        assert labels[5, 5] == 2
        assert labels.max() == 2

    def test_out_of_bounds_ignored(self):
        regions = [np.array([[0, 0], [99, 99], [-1, -1]])]
        labels = regions_to_labels(regions, (10, 10))
        assert labels[0, 0] == 1
        assert labels.sum() == 1

    def test_warns_on_overlap(self):
        """A label image cannot represent two neurons sharing a pixel."""
        regions = [np.array([[1, 1]]), np.array([[1, 1]])]
        with pytest.warns(UserWarning, match="more than one"):
            labels = regions_to_labels(regions, (5, 5))
        assert labels[1, 1] == 2

    def test_no_warning_without_overlap(self):
        import warnings
        regions = [np.array([[1, 1]]), np.array([[2, 2]])]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            regions_to_labels(regions, (5, 5))

    def test_empty_regions_skipped(self):
        regions = [np.zeros((0, 2), dtype=np.int32), np.array([[1, 1]])]
        labels = regions_to_labels(regions, (5, 5))
        assert labels[1, 1] == 2
        assert labels.max() == 2


class TestLabelsToRegions:

    def test_roundtrip(self):
        regions = [np.array([[0, 0], [0, 1]]), np.array([[5, 5]])]
        labels = regions_to_labels(regions, (10, 10))
        back = labels_to_regions(labels)
        assert len(back) == 2
        assert {tuple(p) for p in back[0].tolist()} == {(0, 0), (0, 1)}
        assert back[1].tolist() == [[5, 5]]

    def test_empty_label_image(self):
        assert labels_to_regions(np.zeros((5, 5), dtype=np.int32)) == []

    def test_skips_gaps_in_label_values(self):
        labels = np.zeros((5, 5), dtype=np.int32)
        labels[0, 0] = 1
        labels[1, 1] = 7
        regions = labels_to_regions(labels)
        assert len(regions) == 2

    def test_ascending_label_order(self):
        labels = np.zeros((5, 5), dtype=np.int32)
        labels[4, 4] = 1
        labels[0, 0] = 2
        regions = labels_to_regions(labels)
        assert regions[0].tolist() == [[4, 4]]
        assert regions[1].tolist() == [[0, 0]]

    def test_matches_naive_implementation(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 6, size=(40, 40)).astype(np.int32)
        fast = labels_to_regions(labels)
        naive = [np.argwhere(labels == i) for i in range(1, labels.max() + 1)]
        assert len(fast) == len(naive)
        for got, want in zip(fast, naive, strict=True):
            assert {tuple(p) for p in got.tolist()} == {tuple(p) for p in want.tolist()}


class TestRegionCentroids:

    def test_unweighted_mean(self):
        """Must stay a plain mean: this is the benchmark's definition."""
        regions = [np.array([[0, 0], [0, 2], [2, 0], [2, 2]])]
        centres = region_centroids(regions)
        assert centres[0].tolist() == [1.0, 1.0]

    def test_shape(self):
        regions = [np.array([[1, 1]]), np.array([[2, 2]])]
        assert region_centroids(regions).shape == (2, 2)

    def test_empty_region_is_nan(self):
        centres = region_centroids([np.zeros((0, 2), dtype=np.int32)])
        assert np.isnan(centres).all()

    def test_no_regions(self):
        assert region_centroids([]).shape == (0, 2)
