import math

import numpy as np

from samesh.metrics.mesh_segmentation import (
    Metrics,
    SegmentSizes,
    _compute_segment_sizes,
    _compute_directional_hamming_distance,
    _compute_rand_index,
    _compute_consistency_error,
)


class TestMetrics:
    def _sample_metrics(self, **overrides):
        defaults = dict(
            cut_discrepancy=0.5,
            hamming_distance_rm=0.1,
            hamming_distance_rf=0.2,
            hamming_distance=0.15,
            inv_rand_index=0.3,
            lce=0.05,
            gce=0.1,
        )
        defaults.update(overrides)
        return Metrics(**defaults)

    def test_check_bounds_valid(self):
        m = self._sample_metrics()
        assert m.check_bounds() is None

    def test_check_bounds_negative_hamming(self):
        m = self._sample_metrics(hamming_distance=-0.1)
        result = m.check_bounds()
        assert result is not None
        assert 'hamming_distance' in result

    def test_check_bounds_over_one(self):
        m = self._sample_metrics(inv_rand_index=1.5)
        result = m.check_bounds()
        assert result is not None
        assert 'inv_rand_index' in result

    def test_check_bounds_cut_discrepancy_none(self):
        m = self._sample_metrics(cut_discrepancy=None)
        assert m.check_bounds() is None

    def test_check_bounds_negative_cut_discrepancy(self):
        m = self._sample_metrics(cut_discrepancy=-0.1)
        result = m.check_bounds()
        assert result is not None

    def test_average(self):
        m1 = self._sample_metrics(hamming_distance=0.2)
        m2 = self._sample_metrics(hamming_distance=0.4)
        avg = Metrics.average([m1, m2])
        assert math.isclose(avg.hamming_distance, 0.3)

    def test_average_with_none_cut_discrepancy(self):
        m1 = self._sample_metrics(cut_discrepancy=None)
        m2 = self._sample_metrics(cut_discrepancy=0.6)
        avg = Metrics.average([m1, m2])
        assert math.isclose(avg.cut_discrepancy, 0.6)


class TestSegmentSizes:
    def test_check_bounds_valid(self):
        ss = SegmentSizes(
            total_faces=4,
            estimated=np.array([2, 2]),
            reference=np.array([2, 2]),
            intersect=np.array([[1, 1], [1, 1]]),
        )
        assert ss.check_bounds() is None

    def test_check_bounds_sum_mismatch(self):
        ss = SegmentSizes(
            total_faces=4,
            estimated=np.array([3, 2]),  # doesn't match intersect row sums
            reference=np.array([2, 2]),
            intersect=np.array([[1, 1], [1, 1]]),
        )
        result = ss.check_bounds()
        assert result is not None

    def test_check_bounds_negative(self):
        ss = SegmentSizes(
            total_faces=4,
            estimated=np.array([-1, 2]),
            reference=np.array([2, 2]),
            intersect=np.array([[1, 1], [1, 1]]),
        )
        result = ss.check_bounds()
        assert result is not None


class TestComputeSegmentSizes:
    def test_basic(self):
        estimated = np.array([0, 0, 1, 1], dtype=np.uint32)
        reference = np.array([0, 1, 0, 1], dtype=np.uint32)
        ss = _compute_segment_sizes(estimated, reference)
        assert ss.total_faces == 4
        assert np.array_equal(ss.estimated, [2, 2])
        assert np.array_equal(ss.reference, [2, 2])
        assert ss.intersect.shape == (2, 2)
        assert np.array_equal(ss.intersect, [[1, 1], [1, 1]])

    def test_identical(self):
        seg = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint32)
        ss = _compute_segment_sizes(seg, seg)
        # intersect diagonal should equal segment sizes
        for i in range(3):
            assert ss.intersect[i, i] == ss.estimated[i]


class TestDirectionalHammingDistance:
    def test_perfect_match(self):
        s2_sizes = np.array([2, 2])
        intersect = np.array([[2, 0], [0, 2]])
        result = _compute_directional_hamming_distance(s2_sizes, intersect)
        assert result == 0

    def test_complete_mismatch(self):
        s2_sizes = np.array([2, 2])
        intersect = np.array([[0, 2], [2, 0]])
        result = _compute_directional_hamming_distance(s2_sizes, intersect)
        assert result == 0  # max per row is 2, sum of s2 = 4, 4 - 4 = 0


class TestRandIndex:
    def test_identical(self):
        seg = np.array([0, 0, 1, 1], dtype=np.uint32)
        ss = _compute_segment_sizes(seg, seg)
        ri = _compute_rand_index(ss)
        assert math.isclose(ri, 1.0, abs_tol=1e-10)

    def test_different(self):
        est = np.array([0, 0, 1, 1], dtype=np.uint32)
        ref = np.array([0, 1, 0, 1], dtype=np.uint32)
        ss = _compute_segment_sizes(est, ref)
        ri = _compute_rand_index(ss)
        assert 0 <= ri <= 1


class TestConsistencyError:
    def test_identical(self):
        seg = np.array([0, 0, 1, 1], dtype=np.uint32)
        ss = _compute_segment_sizes(seg, seg)
        gce, lce = _compute_consistency_error(ss, seg, seg)
        assert math.isclose(gce, 0.0, abs_tol=1e-10)
        assert math.isclose(lce, 0.0, abs_tol=1e-10)

    def test_lce_leq_gce(self):
        est = np.array([0, 0, 1, 1, 2, 2], dtype=np.uint32)
        ref = np.array([0, 1, 1, 2, 2, 0], dtype=np.uint32)
        ss = _compute_segment_sizes(est, ref)
        gce, lce = _compute_consistency_error(ss, est, ref)
        assert lce <= gce + 1e-10
