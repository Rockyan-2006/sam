import torch
import math

from samesh.utils.math import discretize, undiscretize, range_norm


class TestDiscretize:
    def test_basic(self):
        t = torch.tensor([0.0])
        result = discretize(t)
        assert result.dtype == torch.long
        assert result.item() == 64

    def test_lower_bound(self):
        t = torch.tensor([-1.0])
        result = discretize(t)
        assert result.item() == 0

    def test_upper_bound(self):
        t = torch.tensor([1.0])
        result = discretize(t)
        assert result.item() == 128

    def test_custom_bounds_and_resolution(self):
        t = torch.tensor([5.0])
        result = discretize(t, lb=0, ub=10, resolution=100)
        assert result.item() == 50

    def test_batch(self):
        t = torch.tensor([-1.0, 0.0, 1.0])
        result = discretize(t)
        assert result.tolist() == [0, 64, 128]


class TestUndiscretize:
    def test_basic(self):
        t = torch.tensor([64])
        result = undiscretize(t)
        assert result.dtype == torch.float32
        assert math.isclose(result.item(), 0.0)

    def test_lower_bound(self):
        t = torch.tensor([0])
        result = undiscretize(t)
        assert math.isclose(result.item(), -1.0)

    def test_upper_bound(self):
        t = torch.tensor([128])
        result = undiscretize(t)
        assert math.isclose(result.item(), 1.0)

    def test_roundtrip(self):
        original = torch.tensor([0.5, -0.5, 0.0])
        discretized = discretize(original)
        recovered = undiscretize(discretized)
        for o, r in zip(original.tolist(), recovered.tolist()):
            assert abs(o - r) < 0.02  # within resolution tolerance

    def test_custom_bounds(self):
        t = torch.tensor([50])
        result = undiscretize(t, lb=0, ub=10, resolution=100)
        assert math.isclose(result.item(), 5.0)


class TestRangeNorm:
    def test_basic(self):
        t = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        result = range_norm(t)
        assert result.min().item() < 0.01
        assert abs(result.max().item() - 1.0) < 0.01

    def test_custom_bounds(self):
        t = torch.tensor([2.0, 4.0, 6.0])
        result = range_norm(t, lb=0.0, ub=10.0)
        assert math.isclose(result[0].item(), 0.2, abs_tol=1e-6)
        assert math.isclose(result[1].item(), 0.4, abs_tol=1e-6)
        assert math.isclose(result[2].item(), 0.6, abs_tol=1e-6)

    def test_with_offset(self):
        t = torch.tensor([5.0, 10.0])
        result = range_norm(t, offset=1.0)
        # lb = 5.0 - 1.0 = 4.0, ub = 10.0
        expected_0 = (5.0 - 4.0) / (10.0 - 4.0 + 1e-8)
        assert math.isclose(result[0].item(), expected_0, abs_tol=1e-6)

    def test_constant_tensor(self):
        t = torch.tensor([3.0, 3.0, 3.0])
        result = range_norm(t)
        # lb == ub, eps prevents division by zero
        assert torch.all(torch.isfinite(result))
