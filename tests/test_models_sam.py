import sys
import types
from unittest import mock

import numpy as np
import pytest

# Mock sam2 before importing samesh.models.sam
sam2_mock = types.ModuleType('sam2')
sam2_build_mock = types.ModuleType('sam2.build_sam')
sam2_pred_mock = types.ModuleType('sam2.sam2_image_predictor')
sam2_auto_mock = types.ModuleType('sam2.automatic_mask_generator')
sam2_build_mock.build_sam2 = mock.MagicMock()
sam2_pred_mock.SAM2ImagePredictor = mock.MagicMock()
sam2_auto_mock.SAM2AutomaticMaskGenerator = mock.MagicMock()

sys.modules['sam2'] = sam2_mock
sys.modules['sam2.build_sam'] = sam2_build_mock
sys.modules['sam2.sam2_image_predictor'] = sam2_pred_mock
sys.modules['sam2.automatic_mask_generator'] = sam2_auto_mock

from samesh.models.sam import (
    combine_bmasks,
    decompose_mask,
    remove_artifacts,
    point_grid_from_mask,
)


class TestCombineBmasks:
    def test_basic(self):
        masks = np.array([
            [[True, False], [False, False]],
            [[False, True], [False, False]],
        ])
        result = combine_bmasks(masks)
        assert result.shape == (2, 2)
        assert result[0, 0] == 1
        assert result[0, 1] == 2
        assert result[1, 0] == 0
        assert result[1, 1] == 0

    def test_overlap_last_wins(self):
        masks = np.array([
            [[True, True], [False, False]],
            [[True, False], [False, False]],
        ])
        result = combine_bmasks(masks)
        assert result[0, 0] == 2
        assert result[0, 1] == 1

    def test_sorted_large_first(self):
        mask_small = np.zeros((4, 4), dtype=bool)
        mask_small[0, 0] = True
        mask_large = np.ones((4, 4), dtype=bool)
        masks = np.stack([mask_small, mask_large])
        result = combine_bmasks(masks, sort=True)
        assert result[0, 0] == 2
        assert result[1, 1] == 1

    def test_empty_masks(self):
        masks = np.zeros((2, 3, 3), dtype=bool)
        result = combine_bmasks(masks)
        assert np.all(result == 0)


class TestDecomposeMask:
    def test_basic(self):
        mask = np.array([[0, 1, 2], [1, 0, 2]])
        result = decompose_mask(mask)
        assert result.shape == (2, 2, 3)
        assert result[0, 0, 1] == True
        assert result[0, 1, 0] == True
        assert result[1, 0, 2] == True
        assert result[1, 1, 2] == True

    def test_single_label(self):
        mask = np.array([[0, 1], [0, 1]])
        result = decompose_mask(mask)
        assert result.shape == (1, 2, 2)

    def test_custom_background(self):
        mask = np.array([[5, 1], [5, 2]])
        result = decompose_mask(mask, background=5)
        assert result.shape == (2, 2, 2)


class TestRemoveArtifacts:
    def test_removes_small_islands(self):
        mask = np.zeros((10, 10), dtype=int)
        mask[0:5, 0:5] = 1
        mask[8, 8] = 1  # small island
        result = remove_artifacts(mask, mode='islands', min_area=5)
        assert result[8, 8] == 0
        assert result[2, 2] == 1

    def test_fills_small_holes(self):
        mask = np.ones((10, 10), dtype=int)
        mask[5, 5] = 0  # small hole
        result = remove_artifacts(mask, mode='holes', min_area=5)
        assert result[5, 5] == 1

    def test_invalid_mode_raises(self):
        mask = np.zeros((5, 5), dtype=int)
        with pytest.raises(AssertionError):
            remove_artifacts(mask, mode='invalid')


class TestPointGridFromMask:
    def test_basic(self):
        mask = np.ones((10, 10), dtype=bool)
        result = point_grid_from_mask(mask, n=5)
        assert result.shape == (5, 2)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    def test_empty_mask_raises(self):
        mask = np.zeros((10, 10), dtype=bool)
        with pytest.raises(ValueError, match='No valid points'):
            point_grid_from_mask(mask, n=5)

    def test_n_capped_by_valid_pixels(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[0, 0] = True
        mask[9, 9] = True
        result = point_grid_from_mask(mask, n=100)
        assert result.shape[0] == 2

    def test_sorted_output(self):
        mask = np.ones((20, 20), dtype=bool)
        result = point_grid_from_mask(mask, n=10)
        for i in range(len(result) - 1):
            assert result[i, 0] <= result[i + 1, 0]
