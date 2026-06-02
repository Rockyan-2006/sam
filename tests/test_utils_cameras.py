import numpy as np
import torch

from samesh.utils.cameras import (
    matrix3x4_to_4x4,
    view_matrix,
    sample_view_matrices,
    sample_view_matrices_polyhedra,
    cam2world_opengl2pytorch3d,
)


class TestMatrix3x4To4x4:
    def test_shape(self):
        m = torch.rand(2, 3, 4)
        result = matrix3x4_to_4x4(m)
        assert result.shape == (2, 4, 4)

    def test_last_row(self):
        m = torch.rand(1, 3, 4)
        result = matrix3x4_to_4x4(m)
        assert torch.allclose(result[0, 3, :3], torch.zeros(3))
        assert result[0, 3, 3].item() == 1.0

    def test_preserves_top_rows(self):
        m = torch.rand(1, 3, 4)
        result = matrix3x4_to_4x4(m)
        assert torch.allclose(result[0, :3, :], m[0])


class TestViewMatrix:
    def test_basic_output_shape(self):
        cam_pos = torch.tensor([[0.0, 0.0, 1.0]])
        lookat = torch.tensor([[0.0, 0.0, 0.0]])
        result = view_matrix(cam_pos, lookat)
        assert result.shape == (1, 4, 4)

    def test_1d_input(self):
        cam_pos = torch.tensor([0.0, 0.0, 1.0])
        lookat = torch.tensor([0.0, 0.0, 0.0])
        result = view_matrix(cam_pos, lookat)
        assert result.shape == (1, 4, 4)

    def test_camera_position_preserved(self):
        cam_pos = torch.tensor([[0.0, 0.0, 5.0]])
        lookat = torch.tensor([[0.0, 0.0, 0.0]])
        result = view_matrix(cam_pos, lookat)
        # translation column should be close to camera position
        translation = result[0, :3, 3]
        assert torch.allclose(translation, cam_pos[0].float(), atol=1e-4)

    def test_last_row(self):
        cam_pos = torch.tensor([[1.0, 2.0, 3.0]])
        lookat = torch.tensor([[0.0, 0.0, 0.0]])
        result = view_matrix(cam_pos, lookat)
        assert torch.allclose(result[0, 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_orthogonal_axes(self):
        cam_pos = torch.tensor([[1.0, 0.0, 0.0]])
        lookat = torch.tensor([[0.0, 0.0, 0.0]])
        result = view_matrix(cam_pos, lookat)
        R = result[0, :3, :3]
        # R columns should be orthonormal
        assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-5)

    def test_batch(self):
        cam_pos = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        lookat = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        result = view_matrix(cam_pos, lookat)
        assert result.shape == (2, 4, 4)


class TestSampleViewMatrices:
    def test_output_shape(self):
        result = sample_view_matrices(5, radius=2.0)
        assert result.shape == (5, 4, 4)

    def test_last_row(self):
        result = sample_view_matrices(3, radius=1.0)
        for i in range(3):
            assert torch.allclose(result[i, 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_camera_distance(self):
        radius = 3.0
        result = sample_view_matrices(10, radius=radius)
        for i in range(10):
            pos = result[i, :3, 3]
            dist = torch.norm(pos)
            assert abs(dist.item() - radius) < 0.1


class TestSampleViewMatricesPolyhedra:
    def test_icosahedron(self):
        result = sample_view_matrices_polyhedra('icosahedron', radius=1.0)
        assert result.shape == (12, 4, 4)

    def test_cube(self):
        result = sample_view_matrices_polyhedra('cube', radius=2.0)
        assert result.shape == (8, 4, 4)


class TestCam2worldOpengl2Pytorch3d:
    def test_shape(self):
        cam2world = torch.eye(4)
        result = cam2world_opengl2pytorch3d(cam2world)
        assert result.shape == (4, 4)

    def test_numpy_input(self):
        cam2world = np.eye(4).astype(np.float32)
        result = cam2world_opengl2pytorch3d(cam2world)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (4, 4)

    def test_identity_flips(self):
        cam2world = torch.eye(4)
        result = cam2world_opengl2pytorch3d(cam2world)
        # x and z columns are negated for identity
        assert result[0, 0].item() == -1.0
        assert result[2, 2].item() == -1.0
        assert result[1, 1].item() == 1.0
