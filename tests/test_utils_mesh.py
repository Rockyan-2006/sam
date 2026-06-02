import numpy as np
import trimesh
from trimesh.base import Trimesh

from samesh.utils.mesh import (
    handle_pose,
    transform,
    bounding_box,
    bounding_box_centroid,
    norm_mesh,
    duplicate_verts,
)


def _make_triangle_mesh():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]])
    return Trimesh(vertices=verts, faces=faces, process=False)


def _make_box_mesh():
    verts = np.array([
        [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
        [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 3, 7], [0, 7, 4],
        [1, 2, 6], [1, 6, 5],
    ])
    return Trimesh(vertices=verts, faces=faces, process=False)


class TestHandlePose:
    def test_identity_returns_exact_identity(self):
        pose = np.eye(4) + 1e-8 * np.ones((4, 4))
        result = handle_pose(pose)
        assert np.allclose(result, np.eye(4))

    def test_non_identity_unchanged(self):
        pose = np.array([
            [1, 0, 0, 5],
            [0, 1, 0, 3],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ], dtype=np.float64)
        result = handle_pose(pose)
        assert np.array_equal(result, pose)


class TestTransform:
    def test_identity(self):
        verts = np.array([[1.0, 2.0, 3.0]])
        result = transform(np.eye(4), verts)
        assert np.allclose(result, verts)

    def test_translation(self):
        pose = np.eye(4)
        pose[:3, 3] = [10, 20, 30]
        verts = np.array([[1.0, 2.0, 3.0]])
        result = transform(pose, verts)
        assert np.allclose(result, [[11.0, 22.0, 33.0]])

    def test_rotation_90_z(self):
        pose = np.eye(4)
        pose[:2, :2] = [[0, -1], [1, 0]]
        verts = np.array([[1.0, 0.0, 0.0]])
        result = transform(pose, verts)
        assert np.allclose(result, [[0.0, 1.0, 0.0]], atol=1e-10)

    def test_batch(self):
        verts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        result = transform(np.eye(4), verts)
        assert result.shape == (2, 3)
        assert np.allclose(result, verts)


class TestBoundingBox:
    def test_basic(self):
        verts = np.array([[0, 0, 0], [1, 2, 3], [-1, -2, -3]], dtype=np.float64)
        bb = bounding_box(verts)
        assert bb.shape == (2, 3)
        assert np.allclose(bb[0], [-1, -2, -3])
        assert np.allclose(bb[1], [1, 2, 3])


class TestBoundingBoxCentroid:
    def test_symmetric(self):
        verts = np.array([[-1, -1, -1], [1, 1, 1]], dtype=np.float64)
        c = bounding_box_centroid(verts)
        assert np.allclose(c, [0, 0, 0])

    def test_offset(self):
        verts = np.array([[0, 0, 0], [4, 6, 8]], dtype=np.float64)
        c = bounding_box_centroid(verts)
        assert np.allclose(c, [2, 3, 4])


class TestNormMesh:
    def test_centroid_at_origin(self):
        mesh = _make_box_mesh()
        mesh = norm_mesh(mesh)
        centroid = bounding_box_centroid(mesh.vertices)
        assert np.allclose(centroid, [0, 0, 0], atol=1e-3)

    def test_within_unit_bounds(self):
        mesh = _make_box_mesh()
        mesh = norm_mesh(mesh)
        assert mesh.vertices.max() < 1.0
        assert mesh.vertices.min() > -1.0

    def test_single_face(self):
        mesh = _make_triangle_mesh()
        mesh = norm_mesh(mesh)
        assert np.all(np.abs(mesh.vertices) <= 1.0)


class TestDuplicateVerts:
    def test_output_shape(self):
        mesh = _make_triangle_mesh()
        dup = duplicate_verts(mesh)
        # 1 face * 3 verts = 3 vertices, 1 face with sequential indices
        assert dup.vertices.shape == (3, 3)
        assert dup.faces.shape == (1, 3)

    def test_faces_sequential(self):
        mesh = _make_box_mesh()
        dup = duplicate_verts(mesh)
        n_faces = len(mesh.faces)
        assert dup.vertices.shape[0] == n_faces * 3
        expected_faces = np.arange(n_faces * 3).reshape(-1, 3)
        assert np.array_equal(dup.faces, expected_faces)

    def test_vertex_positions(self):
        mesh = _make_triangle_mesh()
        dup = duplicate_verts(mesh)
        # vertices should match original face vertex positions
        expected = mesh.vertices[mesh.faces.reshape(-1)]
        assert np.allclose(dup.vertices, expected)
