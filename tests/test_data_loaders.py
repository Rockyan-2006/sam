import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from trimesh.base import Trimesh, Scene

from samesh.data.loaders import (
    remove_texture,
    scene2mesh,
    scene2scene_no_transform,
    COLORS,
)
from samesh.metrics.mesh_segmentation import seg_from_face2label


def _make_simple_mesh():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    return Trimesh(vertices=verts, faces=faces, process=False)


def _make_simple_scene():
    mesh1 = trimesh.creation.box(extents=(1, 1, 1))
    mesh2 = trimesh.creation.box(extents=(1, 1, 1))
    scene = Scene()
    scene.add_geometry(mesh1, node_name='mesh1', geom_name='mesh1')
    scene.add_geometry(mesh2, node_name='mesh2', geom_name='mesh2', transform=np.eye(4))
    return scene


class TestRemoveTexture:
    def test_mesh(self):
        mesh = _make_simple_mesh()
        result = remove_texture(mesh, material='material_diffuse')
        assert hasattr(result.visual, 'face_colors')

    def test_scene(self):
        scene = _make_simple_scene()
        result = remove_texture(scene, material='material_ambient')
        for _, geom in result.geometry.items():
            assert hasattr(geom.visual, 'face_colors')

    def test_vertex_visual_kind(self):
        mesh = _make_simple_mesh()
        result = remove_texture(mesh, visual_kind='vertex')
        assert hasattr(result.visual, 'vertex_colors')

    def test_invalid_visual_kind(self):
        mesh = _make_simple_mesh()
        try:
            remove_texture(mesh, visual_kind='invalid')
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert 'invalid' in str(e).lower()


class TestScene2Mesh:
    def test_basic(self):
        scene = _make_simple_scene()
        mesh = scene2mesh(scene)
        assert isinstance(mesh, Trimesh)
        assert len(mesh.faces) > 0

    def test_empty_scene(self):
        scene = Scene()
        result = scene2mesh(scene)
        assert result is None


class TestScene2SceneNoTransform:
    def test_transforms_removed(self):
        scene = _make_simple_scene()
        result = scene2scene_no_transform(scene)
        for name in result.geometry:
            if name in result.graph:
                pose, _ = result.graph[name]
                assert np.allclose(pose, np.eye(4))


class TestSegFromFace2label:
    def test_basic(self):
        data = {"0": 0, "1": 1, "2": 0, "3": 2}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = seg_from_face2label(f.name)
        assert result.dtype == np.uint32
        assert list(result) == [0, 1, 0, 2]

    def test_unordered_keys(self):
        data = {"3": 2, "0": 0, "2": 0, "1": 1}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.flush()
            result = seg_from_face2label(f.name)
        assert list(result) == [0, 1, 0, 2]
