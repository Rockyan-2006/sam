from collections import defaultdict

import numpy as np
import trimesh
from numpy.random import RandomState
from trimesh.base import Trimesh, Scene

from samesh.data.common import NumpyTensor, TorchTensor


def duplicate_verts(mesh: Trimesh) -> Trimesh:
    """
    Call before coloring mesh to avoid face interpolation since openGL stores color attributes per vertex.

        ...
        mesh = duplicate_verts(mesh)
        mesh.visual.face_colors = colors
        ...

    NOTE: removes visuals for verticies, but preserves for faces.
    """
    verts = mesh.vertices[mesh.faces.reshape(-1), :]
    faces = np.arange(0, verts.shape[0])
    faces = faces.reshape(-1, 3)
    
    # 处理不同类型的visual对象
    face_colors = None
    if hasattr(mesh.visual, 'face_colors'):
        face_colors = mesh.visual.face_colors
    elif hasattr(mesh.visual, 'to_color') and mesh.visual.to_color() is not None:
        # 对于纹理mesh，尝试转换为颜色
        try:
            face_colors = mesh.visual.to_color().face_colors
        except:
            # 如果转换失败，使用默认颜色
            face_colors = None
    
    return Trimesh(vertices=verts, faces=faces, face_colors=face_colors, process=False)


def handle_pose(pose: NumpyTensor['4 4']) -> NumpyTensor['4 4']:
    """
    Handles common case that results in numerical instability in rendering faceids:

        ...
        pose, _ = scene.graph[name]
        pose = handle_pose(pose)
        ...
    """
    identity = np.eye(4)
    if np.allclose(pose, identity, atol=1e-6):
        return identity
    return pose


def transform(pose: NumpyTensor['4 4'], vertices: NumpyTensor['nv 3']) -> NumpyTensor['nv 3']:
    """
    """
    homogeneous = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
    return (pose @ homogeneous.T).T[:, :3]


def concat_scene_vertices(scene: Scene) -> NumpyTensor['nv 3']:
    """
    """
    verts = []
    for name, geom in scene.geometry.items():
        if name in scene.graph:
            pose, _ = scene.graph[name]
            pose = handle_pose(pose)
            geom.vertices = transform(pose, geom.vertices)
        verts.append(geom.vertices)
    return np.concatenate(verts)


def bounding_box(vertices: NumpyTensor['n 3']) -> NumpyTensor['2 3']:
    """
    Compute bounding box from vertices.
    """
    return np.array([vertices.min(axis=0), vertices.max(axis=0)])


def bounding_box_centroid(vertices: NumpyTensor['n 3']) -> NumpyTensor['3']:
    """
    Compute bounding box centroid from vertices.
    """
    return bounding_box(vertices).mean(axis=0)


def norm_mesh(mesh: Trimesh) -> Trimesh:
    """
    Normalize mesh vertices to bounding box [-1, 1]. 
    
    NOTE:: In place operation that consumes mesh.
    """
    centroid = bounding_box_centroid(mesh.vertices)
    mesh.vertices -= centroid
    
    # 计算最大范围并正确缩放到 [-1, 1]
    extent = np.abs(mesh.vertices).max()
    if extent > 1e-8:  # 避免除零
        mesh.vertices /= extent
    mesh.vertices *= (1 - 1e-3)
    return mesh


def norm_scene(scene: Scene) -> Scene:
    """
    Normalize scene vertices to bounding box [-1, 1]. 
    
    NOTE:: In place operation that consumes scene.
    """
    centroid = bounding_box_centroid(concat_scene_vertices(scene))
    for geom in scene.geometry.values():
        geom.vertices -= centroid
    extent = np.abs(concat_scene_vertices(scene)).max()
    for geom in scene.geometry.values():
        geom.vertices /= extent
        geom.vertices *= (1 - 1e-3)
    return scene


def build_face_adjacency_graph(mesh: Trimesh) -> tuple[NumpyTensor, dict[int, set[int]]]:
    edges = trimesh.graph.face_adjacency(mesh=mesh)
    graph = defaultdict(set)
    for face1, face2 in edges:
        graph[face1].add(face2)
        graph[face2].add(face1)
    return edges, graph


def find_connected_components(
    mesh: Trimesh,
    face_labels: dict[int, int] | NumpyTensor,
    graph: dict[int, set[int]] | None = None,
) -> list[set[int]]:
    if graph is None:
        _, graph = build_face_adjacency_graph(mesh)

    is_array = isinstance(face_labels, np.ndarray)

    components = []
    visited: set[int] = set()

    def dfs(source: int):
        stack = [source]
        comp = {source}
        visited.add(source)
        while stack:
            node = stack.pop()
            node_label = face_labels[node] if is_array else face_labels.get(node)
            for adj in graph[node]:
                if adj in visited:
                    continue
                adj_label = face_labels[adj] if is_array else face_labels.get(adj)
                if adj_label is None:
                    continue
                if adj_label == node_label:
                    stack.append(adj)
                    comp.add(adj)
                    visited.add(adj)
        components.append(comp)

    for face in range(len(mesh.faces)):
        if face in visited:
            continue
        if is_array or face in face_labels:
            dfs(face)

    return components


def random_color_palette(n: int, background: NumpyTensor = np.array([0, 0, 0]), seed: int = 0) -> NumpyTensor:
    palette = RandomState(seed).randint(0, 255, (n, 3))
    palette[0] = background
    return palette


def colormap_mesh_faces(
    mesh: Trimesh,
    face_labels: dict[int, int] | NumpyTensor,
    background: NumpyTensor = np.array([0, 0, 0]),
) -> Trimesh:
    if isinstance(face_labels, np.ndarray):
        num_labels = int(np.max(face_labels)) + 1
    else:
        num_labels = max(face_labels.values()) + 1
    palette = random_color_palette(num_labels + 1, background=background)
    mesh = duplicate_verts(mesh)
    if isinstance(face_labels, np.ndarray):
        mesh.visual.face_colors[:, :3] = palette[face_labels][:, :3]
    else:
        for face, label in face_labels.items():
            mesh.visual.face_colors[face, :3] = palette[label]
    return mesh


# if __name__ == "__main__":
#     from samesh.data.loaders import read_mesh
#     mesh = read_mesh('/home/ubuntu/meshseg/tests/examples/0ba4ae3aa97b4298866a2903de4fd1e7.glb')
    
#     mesh.export('/home/ubuntu/meshseg/tests/examples/0ba4ae3aa97b4298866a2903de4fd1e7.obj')
#     print(mesh.faces)
#     print(mesh.vertices[mesh.faces[:, 0]])
#     mesh = order_faces(mesh)
#     print(mesh.faces)
#     print(mesh.vertices[mesh.faces[:, 0]])
    
#     mesh.export('/home/ubuntu/meshseg/tests/examples/0ba4ae3aa97b4298866a2903de4fd1e7_sorted.obj')
#     print(mesh.vertices.max(), mesh.vertices.min())
#     mesh = norm_mesh(mesh)
#     print(mesh.vertices.max(), mesh.vertices.min())
#     mesh.export('/home/ubuntu/meshseg/tests/examples/0ba4ae3aa97b4298866a2903de4fd1e7_norm.obj')

#     print(mesh.vertices.shape)
#     print(mesh.faces.shape)
#     print(mesh.vertices[mesh.faces].shape)