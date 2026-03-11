#!/usr/bin/env python
"""
Bake transforms of every node in a glTF/GLB file directly into the geometry
vertices so that the final file no longer contains hidden coordinate-system
rotations (例如 Z-up→Y-up 的根节点旋转)。

运行后，mesh 与 point cloud 会处于同一世界坐标系（通常为 Y-up），
便于后续的采样、分割与可视化。

用法：
    python bake_transforms.py --input_dir DATASET_DIR --output_dir FIXED_DIR

依赖：trimesh, tqdm
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import List

import trimesh  # type: ignore
from tqdm import tqdm  # type: ignore


def bake_scene(scene: trimesh.Scene) -> trimesh.Scene:
    """Return a copy of *scene* whose geometry已 bake全部变换。"""
    # trimesh 已提供便捷方法：concatenate=True 时自动将所有节点的
    # 变换烤入顶点并合并成一个单独的 Trimesh。
    baked_mesh = scene.dump(concatenate=True)
    # 重新封装成 Scene，仅含单一几何，方便保持与原来的 Scene 一致性
    baked_scene = trimesh.Scene()
    baked_scene.add_geometry(baked_mesh)
    return baked_scene


def collect_glb_files(root: pathlib.Path) -> List[pathlib.Path]:
    """Recursively collect all *.glb under *root*."""
    return list(root.rglob("*.glb"))


def process_one(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Bake transforms for a single GLB file and write to *dst_path*."""
    # 确保输出目录存在
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    # 关闭自动处理，以免 trimesh 自行修改坐标系
    scene = trimesh.load(src_path, force="scene", process=False)
    baked_scene = bake_scene(scene)

    # 使用 trimesh 的 glTF 导出。保持原始的 glb 二进制格式
    baked_scene.export(dst_path)


def main(argv: List[str] | None = None) -> None:  # noqa: D401
    parser = argparse.ArgumentParser(description="Bake transforms into GLB geometry")
    parser.add_argument("--input_dir", required=True, help="Directory containing original .glb files")
    parser.add_argument("--output_dir", required=True, help="Directory to save baked .glb files")

    args = parser.parse_args(argv)
    in_root = pathlib.Path(args.input_dir).expanduser().resolve()
    out_root = pathlib.Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    glb_files = collect_glb_files(in_root)
    if not glb_files:
        print(f"[INFO] No .glb found under {in_root}")
        return

    for src_path in tqdm(glb_files, desc="Baking GLB files"):
        rel = src_path.relative_to(in_root)
        dst_path = out_root / rel
        try:
            process_one(src_path, dst_path)
        except Exception as e:  # pragma: no cover
            print(f"[ERROR] Failed to process {src_path}: {e}")


if __name__ == "__main__":
    main()
