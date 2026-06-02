#!/usr/bin/env python3
"""
脚本用于处理dataset目录中的GLB文件，使用matte模式进行mesh分割
保存matte模式下带纹理的渲染图，以及分割完毕后的GLB文件
"""

import os
import sys
import glob
import copy
import traceback
from pathlib import Path
from natsort import natsorted
from omegaconf import OmegaConf

# 添加src路径到Python路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

# 也可以尝试直接添加项目根目录
sys.path.insert(0, str(project_root))

from samesh.models.sam_mesh import segment_mesh


def process_dataset_meshes(
    dataset_dir: str = "/home/liuyifan/data/code/samesh/dataset",
    config_path: str = "/home/liuyifan/data/code/samesh/configs/mesh_segmentation_matte.yaml",
    output_base: str = "/home/liuyifan/data/code/samesh/outputs/dataset_matte_segmentation"
):
    """
    处理dataset目录中的GLB文件，使用matte模式进行分割
    
    Args:
        dataset_dir: dataset目录路径
        config_path: 配置文件路径
        output_base: 输出基础目录路径
    """
    # 加载配置
    config = OmegaConf.load(config_path)
    
    # 设置输出目录 - 覆盖配置文件中的设置
    config.output = output_base
    
    # 获取所有GLB文件
    pattern = os.path.join(dataset_dir, "*.glb")
    filenames = glob.glob(pattern)
    filenames = [Path(f) for f in filenames]
    filenames = natsorted(filenames)
    
    print(f"找到 {len(filenames)} 个GLB文件需要处理")
    print(f"使用模式: {config.sam_mesh.use_modes}")
    print(f"输出目录: {config.output}")
    print(f"缓存目录: {config.cache}")
    
    # 处理每个文件
    successful_files = []
    failed_files = []
    
    for i, filename in enumerate(filenames):
        print(f"\n{'='*60}")
        print(f"处理第 {i+1}/{len(filenames)} 个文件: {filename.name}")
        print(f"{'='*60}")
        
        try:
            # 为每个文件创建单独的配置副本
            file_config = copy.deepcopy(config)
            
            print(f"开始分割处理...")
            # 调用segment_mesh函数，设置visualize=True以保存渲染图
            # texture=True保持纹理信息
            tmesh_colored = segment_mesh(
                filename=filename,
                config=file_config,
                visualize=True,  # 保存渲染图像
                extension='glb',
                target_labels=None,
                texture=True  # 保持纹理
            )
            
            print(f"✅ 成功处理: {filename.name}")
            successful_files.append(filename.name)
            
        except Exception as e:
            print(f"❌ 处理文件 {filename.name} 时出错:")
            print(f"错误类型: {type(e).__name__}")
            print(f"错误信息: {str(e)}")
            print(f"错误位置:")
            traceback.print_exc()
            print(f"{'='*60}")
            
            failed_files.append((filename.name, str(e)))
            continue
    
    # 处理结果总结
    print(f"\n{'='*80}")
    print(f"处理结果总结:")
    print(f"{'='*80}")
    print(f"总文件数: {len(filenames)}")
    print(f"成功处理: {len(successful_files)} 个")
    print(f"处理失败: {len(failed_files)} 个")
    
    if successful_files:
        print(f"\n✅ 成功处理的文件:")
        for file in successful_files:
            print(f"  - {file}")
        print(f"\n输出文件保存在: {config.output}")
        print(f"渲染图像保存在各个文件的子目录中的 *_visualized 文件夹内")
    
    if failed_files:
        print(f"\n❌ 处理失败的文件:")
        for file, error in failed_files:
            print(f"  - {file}: {error}")
        print(f"\n详细错误信息请查看上方的完整堆栈跟踪")
    
    # 根据结果设置退出码
    if failed_files and not successful_files:
        print(f"\n⚠️  所有文件处理失败!")
        sys.exit(1)
    elif failed_files:
        print(f"\n⚠️  部分文件处理失败，请检查错误信息")
        sys.exit(2)
    else:
        print(f"\n🎉 所有文件处理成功!")
        sys.exit(0)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="处理dataset目录中的GLB文件，使用matte模式进行mesh分割"
    )
    parser.add_argument(
        "--dataset_dir", 
        type=str, 
        default="/home/liuyifan/data/code/samesh/dataset",
        help="dataset目录路径"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="/home/liuyifan/data/code/samesh/configs/mesh_segmentation_matte.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="/home/liuyifan/data/code/samesh/outputs/dataset_matte_segmentation",
        help="输出基础目录路径"
    )
    
    args = parser.parse_args()
    
    # 检查dataset目录是否存在
    if not os.path.exists(args.dataset_dir):
        print(f"错误: dataset目录不存在: {args.dataset_dir}")
        sys.exit(1)
    
    # 检查配置文件是否存在
    if not os.path.exists(args.config):
        print(f"错误: 配置文件不存在: {args.config}")
        sys.exit(1)
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 开始处理
    process_dataset_meshes(
        dataset_dir=args.dataset_dir,
        config_path=args.config,
        output_base=args.output
    )


if __name__ == "__main__":
    main()
