"""
数据预处理脚本
遍历BBC_images和ChinaDaily_images文件夹，生成图片元数据CSV文件
"""

import os
import pandas as pd
import hashlib
from pathlib import Path
from tqdm import tqdm

def generate_image_id(file_path):
    """根据文件路径生成唯一的图片ID"""
    # 使用文件路径的MD5哈希作为唯一ID
    return hashlib.md5(file_path.encode()).hexdigest()[:16]

def create_image_metadata():
    """创建图片元数据CSV文件"""

    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    # 存储所有图片元数据
    image_data = []

    # 处理BBC_images文件夹
    bbc_folder = Path("BBC_images")
    if bbc_folder.exists():
        print(f"正在处理BBC_images文件夹...")
        for img_file in tqdm(bbc_folder.rglob('*')):
            if img_file.suffix.lower() in image_extensions:
                # 生成相对路径
                relative_path = str(img_file)
                image_id = generate_image_id(relative_path)

                image_data.append({
                    'image_id': image_id,
                    'file_path': relative_path,
                    'source': 'BBC',
                    'file_name': img_file.name,
                    'file_size': img_file.stat().st_size if img_file.exists() else 0
                })

    # 处理ChinaDaily_images文件夹
    china_daily_folder = Path("ChinaDaily_images")
    if china_daily_folder.exists():
        print(f"正在处理ChinaDaily_images文件夹...")
        for img_file in tqdm(china_daily_folder.rglob('*')):
            if img_file.suffix.lower() in image_extensions:
                # 生成相对路径
                relative_path = str(img_file)
                image_id = generate_image_id(relative_path)

                image_data.append({
                    'image_id': image_id,
                    'file_path': relative_path,
                    'source': 'ChinaDaily',
                    'file_name': img_file.name,
                    'file_size': img_file.stat().st_size if img_file.exists() else 0
                })

    # 创建DataFrame
    df = pd.DataFrame(image_data)

    # 保存到CSV文件
    df.to_csv('image_metadata.csv', index=False, encoding='utf-8')

    # 打印统计信息
    print(f"\n=== 图片元数据统计 ===")
    print(f"总图片数量: {len(df)}")
    print(f"BBC图片数量: {len(df[df['source'] == 'BBC'])}")
    print(f"ChinaDaily图片数量: {len(df[df['source'] == 'ChinaDaily'])}")
    print(f"\n元数据已保存到: image_metadata.csv")

    # 显示前几行数据
    print(f"\n=== 前5行数据示例 ===")
    print(df.head())

    return df

if __name__ == "__main__":
    # 确保当前目录存在
    if not os.path.exists("BBC_images") and not os.path.exists("ChinaDaily_images"):
        print("错误: 未找到BBC_images或ChinaDaily_images文件夹")
        exit(1)

    # 创建图片元数据
    metadata_df = create_image_metadata()

    print("数据预处理完成!")