"""
图片验证和清理脚本
检查并移除损坏或异常的图片文件
"""

import os
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_image(image_path: str) -> tuple:
    """
    验证图片文件是否有效

    Args:
        image_path: 图片文件路径

    Returns:
        (is_valid, error_message)
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(image_path):
            return False, "文件不存在"

        # 检查文件大小
        file_size = os.path.getsize(image_path)
        if file_size == 0:
            return False, "文件为空"

        # 尝试打开图片
        with Image.open(image_path) as img:
            # 检查图片模式
            if img.mode not in ['RGB', 'RGBA', 'L', 'P', 'CMYK']:
                return False, f"不支持的图片模式: {img.mode}"

            # 检查图片尺寸
            if img.size[0] < 10 or img.size[1] < 10:
                return False, f"图片尺寸过小: {img.size}"

            # 尝试转换为RGB
            try:
                img_rgb = img.convert('RGB')
                img_rgb.verify()  # 验证图片数据
            except Exception as e:
                return False, f"图片转换失败: {str(e)}"

        return True, None

    except Exception as e:
        return False, str(e)

def validate_and_clean_images(metadata_csv_path: str = "image_metadata.csv"):
    """
    验证并清理图片数据

    Args:
        metadata_csv_path: 图片元数据CSV文件路径
    """
    logger.info("开始验证图片文件...")

    # 读取元数据
    try:
        df = pd.read_csv(metadata_csv_path)
        logger.info(f"加载了 {len(df)} 条图片记录")
    except Exception as e:
        logger.error(f"读取元数据失败: {str(e)}")
        return

    # 验证每张图片
    valid_images = []
    invalid_images = []
    error_summary = {}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="验证图片"):
        image_path = row['file_path']
        is_valid, error_msg = validate_image(image_path)

        if is_valid:
            valid_images.append(row)
        else:
            invalid_images.append((image_path, error_msg))
            # 统计错误类型
            error_summary[error_msg] = error_summary.get(error_msg, 0) + 1

            # 可选：删除损坏的文件
            # if os.path.exists(image_path):
            #     os.remove(image_path)
            #     logger.warning(f"已删除损坏的图片: {image_path}")

    # 输出统计信息
    logger.info(f"\n=== 图片验证结果 ===")
    logger.info(f"总图片数: {len(df)}")
    logger.info(f"有效图片: {len(valid_images)}")
    logger.info(f"无效图片: {len(invalid_images)}")
    logger.info(f"有效率: {len(valid_images)/len(df)*100:.1f}%")

    # 输出错误统计
    if error_summary:
        logger.info(f"\n=== 错误类型统计 ===")
        for error, count in sorted(error_summary.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"{error}: {count} 张图片")

    # 保存有效图片的元数据
    if valid_images:
        valid_df = pd.DataFrame(valid_images)
        valid_df.to_csv('valid_image_metadata.csv', index=False, encoding='utf-8')
        logger.info(f"有效图片元数据已保存到: valid_image_metadata.csv")

    # 保存无效图片列表
    if invalid_images:
        with open('invalid_images.txt', 'w', encoding='utf-8') as f:
            for image_path, error_msg in invalid_images:
                f.write(f"{image_path}\t{error_msg}\n")
        logger.info(f"无效图片列表已保存到: invalid_images.txt")

    return len(valid_images)

if __name__ == "__main__":
    # 验证图片文件
    valid_count = validate_and_clean_images()

    if valid_count > 0:
        print(f"\n图片验证完成！共有 {valid_count} 张有效图片可用于索引构建。")
        print("现在可以运行以下命令构建索引：")
        print("python clip_retrieval.py")
    else:
        print("\n没有找到有效的图片文件，请检查数据源。")