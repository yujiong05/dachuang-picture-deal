"""
CLIP-based Text-to-Image Retrieval System
使用OpenAI CLIP模型实现文本到图片的检索功能
"""

import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import pandas as pd
import faiss
import os
from tqdm import tqdm
import pickle
from typing import List, Tuple, Dict, Any
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CLIPRetrievalSystem:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        """
        初始化CLIP检索系统

        Args:
            model_name: CLIP模型名称
            device: 计算设备 (cuda/cpu)
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")

        # 加载CLIP模型和处理器
        logger.info(f"正在加载CLIP模型: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

        # 图片特征向量数据库
        self.image_embeddings = None
        self.image_metadata = None
        self.faiss_index = None

        logger.info("CLIP检索系统初始化完成")

    def extract_image_features(self, image_path: str) -> np.ndarray:
        """
        提取单张图片的特征向量

        Args:
            image_path: 图片路径

        Returns:
            图片特征向量
        """
        try:
            # 加载和预处理图片
            image = Image.open(image_path)

            # 检查图片格式和有效性
            if image.mode not in ['RGB', 'RGBA', 'L']:
                logger.warning(f"不支持的图片模式 {image.mode} for {image_path}, 尝试转换为RGB")
                image = image.convert('RGB')
            else:
                image = image.convert('RGB')

            # 检查图片尺寸
            if image.size[0] < 10 or image.size[1] < 10:
                logger.warning(f"图片尺寸过小 {image.size} for {image_path}, 跳过")
                return None

            # 使用CLIP处理器预处理，添加更多参数来处理异常情况
            inputs = self.processor(
                images=image,
                return_tensors="pt",
                do_resize=True,
                do_center_crop=True,
                do_normalize=True
            ).to(self.device)

            # 提取特征
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                # 标准化特征向量
                image_features = F.normalize(image_features, p=2, dim=-1)

            return image_features.cpu().numpy().squeeze()

        except Exception as e:
            # 记录更详细的错误信息
            error_msg = str(e)
            if "cannot identify image file" in error_msg:
                logger.warning(f"无法识别图片文件 {image_path}: {error_msg}")
            elif "mean must have 1 elements" in error_msg:
                logger.warning(f"图片格式异常 {image_path}: {error_msg}")
            else:
                logger.error(f"提取图片特征失败 {image_path}: {error_msg}")
            return None

    def extract_text_features(self, text: str) -> np.ndarray:
        """
        提取文本的特征向量

        Args:
            text: 输入文本

        Returns:
            文本特征向量
        """
        try:
            # 使用CLIP处理器预处理文本
            inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)

            # 提取特征
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                # 标准化特征向量
                text_features = F.normalize(text_features, p=2, dim=-1)

            return text_features.cpu().numpy().squeeze()

        except Exception as e:
            logger.error(f"提取文本特征失败 {text}: {str(e)}")
            return None

    def build_index(self, metadata_csv_path: str = "valid_image_metadata.csv"):
        """
        为所有图片构建特征向量索引

        Args:
            metadata_csv_path: 图片元数据CSV文件路径
        """
        logger.info("开始构建图片特征索引...")

        # 首先尝试使用验证过的元数据，如果不存在则使用原始元数据
        if not os.path.exists(metadata_csv_path):
            metadata_csv_path = "image_metadata.csv"
            logger.warning(f"验证过的元数据不存在，使用原始元数据: {metadata_csv_path}")

        # 读取图片元数据
        self.image_metadata = pd.read_csv(metadata_csv_path)
        logger.info(f"加载了 {len(self.image_metadata)} 张图片的元数据")

        # 提取所有图片的特征向量
        embeddings = []
        valid_indices = []

        for idx, row in tqdm(self.image_metadata.iterrows(), total=len(self.image_metadata), desc="提取图片特征"):
            image_path = row['file_path']

            if os.path.exists(image_path):
                embedding = self.extract_image_features(image_path)
                if embedding is not None:
                    embeddings.append(embedding)
                    valid_indices.append(idx)
            else:
                logger.warning(f"图片文件不存在: {image_path}")

        if not embeddings:
            logger.error("没有成功提取任何图片特征")
            return False

        # 转换为numpy数组
        self.image_embeddings = np.array(embeddings)

        # 过滤元数据，只保留有效图片
        self.image_metadata = self.image_metadata.iloc[valid_indices].reset_index(drop=True)

        # 构建FAISS索引
        embedding_dim = self.image_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(embedding_dim)  # 使用内积相似度
        self.faiss_index.add(self.image_embeddings)

        logger.info(f"成功构建索引，特征维度: {embedding_dim}, 索引图片数量: {len(embeddings)}")

        # 保存索引和元数据
        self.save_index()

        return True

    def save_index(self, index_path: str = "clip_index.faiss", metadata_path: str = "clip_metadata.pkl"):
        """
        保存FAISS索引和元数据

        Args:
            index_path: 索引文件路径
            metadata_path: 元数据文件路径
        """
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, index_path)
            logger.info(f"FAISS索引已保存到: {index_path}")

        if self.image_metadata is not None:
            with open(metadata_path, 'wb') as f:
                pickle.dump(self.image_metadata, f)
            logger.info(f"元数据已保存到: {metadata_path}")

    def load_index(self, index_path: str = "clip_index.faiss", metadata_path: str = "clip_metadata.pkl"):
        """
        加载FAISS索引和元数据

        Args:
            index_path: 索引文件路径
            metadata_path: 元数据文件路径
        """
        try:
            if os.path.exists(index_path):
                self.faiss_index = faiss.read_index(index_path)
                logger.info(f"FAISS索引已从 {index_path} 加载")
            else:
                logger.warning(f"索引文件不存在: {index_path}")
                return False

            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    self.image_metadata = pickle.load(f)
                logger.info(f"元数据已从 {metadata_path} 加载")
            else:
                logger.warning(f"元数据文件不存在: {metadata_path}")
                return False

            return True

        except Exception as e:
            logger.error(f"加载索引失败: {str(e)}")
            return False

    def search_images(self, query_text: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        根据文本查询搜索相关图片

        Args:
            query_text: 查询文本
            top_k: 返回的图片数量

        Returns:
            搜索结果列表，包含图片路径、来源和相似度得分
        """
        if self.faiss_index is None or self.image_metadata is None:
            logger.error("索引未构建，请先调用 build_index() 或 load_index()")
            return []

        # 提取查询文本特征
        query_embedding = self.extract_text_features(query_text)
        if query_embedding is None:
            logger.error("查询文本特征提取失败")
            return []

        # 在FAISS索引中搜索
        query_embedding = query_embedding.reshape(1, -1)
        scores, indices = self.faiss_index.search(query_embedding, min(top_k, len(self.image_metadata)))

        # 构建结果
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            score = scores[0][i]

            if idx < len(self.image_metadata):
                row = self.image_metadata.iloc[idx]
                results.append({
                    'image_id': row['image_id'],
                    'file_path': row['file_path'],
                    'source': row['source'],
                    'file_name': row['file_name'],
                    'score': float(score)
                })

        logger.info(f"查询 '{query_text}' 返回 {len(results)} 个结果")
        return results

def main():
    """主函数，用于测试和构建索引"""
    # 创建检索系统
    retrieval_system = CLIPRetrievalSystem()

    # 构建索引（如果还没有构建）
    if not retrieval_system.load_index():
        logger.info("开始构建新的索引...")
        retrieval_system.build_index()
    else:
        logger.info("成功加载现有索引")

    # 测试搜索功能
    test_queries = [
        "天问一号成功登陆火星",
        "中国空间站建设",
        "火箭发射",
        "航天员训练",
        "月球探测任务"
    ]

    for query in test_queries:
        print(f"\n=== 查询: {query} ===")
        results = retrieval_system.search_images(query, top_k=5)
        for i, result in enumerate(results, 1):
            print(f"{i}. [{result['source']}] {result['file_name']} (得分: {result['score']:.4f})")

if __name__ == "__main__":
    main()