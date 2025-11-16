"""
多模态情感分析系统
结合视觉情感分析、OCR文字识别和文本情感分析
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import cv2
from paddleocr import PaddleOCR
import os
from typing import Dict, Any, List
import logging
import re
from tqdm import tqdm

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultimodalSentimentAnalyzer:
    def __init__(self, device=None):
        """
        初始化多模态情感分析器

        Args:
            device: 计算设备 (cuda/cpu)
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")

        # 初始化CLIP模型用于视觉情感分析
        logger.info("正在加载CLIP模型用于视觉特征提取...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.eval()

        # 初始化OCR
        logger.info("正在初始化PaddleOCR...")
        self.ocr = PaddleOCR(use_angle_cls=True, lang='ch')  # 支持中英文识别

        # 初始化中文情感分析模型
        logger.info("正在加载中文情感分析模型...")
        self.chinese_tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
        self.chinese_sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            "hfl/chinese-roberta-wwm-ext",
            num_labels=3  # 积极、中性、消极
        ).to(self.device)
        self.chinese_sentiment_model.eval()

        # 初始化英文情感分析模型
        logger.info("正在加载英文情感分析模型...")
        self.english_tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest")
        self.english_sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            "cardiffnlp/twitter-roberta-base-sentiment-latest"
        ).to(self.device)
        self.english_sentiment_model.eval()

        # 情感标签映射
        self.sentiment_labels = {0: 'negative', 1: 'neutral', 2: 'positive'}

        # 定义情感描述词用于视觉情感分析
        self.positive_descriptions = [
            "happy people celebrating achievement",
            "successful rocket launch",
            "proud astronauts",
            "cheering crowd",
            "triumphant moment"
        ]

        self.negative_descriptions = [
            "failed rocket launch",
            "disaster scene",
            "worried people",
            "accident",
            "concerned faces"
        ]

        self.neutral_descriptions = [
            "technical equipment",
            "spacecraft components",
            "launch pad",
            "control room",
            "schematic diagram"
        ]

        logger.info("多模态情感分析器初始化完成")

    def extract_visual_sentiment(self, image_path: str) -> Dict[str, float]:
        """
        使用CLIP模型提取视觉情感特征

        Args:
            image_path: 图片路径

        Returns:
            视觉情感得分字典
        """
        try:
            # 加载图片
            image = Image.open(image_path).convert('RGB')

            # 准备情感描述文本
            positive_text = " ".join(self.positive_descriptions)
            negative_text = " ".join(self.negative_descriptions)
            neutral_text = " ".join(self.neutral_descriptions)

            texts = [positive_text, negative_text, neutral_text]

            # 使用CLIP计算图片与情感描述的相似度
            inputs = self.processor(
                text=texts,
                images=image,
                return_tensors="pt",
                padding=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.clip_model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)

            # 转换为得分
            scores = probs.cpu().numpy().squeeze()

            return {
                'positive': float(scores[0]),
                'negative': float(scores[1]),
                'neutral': float(scores[2])
            }

        except Exception as e:
            logger.error(f"视觉情感分析失败 {image_path}: {str(e)}")
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}

    def extract_text_with_ocr(self, image_path: str) -> List[str]:
        """
        使用PaddleOCR提取图片中的文字

        Args:
            image_path: 图片路径

        Returns:
            提取的文字列表
        """
        try:
            # 使用OCR识别文字
            result = self.ocr.ocr(image_path, cls=True)

            extracted_texts = []
            if result and result[0]:
                for line in result[0]:
                    if line and len(line) > 1:
                        text = line[1][0].strip()
                        if text and len(text) > 1:  # 过滤掉太短的文本
                            extracted_texts.append(text)

            return extracted_texts

        except Exception as e:
            logger.error(f"OCR文字提取失败 {image_path}: {str(e)}")
            return []

    def detect_language(self, text: str) -> str:
        """
        检测文本语言（简单版本）

        Args:
            text: 输入文本

        Returns:
            语言类型 ('chinese' 或 'english')
        """
        # 检查是否包含中文字符
        chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
        if chinese_pattern.search(text):
            return 'chinese'
        else:
            return 'english'

    def analyze_text_sentiment(self, texts: List[str]) -> Dict[str, Any]:
        """
        分析文本情感

        Args:
            texts: 文本列表

        Returns:
            文本情感分析结果
        """
        if not texts:
            return {
                'overall_sentiment': 'neutral',
                'overall_score': 0.5,
                'confidence': 0.0,
                'sentiment_distribution': {'positive': 0.33, 'neutral': 0.34, 'negative': 0.33}
            }

        # 合并所有文本进行分析
        combined_text = " ".join(texts)
        language = self.detect_language(combined_text)

        try:
            if language == 'chinese':
                return self._analyze_chinese_sentiment(combined_text)
            else:
                return self._analyze_english_sentiment(combined_text)

        except Exception as e:
            logger.error(f"文本情感分析失败: {str(e)}")
            return {
                'overall_sentiment': 'neutral',
                'overall_score': 0.5,
                'confidence': 0.0,
                'sentiment_distribution': {'positive': 0.33, 'neutral': 0.34, 'negative': 0.33}
            }

    def _analyze_chinese_sentiment(self, text: str) -> Dict[str, Any]:
        """分析中文文本情感"""
        inputs = self.chinese_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.chinese_sentiment_model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            scores = probs.cpu().numpy().squeeze()

        # 找到主要情感
        main_sentiment_idx = np.argmax(scores)
        main_sentiment = self.sentiment_labels[main_sentiment_idx]
        confidence = float(scores[main_sentiment_idx])

        return {
            'overall_sentiment': main_sentiment,
            'overall_score': confidence,
            'confidence': confidence,
            'sentiment_distribution': {
                'positive': float(scores[2]),
                'neutral': float(scores[1]),
                'negative': float(scores[0])
            }
        }

    def _analyze_english_sentiment(self, text: str) -> Dict[str, Any]:
        """分析英文文本情感"""
        inputs = self.english_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.english_sentiment_model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            scores = probs.cpu().numpy().squeeze()

        # 英文模型的标签映射可能不同，需要调整
        # 假设标签顺序为：negative, neutral, positive
        main_sentiment_idx = np.argmax(scores)
        label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        main_sentiment = label_map[main_sentiment_idx]
        confidence = float(scores[main_sentiment_idx])

        return {
            'overall_sentiment': main_sentiment,
            'overall_score': confidence,
            'confidence': confidence,
            'sentiment_distribution': {
                'negative': float(scores[0]),
                'neutral': float(scores[1]),
                'positive': float(scores[2])
            }
        }

    def analyze_sentiment(self, image_path: str, visual_weight: float = 0.6, text_weight: float = 0.4) -> Dict[str, Any]:
        """
        对单张图片进行多模态情感分析

        Args:
            image_path: 图片路径
            visual_weight: 视觉情感权重
            text_weight: 文本情感权重

        Returns:
            综合情感分析结果
        """
        logger.info(f"正在分析图片情感: {image_path}")

        if not os.path.exists(image_path):
            logger.error(f"图片文件不存在: {image_path}")
            return {
                'status': 'error',
                'message': '图片文件不存在'
            }

        try:
            # 1. 视觉情感分析
            visual_sentiment = self.extract_visual_sentiment(image_path)

            # 2. OCR文字提取
            extracted_texts = self.extract_text_with_ocr(image_path)

            # 3. 文本情感分析
            text_sentiment = self.analyze_text_sentiment(extracted_texts)

            # 4. 融合分析结果
            # 计算加权平均
            final_positive = (visual_weight * visual_sentiment['positive'] +
                            text_weight * text_sentiment['sentiment_distribution']['positive'])
            final_negative = (visual_weight * visual_sentiment['negative'] +
                            text_weight * text_sentiment['sentiment_distribution']['negative'])
            final_neutral = (visual_weight * visual_sentiment['neutral'] +
                           text_weight * text_sentiment['sentiment_distribution']['neutral'])

            # 标准化
            total = final_positive + final_negative + final_neutral
            final_positive /= total
            final_negative /= total
            final_neutral /= total

            # 确定最终情感
            final_scores = [final_negative, final_neutral, final_positive]
            final_sentiment_idx = np.argmax(final_scores)
            final_sentiment = ['negative', 'neutral', 'positive'][final_sentiment_idx]
            final_confidence = final_scores[final_sentiment_idx]

            result = {
                'status': 'success',
                'image_path': image_path,
                'final_sentiment': final_sentiment,
                'final_score': final_confidence,
                'extracted_texts': extracted_texts,
                'details': {
                    'visual_sentiment': visual_sentiment,
                    'text_sentiment': text_sentiment,
                    'fusion_weights': {
                        'visual': visual_weight,
                        'text': text_weight
                    },
                    'final_distribution': {
                        'positive': final_positive,
                        'neutral': final_neutral,
                        'negative': final_negative
                    }
                }
            }

            logger.info(f"情感分析完成: {final_sentiment} (置信度: {final_confidence:.3f})")
            return result

        except Exception as e:
            logger.error(f"情感分析失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'分析过程中出现错误: {str(e)}'
            }

def main():
    """主函数，用于测试情感分析功能"""
    # 创建情感分析器
    analyzer = MultimodalSentimentAnalyzer()

    # 读取图片元数据
    import pandas as pd
    df = pd.read_csv('image_metadata.csv')

    # 测试几张图片
    test_images = df.head(5)['file_path'].tolist()

    for image_path in test_images:
        print(f"\n=== 分析图片: {image_path} ===")
        result = analyzer.analyze_sentiment(image_path)

        if result['status'] == 'success':
            print(f"最终情感: {result['final_sentiment']}")
            print(f"置信度: {result['final_score']:.3f}")
            print(f"提取的文字: {result['extracted_texts']}")
            print(f"视觉情感: {result['details']['visual_sentiment']}")
        else:
            print(f"分析失败: {result['message']}")

if __name__ == "__main__":
    main()