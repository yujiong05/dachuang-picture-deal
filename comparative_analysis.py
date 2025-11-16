"""
对比分析工具
比较BBC和ChinaDaily在报道中国航天时的视觉差异
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import cv2
from ultralytics import YOLO
import os
from tqdm import tqdm
from typing import Dict, List, Any, Tuple
import json
from collections import Counter
from sentiment_analysis import MultimodalSentimentAnalyzer
from clip_retrieval import CLIPRetrievalSystem
import logging

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComparativeAnalyzer:
    def __init__(self):
        """初始化对比分析器"""
        # 初始化情感分析器和CLIP系统
        self.sentiment_analyzer = MultimodalSentimentAnalyzer()
        self.clip_system = CLIPRetrievalSystem()

        # 加载YOLO模型用于目标检测
        logger.info("正在加载YOLOv8模型...")
        self.yolo_model = YOLO('yolov8n.pt')  # 使用轻量级模型

        # 定义要检测的特定对象类别
        self.target_objects = {
            'person': 0,      # 人
            'car': 2,         # 汽车
            'truck': 7,       # 卡车
            'bus': 5,         # 巴士
            'motorcycle': 3,  # 摩托车
            'bicycle': 1,     # 自行车
            'traffic light': 9, # 交通灯
            'fire hydrant': 10, # 消防栓
            'stop sign': 11,  # 停止标志
            'parking meter': 12, # 停车计时器
            'bench': 13,      # 长椅
            'bird': 14,       # 鸟
            'cat': 15,        # 猫
            'dog': 16,        # 狗
            'horse': 17,      # 马
            'sheep': 18,      # 羊
            'cow': 19,        # 牛
            'elephant': 20,   # 大象
            'bear': 21,       # 熊
            'zebra': 22,      # 斑马
            'giraffe': 23,    # 长颈鹿
            'backpack': 24,   # 背包
            'umbrella': 25,   # 雨伞
            'handbag': 26,    # 手提包
            'tie': 27,        # 领带
            'suitcase': 28,   # 手提箱
            'frisbee': 29,    # 飞盘
            'skis': 30,       # 滑雪板
            'snowboard': 31,  # 滑雪板
            'sports ball': 32, # 运动球
            'kite': 33,       # 风筝
            'baseball bat': 34, # 棒球棒
            'baseball glove': 35, # 棒球手套
            'skateboard': 36, # 滑板
            'surfboard': 37,  # 冲浪板
            'tennis racket': 38, # 网球拍
            'bottle': 39,     # 瓶子
            'wine glass': 40, # 酒杯
            'cup': 41,        # 杯子
            'fork': 42,       # 叉子
            'knife': 43,      # 刀
            'spoon': 44,      # 勺子
            'bowl': 45,       # 碗
            'banana': 46,     # 香蕉
            'apple': 47,      # 苹果
            'sandwich': 48,   # 三明治
            'orange': 49,     # 橙子
            'broccoli': 50,   # 西兰花
            'carrot': 51,     # 胡萝卜
            'hot dog': 52,    # 热狗
            'pizza': 53,      # 披萨
            'donut': 54,      # 甜甜圈
            'cake': 55,       # 蛋糕
            'chair': 56,      # 椅子
            'couch': 57,      # 沙发
            'potted plant': 58, # 盆栽
            'bed': 59,        # 床
            'dining table': 60, # 餐桌
            'toilet': 61,     # 厕所
            'tv': 62,         # 电视
            'laptop': 63,     # 笔记本电脑
            'mouse': 64,      # 鼠标
            'remote': 65,     # 遥控器
            'keyboard': 66,   # 键盘
            'cell phone': 67, # 手机
            'microwave': 68,  # 微波炉
            'oven': 69,       # 烤箱
            'toaster': 70,    # 烤面包机
            'sink': 71,       # 水槽
            'refrigerator': 72, # 冰箱
            'book': 73,       # 书
            'clock': 74,      # 时钟
            'vase': 75,       # 花瓶
            'scissors': 76,   # 剪刀
            'teddy bear': 77, # 泰迪熊
            'hair drier': 78, # 吹风机
            'toothbrush': 79  # 牙刷
        }

        # 航天相关关键词
        self.aerospace_keywords = [
            'rocket', 'space', 'astronaut', 'satellite', 'launch', 'spacecraft',
            '火箭', '空间', '航天员', '卫星', '发射', '飞船', '空间站', '月球', '火星'
        ]

        logger.info("对比分析器初始化完成")

    def analyze_sentiment_distribution(self, metadata_df: pd.DataFrame, sample_size: int = 100) -> Dict[str, Any]:
        """
        分析情感分布（BBC vs ChinaDaily）

        Args:
            metadata_df: 图片元数据DataFrame
            sample_size: 每个来源的采样数量

        Returns:
            情感分布分析结果
        """
        logger.info("开始分析情感分布...")

        # 分别采样BBC和ChinaDaily的图片
        bbc_images = metadata_df[metadata_df['source'] == 'BBC']
        china_daily_images = metadata_df[metadata_df['source'] == 'ChinaDaily']

        # 限制采样数量
        if len(bbc_images) > sample_size:
            bbc_images = bbc_images.sample(n=sample_size, random_state=42)
        if len(china_daily_images) > sample_size:
            china_daily_images = china_daily_images.sample(n=sample_size, random_state=42)

        results = {
            'BBC': {'sentiments': [], 'scores': []},
            'ChinaDaily': {'sentiments': [], 'scores': []}
        }

        # 分析BBC图片
        logger.info(f"分析 {len(bbc_images)} 张BBC图片...")
        for _, row in tqdm(bbc_images.iterrows(), total=len(bbc_images)):
            image_path = row['file_path']
            if os.path.exists(image_path):
                try:
                    result = self.sentiment_analyzer.analyze_sentiment(image_path)
                    if result['status'] == 'success':
                        results['BBC']['sentiments'].append(result['final_sentiment'])
                        results['BBC']['scores'].append(result['final_score'])
                except Exception as e:
                    logger.warning(f"分析BBC图片失败 {image_path}: {str(e)}")

        # 分析ChinaDaily图片
        logger.info(f"分析 {len(china_daily_images)} 张ChinaDaily图片...")
        for _, row in tqdm(china_daily_images.iterrows(), total=len(china_daily_images)):
            image_path = row['file_path']
            if os.path.exists(image_path):
                try:
                    result = self.sentiment_analyzer.analyze_sentiment(image_path)
                    if result['status'] == 'success':
                        results['ChinaDaily']['sentiments'].append(result['final_sentiment'])
                        results['ChinaDaily']['scores'].append(result['final_score'])
                except Exception as e:
                    logger.warning(f"分析ChinaDaily图片失败 {image_path}: {str(e)}")

        # 统计分析
        analysis_result = {}
        for source in ['BBC', 'ChinaDaily']:
            sentiments = results[source]['sentiments']
            scores = results[source]['scores']

            # 情感分布统计
            sentiment_counts = Counter(sentiments)
            total = len(sentiments)

            analysis_result[source] = {
                'total_analyzed': total,
                'sentiment_distribution': {
                    'positive': sentiment_counts.get('positive', 0) / total if total > 0 else 0,
                    'neutral': sentiment_counts.get('neutral', 0) / total if total > 0 else 0,
                    'negative': sentiment_counts.get('negative', 0) / total if total > 0 else 0
                },
                'average_confidence': np.mean(scores) if scores else 0,
                'sentiment_counts': dict(sentiment_counts)
            }

        # 生成可视化
        self._plot_sentiment_distribution(analysis_result)

        return analysis_result

    def _plot_sentiment_distribution(self, analysis_result: Dict[str, Any]):
        """绘制情感分布图"""
        # 创建饼图
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        sources = ['BBC', 'ChinaDaily']
        colors = ['#2ecc71', '#f39c12', '#e74c3c']  # green, orange, red

        for i, source in enumerate(sources):
            data = analysis_result[source]['sentiment_distribution']
            labels = ['积极', '中性', '消极']
            sizes = [data['positive'], data['neutral'], data['negative']]

            axes[i].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            axes[i].set_title(f'{source} 图片情感分布\n(总数: {analysis_result[source]["total_analyzed"]})')

        plt.tight_layout()
        plt.savefig('sentiment_distribution_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        logger.info("情感分布图已保存为 sentiment_distribution_comparison.png")

    def perform_visual_clustering(self, metadata_df: pd.DataFrame, n_clusters: int = 5) -> Dict[str, Any]:
        """
        对图片进行视觉聚类分析

        Args:
            metadata_df: 图片元数据DataFrame
            n_clusters: 聚类数量

        Returns:
            聚类分析结果
        """
        logger.info(f"开始进行视觉聚类分析，聚类数量: {n_clusters}")

        # 确保CLIP索引已加载
        if not self.clip_system.load_index():
            logger.error("CLIP索引未找到，请先构建索引")
            return {}

        # 获取所有图片特征
        image_embeddings = self.clip_system.image_embeddings
        image_metadata = self.clip_system.image_metadata

        if image_embeddings is None:
            logger.error("图片特征未找到")
            return {}

        # 执行K-means聚类
        logger.info("执行K-means聚类...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(image_embeddings)

        # 分析每个聚类
        cluster_analysis = {}
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_images = image_metadata[cluster_mask]

            # 统计每个聚类中的来源分布
            source_counts = cluster_images['source'].value_counts()

            cluster_analysis[f'cluster_{cluster_id}'] = {
                'total_images': len(cluster_images),
                'source_distribution': source_counts.to_dict(),
                'image_paths': cluster_images['file_path'].tolist()[:10]  # 只保留前10张示例
            }

        # 使用t-SNE进行降维可视化
        logger.info("使用t-SNE进行降维...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(image_embeddings)-1))
        embeddings_2d = tsne.fit_transform(image_embeddings)

        # 创建可视化图
        self._plot_clustering_results(embeddings_2d, cluster_labels, image_metadata)

        # 保存聚类结果
        result = {
            'n_clusters': n_clusters,
            'cluster_analysis': cluster_analysis,
            'clustering_success': True
        }

        # 保存到JSON文件
        with open('clustering_results.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info("聚类分析完成，结果保存到 clustering_results.json")
        return result

    def _plot_clustering_results(self, embeddings_2d: np.ndarray, cluster_labels: np.ndarray, metadata: pd.DataFrame):
        """绘制聚类结果"""
        plt.figure(figsize=(12, 8))

        # 为不同来源使用不同颜色
        colors = {'BBC': 'blue', 'ChinaDaily': 'red'}
        markers = {'BBC': 'o', 'ChinaDaily': 's'}

        # 绘制每个数据点
        for i, (embedding, label, row) in enumerate(zip(embeddings_2d, cluster_labels, metadata.iterrows())):
            source = row[1]['source']
            plt.scatter(embedding[0], embedding[1],
                       c=colors.get(source, 'gray'),
                       marker=markers.get(source, 'o'),
                       alpha=0.6,
                       s=30,
                       label=f'{source}' if i == 0 else "")

        plt.title('图片视觉聚类结果 (t-SNE降维)')
        plt.xlabel('t-SNE 维度 1')
        plt.ylabel('t-SNE 维度 2')

        # 添加图例
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys())

        plt.tight_layout()
        plt.savefig('visual_clustering_results.png', dpi=300, bbox_inches='tight')
        plt.close()

        logger.info("聚类可视化图已保存为 visual_clustering_results.png")

    def detect_objects_in_images(self, metadata_df: pd.DataFrame, sample_size: int = 50) -> Dict[str, Any]:
        """
        检测图片中的对象并统计BBC vs ChinaDaily的差异

        Args:
            metadata_df: 图片元数据DataFrame
            sample_size: 每个来源的采样数量

        Returns:
            对象检测结果
        """
        logger.info("开始检测图片中的对象...")

        # 分别采样BBC和ChinaDaily的图片
        bbc_images = metadata_df[metadata_df['source'] == 'BBC']
        china_daily_images = metadata_df[metadata_df['source'] == 'ChinaDaily']

        # 限制采样数量
        if len(bbc_images) > sample_size:
            bbc_images = bbc_images.sample(n=sample_size, random_state=42)
        if len(china_daily_images) > sample_size:
            china_daily_images = china_daily_images.sample(n=sample_size, random_state=42)

        results = {
            'BBC': Counter(),
            'ChinaDaily': Counter()
        }

        # 检测BBC图片中的对象
        logger.info(f"检测 {len(bbc_images)} 张BBC图片中的对象...")
        for _, row in tqdm(bbc_images.iterrows(), total=len(bbc_images)):
            image_path = row['file_path']
            if os.path.exists(image_path):
                objects = self._detect_objects_single_image(image_path)
                results['BBC'].update(objects)

        # 检测ChinaDaily图片中的对象
        logger.info(f"检测 {len(china_daily_images)} 张ChinaDaily图片中的对象...")
        for _, row in tqdm(china_daily_images.iterrows(), total=len(china_daily_images)):
            image_path = row['file_path']
            if os.path.exists(image_path):
                objects = self._detect_objects_single_image(image_path)
                results['ChinaDaily'].update(objects)

        # 分析结果
        analysis_result = {}
        for source in ['BBC', 'ChinaDaily']:
            total_objects = sum(results[source].values())
            analysis_result[source] = {
                'total_objects_detected': total_objects,
                'object_counts': dict(results[source]),
                'top_objects': results[source].most_common(10)
            }

        # 生成对比分析
        comparison = self._compare_object_distributions(results)
        analysis_result['comparison'] = comparison

        # 创建可视化
        self._plot_object_comparison(results)

        # 保存结果
        with open('object_detection_results.json', 'w', encoding='utf-8') as f:
            json.dump(analysis_result, f, ensure_ascii=False, indent=2)

        logger.info("对象检测完成，结果保存到 object_detection_results.json")
        return analysis_result

    def _detect_objects_single_image(self, image_path: str) -> List[str]:
        """检测单张图片中的对象"""
        try:
            # 使用YOLO进行对象检测
            results = self.yolo_model(image_path)

            detected_objects = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # 获取类别ID和置信度
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])

                        # 只保留置信度大于0.5的结果
                        if conf > 0.5:
                            # 获取类别名称
                            class_name = self.yolo_model.names[cls]
                            detected_objects.append(class_name)

            return detected_objects

        except Exception as e:
            logger.warning(f"对象检测失败 {image_path}: {str(e)}")
            return []

    def _compare_object_distributions(self, results: Dict[str, Counter]) -> Dict[str, Any]:
        """比较两个来源的对象分布差异"""
        bbc_objects = set(results['BBC'].keys())
        china_daily_objects = set(results['ChinaDaily'].keys())

        # 找出独特对象
        bbc_unique = bbc_objects - china_daily_objects
        china_daily_unique = china_daily_objects - bbc_objects
        common_objects = bbc_objects & china_daily_objects

        # 计算频率差异
        frequency_differences = {}
        for obj in common_objects:
            bbc_freq = results['BBC'][obj]
            china_daily_freq = results['ChinaDaily'][obj]
            frequency_differences[obj] = {
                'BBC_frequency': bbc_freq,
                'ChinaDaily_frequency': china_daily_freq,
                'difference': bbc_freq - china_daily_freq
            }

        return {
            'BBC_unique_objects': list(bbc_unique),
            'ChinaDaily_unique_objects': list(china_daily_unique),
            'common_objects': list(common_objects),
            'frequency_differences': frequency_differences
        }

    def _plot_object_comparison(self, results: Dict[str, Counter]):
        """绘制对象检测对比图"""
        # 获取最常见的对象
        all_objects = Counter()
        all_objects.update(results['BBC'])
        all_objects.update(results['ChinaDaily'])

        top_objects = [obj for obj, _ in all_objects.most_common(15)]

        # 准备数据
        bbc_counts = [results['BBC'][obj] for obj in top_objects]
        china_daily_counts = [results['ChinaDaily'][obj] for obj in top_objects]

        # 创建条形图
        x = np.arange(len(top_objects))
        width = 0.35

        fig, ax = plt.subplots(figsize=(15, 8))
        ax.bar(x - width/2, bbc_counts, width, label='BBC', color='blue', alpha=0.7)
        ax.bar(x + width/2, china_daily_counts, width, label='ChinaDaily', color='red', alpha=0.7)

        ax.set_xlabel('对象类型')
        ax.set_ylabel('检测次数')
        ax.set_title('BBC vs ChinaDaily 图片中对象检测对比')
        ax.set_xticks(x)
        ax.set_xticklabels(top_objects, rotation=45, ha='right')
        ax.legend()

        plt.tight_layout()
        plt.savefig('object_detection_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        logger.info("对象检测对比图已保存为 object_detection_comparison.png")

    def generate_comprehensive_report(self, metadata_df: pd.DataFrame) -> str:
        """
        生成综合对比分析报告

        Args:
            metadata_df: 图片元数据DataFrame

        Returns:
            HTML报告内容
        """
        logger.info("开始生成综合对比分析报告...")

        # 1. 情感分布分析
        sentiment_results = self.analyze_sentiment_distribution(metadata_df, sample_size=50)

        # 2. 视觉聚类分析
        clustering_results = self.perform_visual_clustering(metadata_df, n_clusters=5)

        # 3. 对象检测分析
        object_results = self.detect_objects_in_images(metadata_df, sample_size=30)

        # 生成HTML报告
        html_content = self._generate_html_report(sentiment_results, clustering_results, object_results)

        # 保存HTML报告
        with open('comparative_analysis_report.html', 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info("综合对比分析报告已生成: comparative_analysis_report.html")
        return html_content

    def _generate_html_report(self, sentiment_results: Dict, clustering_results: Dict, object_results: Dict) -> str:
        """生成HTML格式的分析报告"""
        html_template = """
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>中国航天舆情多模态对比分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .header {{ text-align: center; color: #2c3e50; margin-bottom: 30px; }}
                .section {{ margin-bottom: 40px; }}
                .section h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
                .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0; }}
                .stat-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; }}
                .positive {{ border-left-color: #2ecc71; }}
                .negative {{ border-left-color: #e74c3c; }}
                .neutral {{ border-left-color: #f39c12; }}
                .comparison-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                .comparison-table th, .comparison-table td {{ border: 1px solid #ddd; padding: 12px; text-align: center; }}
                .comparison-table th {{ background-color: #f2f2f2; }}
                .chart-placeholder {{ background: #ecf0f1; padding: 40px; text-align: center; border-radius: 8px; margin: 20px 0; }}
                .summary {{ background: #e8f4f8; padding: 20px; border-radius: 8px; margin-top: 30px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>中国航天舆情多模态对比分析报告</h1>
                <p>BBC vs ChinaDaily 视觉叙事差异分析</p>
            </div>

            <div class="section">
                <h2>📊 情感分布分析</h2>
                <div class="stats-grid">
                    {sentiment_cards}
                </div>
                <div class="chart-placeholder">
                    <p>情感分布对比图请查看: <code>sentiment_distribution_comparison.png</code></p>
                </div>
            </div>

            <div class="section">
                <h2>🎯 视觉聚类分析</h2>
                <p>通过对图片进行K-means聚类，我们识别出了 {n_clusters} 个主要的视觉主题。每个聚类代表了不同的视觉风格和内容特征。</p>
                <div class="chart-placeholder">
                    <p>聚类可视化请查看: <code>visual_clustering_results.png</code></p>
                </div>
                {clustering_info}
            </div>

            <div class="section">
                <h2>🔍 对象检测分析</h2>
                <div class="stats-grid">
                    {object_cards}
                </div>
                <table class="comparison-table">
                    <thead>
                        <tr>
                            <th>对象类型</th>
                            <th>BBC出现次数</th>
                            <th>ChinaDaily出现次数</th>
                            <th>差异</th>
                        </tr>
                    </thead>
                    <tbody>
                        {object_comparison_rows}
                    </tbody>
                </table>
                <div class="chart-placeholder">
                    <p>对象检测对比图请查看: <code>object_detection_comparison.png</code></p>
                </div>
            </div>

            <div class="summary">
                <h2>📋 主要发现总结</h2>
                <ul>
                    <li><strong>情感倾向:</strong> {sentiment_summary}</li>
                    <li><strong>视觉主题:</strong> {clustering_summary}</li>
                    <li><strong>对象特征:</strong> {object_summary}</li>
                </ul>
            </div>
        </body>
        </html>
        """

        # 填充数据
        sentiment_cards = ""
        for source in ['BBC', 'ChinaDaily']:
            if source in sentiment_results:
                data = sentiment_results[source]
                cards = f"""
                <div class="stat-card">
                    <h3>{source} 情感统计</h3>
                    <p><strong>分析图片数:</strong> {data['total_analyzed']}</p>
                    <p><strong>积极:</strong> {data['sentiment_distribution']['positive']:.1%}</p>
                    <p><strong>中性:</strong> {data['sentiment_distribution']['neutral']:.1%}</p>
                    <p><strong>消极:</strong> {data['sentiment_distribution']['negative']:.1%}</p>
                    <p><strong>平均置信度:</strong> {data['average_confidence']:.3f}</p>
                </div>
                """
                sentiment_cards += cards

        object_cards = ""
        for source in ['BBC', 'ChinaDaily']:
            if source in object_results:
                data = object_results[source]
                cards = f"""
                <div class="stat-card">
                    <h3>{source} 对象统计</h3>
                    <p><strong>检测对象总数:</strong> {data['total_objects_detected']}</p>
                    <p><strong>最常见对象:</strong> {', '.join([obj for obj, _ in data['top_objects'][:5]])}</p>
                </div>
                """
                object_cards += cards

        # 生成对象比较表格行
        object_comparison_rows = ""
        if 'comparison' in object_results and 'frequency_differences' in object_results['comparison']:
            for obj, freq_data in object_results['comparison']['frequency_differences'].items():
                if abs(freq_data['difference']) > 2:  # 只显示差异较大的对象
                    object_comparison_rows += f"""
                    <tr>
                        <td>{obj}</td>
                        <td>{freq_data['BBC_frequency']}</td>
                        <td>{freq_data['ChinaDaily_frequency']}</td>
                        <td>{freq_data['difference']:+d}</td>
                    </tr>
                    """

        # 生成总结
        sentiment_summary = self._generate_sentiment_summary(sentiment_results)
        clustering_summary = f"识别出{clustering_results.get('n_clusters', 0)}个主要视觉主题，展现了不同的报道风格"
        object_summary = self._generate_object_summary(object_results)

        return html_template.format(
            sentiment_cards=sentiment_cards,
            n_clusters=clustering_results.get('n_clusters', 5),
            clustering_info="",
            object_cards=object_cards,
            object_comparison_rows=object_comparison_rows,
            sentiment_summary=sentiment_summary,
            clustering_summary=clustering_summary,
            object_summary=object_summary
        )

    def _generate_sentiment_summary(self, sentiment_results: Dict) -> str:
        """生成情感分析总结"""
        if not sentiment_results or 'BBC' not in sentiment_results or 'ChinaDaily' not in sentiment_results:
            return "情感分析数据不足"

        bbc_pos = sentiment_results['BBC']['sentiment_distribution']['positive']
        china_pos = sentiment_results['ChinaDaily']['sentiment_distribution']['positive']

        if china_pos > bbc_pos:
            return "ChinaDaily展现出更积极的情感倾向，而BBC相对更加中性"
        elif bbc_pos > china_pos:
            return "BBC展现出更积极的情感倾向，而ChinaDaily相对更加中性"
        else:
            return "两个媒体展现出相似的情感分布"

    def _generate_object_summary(self, object_results: Dict) -> str:
        """生成对象检测总结"""
        if not object_results:
            return "对象检测数据不足"

        summary_parts = []

        if 'BBC' in object_results and 'ChinaDaily' in object_results:
            bbc_top = [obj for obj, _ in object_results['BBC']['top_objects'][:3]]
            china_top = [obj for obj, _ in object_results['ChinaDaily']['top_objects'][:3]]

            summary_parts.append(f"BCC主要对象: {', '.join(bbc_top)}")
            summary_parts.append(f"ChinaDaily主要对象: {', '.join(china_top)}")

        if 'comparison' in object_results:
            unique_bbc = object_results['comparison'].get('BBC_unique_objects', [])
            unique_china = object_results['comparison'].get('ChinaDaily_unique_objects', [])

            if unique_bbc:
                summary_parts.append(f"BBC独特对象: {', '.join(unique_bbc[:5])}")
            if unique_china:
                summary_parts.append(f"ChinaDaily独特对象: {', '.join(unique_china[:5])}")

        return "; ".join(summary_parts)

def main():
    """主函数，执行完整的对比分析"""
    # 创建对比分析器
    analyzer = ComparativeAnalyzer()

    # 读取图片元数据
    df = pd.read_csv('image_metadata.csv')

    # 生成综合报告
    report_html = analyzer.generate_comprehensive_report(df)

    print("对比分析完成!")
    print("生成的文件:")
    print("- sentiment_distribution_comparison.png")
    print("- visual_clustering_results.png")
    print("- object_detection_comparison.png")
    print("- clustering_results.json")
    print("- object_detection_results.json")
    print("- comparative_analysis_report.html")

if __name__ == "__main__":
    main()