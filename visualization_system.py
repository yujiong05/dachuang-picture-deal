"""
可视化和报告系统
生成交互式图表和详细的分析报告
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
import pandas as pd
import numpy as np
from typing import Dict, List, Any
import json
import os
from datetime import datetime
import base64
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

class VisualizationSystem:
    def __init__(self):
        """初始化可视化系统"""
        self.theme_colors = {
            'BBC': '#1f77b4',      # 蓝色
            'ChinaDaily': '#ff7f0e', # 橙色
            'positive': '#2ecc71',   # 绿色
            'negative': '#e74c3c',   # 红色
            'neutral': '#f39c12',    # 橙色
            'background': '#f8f9fa'  # 浅灰色
        }

    def create_sentiment_dashboard(self, sentiment_data: Dict) -> str:
        """
        创建情感分析仪表板

        Args:
            sentiment_data: 情感分析数据

        Returns:
            HTML文件路径
        """
        logger.info("创建情感分析仪表板...")

        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('BBC情感分布', 'ChinaDaily情感分布', '情感得分分布', '对比分析'),
            specs=[[{"type": "pie"}, {"type": "pie"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )

        # BBC情感分布饼图
        if 'BBC' in sentiment_data:
            bbc_data = sentiment_data['BBC']['sentiment_distribution']
            fig.add_trace(
                go.Pie(
                    labels=['积极', '中性', '消极'],
                    values=[bbc_data['positive'], bbc_data['neutral'], bbc_data['negative']],
                    name="BBC",
                    marker_colors=[self.theme_colors['positive'], self.theme_colors['neutral'], self.theme_colors['negative']]
                ),
                row=1, col=1
            )

        # ChinaDaily情感分布饼图
        if 'ChinaDaily' in sentiment_data:
            china_data = sentiment_data['ChinaDaily']['sentiment_distribution']
            fig.add_trace(
                go.Pie(
                    labels=['积极', '中性', '消极'],
                    values=[china_data['positive'], china_data['neutral'], china_data['negative']],
                    name="ChinaDaily",
                    marker_colors=[self.theme_colors['positive'], self.theme_colors['neutral'], self.theme_colors['negative']]
                ),
                row=1, col=2
            )

        # 情感得分对比条形图
        if 'BBC' in sentiment_data and 'ChinaDaily' in sentiment_data:
            sentiments = ['积极', '中性', '消极']
            bbc_values = [
                sentiment_data['BBC']['sentiment_distribution']['positive'],
                sentiment_data['BBC']['sentiment_distribution']['neutral'],
                sentiment_data['BBC']['sentiment_distribution']['negative']
            ]
            china_values = [
                sentiment_data['ChinaDaily']['sentiment_distribution']['positive'],
                sentiment_data['ChinaDaily']['sentiment_distribution']['neutral'],
                sentiment_data['ChinaDaily']['sentiment_distribution']['negative']
            ]

            fig.add_trace(
                go.Bar(
                    x=sentiments,
                    y=bbc_values,
                    name='BBC',
                    marker_color=self.theme_colors['BBC'],
                    opacity=0.7
                ),
                row=2, col=1
            )

            fig.add_trace(
                go.Bar(
                    x=sentiments,
                    y=china_values,
                    name='ChinaDaily',
                    marker_color=self.theme_colors['ChinaDaily'],
                    opacity=0.7
                ),
                row=2, col=1
            )

            # 置信度对比
            fig.add_trace(
                go.Bar(
                    x=['BBC', 'ChinaDaily'],
                    y=[sentiment_data['BBC']['average_confidence'], sentiment_data['ChinaDaily']['average_confidence']],
                    name='平均置信度',
                    marker_color='lightblue',
                    opacity=0.7
                ),
                row=2, col=2
            )

        # 更新布局
        fig.update_layout(
            title_text="BBC vs ChinaDaily 情感分析对比仪表板",
            showlegend=True,
            height=800,
            font=dict(size=12)
        )

        # 保存为HTML文件
        output_file = 'sentiment_dashboard.html'
        fig.write_html(output_file)
        logger.info(f"情感分析仪表板已保存: {output_file}")

        return output_file

    def create_object_detection_chart(self, object_data: Dict) -> str:
        """
        创建对象检测对比图表

        Args:
            object_data: 对象检测数据

        Returns:
            HTML文件路径
        """
        logger.info("创建对象检测对比图表...")

        # 准备数据
        if 'comparison' not in object_data or 'frequency_differences' not in object_data['comparison']:
            logger.warning("对象检测数据不完整")
            return ""

        freq_diff = object_data['comparison']['frequency_differences']

        # 筛选出差异较大的对象
        significant_objects = {k: v for k, v in freq_diff.items() if abs(v['difference']) > 1}

        if not significant_objects:
            logger.warning("没有找到显著的对象差异")
            return ""

        objects = list(significant_objects.keys())
        bbc_freq = [significant_objects[obj]['BBC_frequency'] for obj in objects]
        china_freq = [significant_objects[obj]['ChinaDaily_frequency'] for obj in objects]
        differences = [significant_objects[obj]['difference'] for obj in objects]

        # 创建对比图
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('对象检测次数对比', '检测频率差异'),
            vertical_spacing=0.15
        )

        # 第一张图：检测次数对比
        fig.add_trace(
            go.Bar(
                x=objects,
                y=bbc_freq,
                name='BBC',
                marker_color=self.theme_colors['BBC'],
                opacity=0.7
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Bar(
                x=objects,
                y=china_freq,
                name='ChinaDaily',
                marker_color=self.theme_colors['ChinaDaily'],
                opacity=0.7
            ),
            row=1, col=1
        )

        # 第二张图：差异图
        colors = ['green' if diff > 0 else 'red' for diff in differences]
        fig.add_trace(
            go.Bar(
                x=objects,
                y=differences,
                name='BBC - ChinaDaily',
                marker_color=colors,
                opacity=0.7
            ),
            row=2, col=1
        )

        # 更新布局
        fig.update_layout(
            title_text="BBC vs ChinaDaily 对象检测对比分析",
            showlegend=True,
            height=800,
            font=dict(size=12)
        )

        fig.update_xaxes(tickangle=45, row=1, col=1)
        fig.update_xaxes(tickangle=45, row=2, col=1)
        fig.update_yaxes(title_text="检测次数", row=1, col=1)
        fig.update_yaxes(title_text="频率差异 (BBC - ChinaDaily)", row=2, col=1)

        # 保存为HTML文件
        output_file = 'object_detection_chart.html'
        fig.write_html(output_file)
        logger.info(f"对象检测图表已保存: {output_file}")

        return output_file

    def create_clustering_visualization(self, clustering_data: Dict, embeddings_2d: np.ndarray,
                                      cluster_labels: np.ndarray, metadata: pd.DataFrame) -> str:
        """
        创建聚类可视化

        Args:
            clustering_data: 聚类分析数据
            embeddings_2d: 2D降维后的嵌入向量
            cluster_labels: 聚类标签
            metadata: 图片元数据

        Returns:
            HTML文件路径
        """
        logger.info("创建聚类可视化...")

        # 创建交互式散点图
        fig = go.Figure()

        # 为每个来源和聚类创建不同的颜色和符号
        source_colors = {'BBC': self.theme_colors['BBC'], 'ChinaDaily': self.theme_colors['ChinaDaily']}
        cluster_symbols = ['circle', 'square', 'diamond', 'triangle-up', 'star', 'cross']

        # 为每个聚类添加散点
        for cluster_id in range(len(set(cluster_labels))):
            cluster_mask = cluster_labels == cluster_id

            # 分别处理BBC和ChinaDaily的数据点
            for source in ['BBC', 'ChinaDaily']:
                source_mask = metadata['source'] == source
                mask = cluster_mask & source_mask

                if np.any(mask):
                    x_coords = embeddings_2d[mask, 0]
                    y_coords = embeddings_2d[mask, 1]

                    fig.add_trace(go.Scatter(
                        x=x_coords,
                        y=y_coords,
                        mode='markers',
                        name=f'聚类{cluster_id} - {source}',
                        marker=dict(
                            color=source_colors[source],
                            symbol=cluster_symbols[cluster_id % len(cluster_symbols)],
                            size=8,
                            opacity=0.7,
                            line=dict(width=1, color='white')
                        ),
                        hovertemplate='<b>%{fullData.name}</b><br>' +
                                     '坐标: (%{x:.2f}, %{y:.2f})<br>' +
                                     '<extra></extra>'
                    ))

        # 更新布局
        fig.update_layout(
            title="图片视觉聚类分析 (t-SNE降维)",
            xaxis_title="t-SNE 维度 1",
            yaxis_title="t-SNE 维度 2",
            hovermode='closest',
            legend=dict(
                x=1.02,
                y=1,
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="black",
                borderwidth=1
            ),
            width=1000,
            height=700
        )

        # 保存为HTML文件
        output_file = 'clustering_visualization.html'
        fig.write_html(output_file)
        logger.info(f"聚类可视化已保存: {output_file}")

        return output_file

    def create_comprehensive_report(self, all_data: Dict) -> str:
        """
        创建综合分析报告

        Args:
            all_data: 包含所有分析结果的字典

        Returns:
            HTML报告文件路径
        """
        logger.info("创建综合分析报告...")

        # 读取数据
        sentiment_data = all_data.get('sentiment_analysis', {})
        object_data = all_data.get('object_detection', {})
        clustering_data = all_data.get('visual_clustering', {})
        metadata = all_data.get('metadata', pd.DataFrame())

        # 创建HTML报告
        html_content = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>中国航天舆情多模态分析综合报告</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f7fa;
                    color: #333;
                }}
                .header {{
                    text-align: center;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 40px 20px;
                    border-radius: 10px;
                    margin-bottom: 30px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                }}
                .header h1 {{
                    margin: 0;
                    font-size: 2.5em;
                    font-weight: 300;
                }}
                .header p {{
                    margin: 10px 0 0 0;
                    font-size: 1.2em;
                    opacity: 0.9;
                }}
                .stats-overview {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin: 30px 0;
                }}
                .stat-card {{
                    background: white;
                    padding: 25px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                    border-left: 5px solid #3498db;
                    transition: transform 0.3s ease;
                }}
                .stat-card:hover {{
                    transform: translateY(-5px);
                }}
                .stat-card h3 {{
                    margin: 0 0 15px 0;
                    color: #2c3e50;
                    font-size: 1.1em;
                }}
                .stat-number {{
                    font-size: 2.5em;
                    font-weight: bold;
                    color: #3498db;
                    margin: 10px 0;
                }}
                .section {{
                    background: white;
                    margin: 30px 0;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                .section h2 {{
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 15px;
                    margin-top: 0;
                }}
                .chart-container {{
                    margin: 30px 0;
                    min-height: 400px;
                }}
                .summary-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                    gap: 20px;
                    margin: 30px 0;
                }}
                .summary-card {{
                    background: #f8f9fa;
                    padding: 20px;
                    border-radius: 8px;
                    border-left: 4px solid #28a745;
                }}
                .summary-card h4 {{
                    margin: 0 0 10px 0;
                    color: #495057;
                }}
                .summary-card ul {{
                    margin: 0;
                    padding-left: 20px;
                }}
                .highlight {{
                    background: #fff3cd;
                    padding: 15px;
                    border-radius: 5px;
                    border-left: 4px solid #ffc107;
                    margin: 20px 0;
                }}
                .footer {{
                    text-align: center;
                    margin-top: 50px;
                    padding: 20px;
                    color: #6c757d;
                    border-top: 1px solid #dee2e6;
                }}
                .positive {{ border-left-color: #28a745; }}
                .negative {{ border-left-color: #dc3545; }}
                .neutral {{ border-left-color: #ffc107; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>中国航天舆情多模态分析报告</h1>
                <p>BBC vs ChinaDaily 媒体视觉叙事对比研究</p>
                <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>

            <div class="stats-overview">
                <div class="stat-card">
                    <h3>📊 分析图片总数</h3>
                    <div class="stat-number">{len(metadata) if not metadata.empty else 0}</div>
                    <p>BBC: {len(metadata[metadata['source'] == 'BBC']) if not metadata.empty else 0} |
                       ChinaDaily: {len(metadata[metadata['source'] == 'ChinaDaily']) if not metadata.empty else 0}</p>
                </div>
                <div class="stat-card positive">
                    <h3>😊 积极情感占比</h3>
                    <div class="stat-number">
                        {self._calculate_avg_positive(sentiment_data):.1%}
                    </div>
                    <p>两个媒体的平均积极情感比例</p>
                </div>
                <div class="stat-card">
                    <h3>🎯 视觉主题数量</h3>
                    <div class="stat-number">
                        {clustering_data.get('n_clusters', 0)}
                    </div>
                    <p>识别出的主要视觉主题</p>
                </div>
                <div class="stat-card">
                    <h3>🔍 检测对象类型</h3>
                    <div class="stat-number">
                        {self._count_unique_objects(object_data)}
                    </div>
                    <p>检测到的不同对象类型</p>
                </div>
            </div>

            <div class="section">
                <h2>📈 情感分析结果</h2>
                <div class="chart-container" id="sentiment-chart"></div>
                {self._generate_sentiment_insights(sentiment_data)}
            </div>

            <div class="section">
                <h2>🎨 视觉聚类分析</h2>
                <div class="chart-container" id="clustering-chart"></div>
                {self._generate_clustering_insights(clustering_data)}
            </div>

            <div class="section">
                <h2>🔍 对象检测对比</h2>
                <div class="chart-container" id="object-chart"></div>
                {self._generate_object_insights(object_data)}
            </div>

            <div class="highlight">
                <h3>🔬 核心发现</h3>
                {self._generate_key_findings(sentiment_data, object_data, clustering_data)}
            </div>

            <div class="footer">
                <p>本报告由中国航天舆情多模态分析系统自动生成</p>
                <p>数据来源: BBC & ChinaDaily 航天相关新闻报道图片</p>
            </div>

            <script>
                // 这里可以添加JavaScript代码来动态加载图表
                document.addEventListener('DOMContentLoaded', function() {{
                    console.log('报告页面加载完成');
                }});
            </script>
        </body>
        </html>
        """

        # 保存HTML报告
        output_file = 'comprehensive_report.html'
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"综合分析报告已生成: {output_file}")
        return output_file

    def _calculate_avg_positive(self, sentiment_data: Dict) -> float:
        """计算平均积极情感比例"""
        if not sentiment_data:
            return 0.0

        positive_rates = []
        for source in ['BBC', 'ChinaDaily']:
            if source in sentiment_data and 'sentiment_distribution' in sentiment_data[source]:
                positive_rates.append(sentiment_data[source]['sentiment_distribution']['positive'])

        return np.mean(positive_rates) if positive_rates else 0.0

    def _count_unique_objects(self, object_data: Dict) -> int:
        """统计独特对象类型数量"""
        if not object_data:
            return 0

        unique_objects = set()
        for source in ['BBC', 'ChinaDaily']:
            if source in object_data and 'object_counts' in object_data[source]:
                unique_objects.update(object_data[source]['object_counts'].keys())

        return len(unique_objects)

    def _generate_sentiment_insights(self, sentiment_data: Dict) -> str:
        """生成情感分析洞察"""
        if not sentiment_data:
            return "<p>情感分析数据不足</p>"

        insights = []
        for source in ['BBC', 'ChinaDaily']:
            if source in sentiment_data:
                data = sentiment_data[source]
                insights.append(f"""
                <div class="summary-card">
                    <h4>{source} 情感特征</h4>
                    <ul>
                        <li>积极情感: {data['sentiment_distribution']['positive']:.1%}</li>
                        <li>中性情感: {data['sentiment_distribution']['neutral']:.1%}</li>
                        <li>消极情感: {data['sentiment_distribution']['negative']:.1%}</li>
                        <li>分析置信度: {data['average_confidence']:.3f}</li>
                    </ul>
                </div>
                """)

        return "".join(insights)

    def _generate_clustering_insights(self, clustering_data: Dict) -> str:
        """生成聚类分析洞察"""
        if not clustering_data or 'cluster_analysis' not in clustering_data:
            return "<p>聚类分析数据不足</p>"

        insights = []
        for cluster_id, cluster_info in clustering_data['cluster_analysis'].items():
            if isinstance(cluster_info, dict):
                source_dist = cluster_info.get('source_distribution', {})
                insights.append(f"""
                <div class="summary-card">
                    <h4>{cluster_id}</h4>
                    <ul>
                        <li>图片数量: {cluster_info.get('total_images', 0)}</li>
                        <li>BBC占比: {source_dist.get('BBC', 0)}%</li>
                        <li>ChinaDaily占比: {source_dist.get('ChinaDaily', 0)}%</li>
                    </ul>
                </div>
                """)

        return "".join(insights)

    def _generate_object_insights(self, object_data: Dict) -> str:
        """生成对象检测洞察"""
        if not object_data:
            return "<p>对象检测数据不足</p>"

        insights = []
        for source in ['BBC', 'ChinaDaily']:
            if source in object_data and 'top_objects' in object_data[source]:
                top_objects = object_data[source]['top_objects'][:5]
                objects_text = ", ".join([f"{obj}({count})" for obj, count in top_objects])
                insights.append(f"""
                <div class="summary-card">
                    <h4>{source} 常见对象</h4>
                    <p>{objects_text}</p>
                </div>
                """)

        return "".join(insights)

    def _generate_key_findings(self, sentiment_data: Dict, object_data: Dict, clustering_data: Dict) -> str:
        """生成核心发现"""
        findings = []

        # 情感分析发现
        if sentiment_data and 'BBC' in sentiment_data and 'ChinaDaily' in sentiment_data:
            bbc_pos = sentiment_data['BBC']['sentiment_distribution']['positive']
            china_pos = sentiment_data['ChinaDaily']['sentiment_distribution']['positive']

            if abs(bbc_pos - china_pos) > 0.1:
                if china_pos > bbc_pos:
                    findings.append("ChinaDaily展现出更积极的情感倾向")
                else:
                    findings.append("BBC展现出更积极的情感倾向")
            else:
                findings.append("两个媒体展现出相似的情感分布")

        # 对象检测发现
        if object_data and 'comparison' in object_data:
            unique_bbc = len(object_data['comparison'].get('BBC_unique_objects', []))
            unique_china = len(object_data['comparison'].get('ChinaDaily_unique_objects', []))
            findings.append(f"BBC独特对象类型: {unique_bbc}种, ChinaDaily独特对象类型: {unique_china}种")

        # 聚类分析发现
        if clustering_data:
            n_clusters = clustering_data.get('n_clusters', 0)
            findings.append(f"识别出{n_clusters}个主要视觉主题，展现了多样化的报道风格")

        return "<ul>" + "".join(f"<li>{finding}</li>" for finding in findings) + "</ul>"

def main():
    """主函数，测试可视化系统"""
    # 创建可视化系统
    viz_system = VisualizationSystem()

    # 这里应该加载实际的分析数据
    # 为了演示，我们创建一些示例数据
    sample_sentiment_data = {
        'BBC': {
            'sentiment_distribution': {'positive': 0.3, 'neutral': 0.5, 'negative': 0.2},
            'average_confidence': 0.75
        },
        'ChinaDaily': {
            'sentiment_distribution': {'positive': 0.4, 'neutral': 0.4, 'negative': 0.2},
            'average_confidence': 0.80
        }
    }

    sample_object_data = {
        'BBC': {
            'top_objects': [('person', 25), ('car', 15), ('bicycle', 8)]
        },
        'ChinaDaily': {
            'top_objects': [('person', 30), ('car', 12), ('traffic light', 6)]
        }
    }

    # 生成可视化图表
    print("生成情感分析仪表板...")
    viz_system.create_sentiment_dashboard(sample_sentiment_data)

    print("生成对象检测图表...")
    viz_system.create_object_detection_chart(sample_object_data)

    # 生成综合报告
    all_data = {
        'sentiment_analysis': sample_sentiment_data,
        'object_detection': sample_object_data,
        'visual_clustering': {'n_clusters': 5},
        'metadata': pd.DataFrame()
    }

    print("生成综合分析报告...")
    viz_system.create_comprehensive_report(all_data)

    print("可视化报告生成完成!")
    print("生成的文件:")
    print("- sentiment_dashboard.html")
    print("- object_detection_chart.html")
    print("- comprehensive_report.html")

if __name__ == "__main__":
    main()