# 中国航天舆情多模态分析系统 (BBC vs. ChinaDaily)

一个基于深度学习的多模态分析系统，用于对比分析英国BBC媒体和中国《中国日报》在报道中国航天新闻时的视觉差异。

## 🎯 项目概述

本项目通过先进的计算机视觉和自然语言处理技术，对两大媒体的图片内容进行深度分析，包括：

- **文本到图片检索**: 根据中英文文本查询检索相关图片
- **情感分析**: 多模态情感分析（视觉+文字+OCR融合）
- **对比研究**: BBC vs ChinaDaily 视觉叙事差异分析
- **智能聚类**: 基于视觉特征的图片主题聚类
- **对象检测**: 图片中的物体识别与统计对比

## 📊 数据规模

- **总图片数量**: 1,102张
- **BBC图片**: 515张 (46.7%)
- **ChinaDaily图片**: 587张 (53.3%)
- **支持格式**: JPG, JPEG, PNG

## 🏗️ 系统架构

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   数据预处理    │    │   特征提取模块   │    │   分析引擎      │
│                 │    │                  │    │                 │
│ • 图片元数据    │───▶│ • CLIP模型       │───▶│ • 情感分析      │
│ • 文件索引      │    │ • 视觉编码器     │    │ • 视觉聚类      │
│ • CSV生成       │    │ • 文本编码器     │    │ • 对象检测      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   数据存储      │    │   向量数据库     │    │   Web API       │
│                 │    │                  │    │                 │
│ • image_metadata│    │ • FAISS索引      │    │ • FastAPI服务   │
│ • 分析结果      │    │ • 特征向量       │    │ • RESTful接口   │
│ • 可视化图表    │    │ • 相似度搜索     │    │ • 文档页面      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 🚀 快速开始

### 1. 环境准备

确保您的系统已安装：
- Python 3.8+
- CUDA (推荐，用于GPU加速)

### 2. 安装依赖

```bash
# 克隆项目
git clone <your-repo-url>
cd aerospace-sentiment-analysis

# 安装Python依赖
pip install -r requirements.txt
```

### 3. 数据准备

确保项目根目录下有以下文件夹结构：

```
project/
├── BBC_images/          # BBC媒体图片
│   ├── image1.jpg
│   └── image2.png
├── ChinaDaily_images/   # 中国日报图片
│   ├── image3.jpg
│   └── image4.png
└── [其他项目文件]
```

### 4. 运行数据预处理

```bash
python data_preprocessing.py
```

这将生成 `image_metadata.csv` 文件，包含所有图片的元数据信息。

### 5. 构建图片索引

```bash
python clip_retrieval.py
```

此脚本将：
- 使用CLIP模型提取所有图片的特征向量
- 构建FAISS向量索引
- 保存索引文件以便快速检索

### 6. 启动Web服务

```bash
python main.py
```

服务启动后访问：
- **API文档**: http://localhost:8000/docs
- **健康检查**: http://localhost:8000/status

## 📖 核心模块详解

### 1. 数据预处理模块 (`data_preprocessing.py`)

负责图片元数据的收集和整理：

```python
# 主要功能
- 遍历BBC_images和ChinaDaily_images文件夹
- 为每张图片生成唯一ID
- 记录来源(BBC/ChinaDaily)和文件路径
- 生成image_metadata.csv元数据文件
```

### 2. CLIP检索系统 (`clip_retrieval.py`)

基于OpenAI CLIP模型的文本-图片检索：

```python
# 主要功能
- 图片特征提取 (CLIP视觉编码器)
- 文本特征提取 (CLIP文本编码器)
- FAISS向量索引构建
- 相似度搜索和排序
```

**关键API**:
```python
# 初始化系统
retrieval_system = CLIPRetrievalSystem()

# 构建索引
retrieval_system.build_index("image_metadata.csv")

# 搜索图片
results = retrieval_system.search_images("天问一号火星着陆", top_k=10)
```

### 3. 多模态情感分析 (`sentiment_analysis.py`)

结合视觉、OCR和文本的综合情感分析：

```python
# 分析流程
1. 视觉情感分析 (CLIP模型)
2. OCR文字识别 (PaddleOCR)
3. 文本情感分析 (中英文BERT模型)
4. 多模态融合 (加权平均)
```

**支持语言**:
- 中文: `chinese-roberta-wwm-ext`
- 英文: `cardiffnlp/twitter-roberta-base-sentiment-latest`

**示例结果**:
```json
{
  "status": "success",
  "final_sentiment": "positive",
  "final_score": 0.85,
  "extracted_texts": ["成功发射", "任务圆满完成"],
  "details": {
    "visual_sentiment": {"positive": 0.9, "negative": 0.05, "neutral": 0.05},
    "text_sentiment": {"overall_sentiment": "positive", "confidence": 0.92}
  }
}
```

### 4. 对比分析工具 (`comparative_analysis.py`)

BBC vs ChinaDaily的深度对比分析：

```python
# 分析维度
1. 情感分布对比
2. 视觉主题聚类
3. 对象检测统计
4. 报道风格差异
```

**输出文件**:
- `sentiment_distribution_comparison.png`
- `visual_clustering_results.png`
- `object_detection_comparison.png`
- `comparative_analysis_report.html`

### 5. 可视化系统 (`visualization_system.py`)

生成交互式图表和报告：

```python
# 可视化类型
- Plotly交互式图表
- HTML综合报告
- 统计仪表板
- 对比分析图表
```

## 🔌 API 接口文档

### 1. 文本检索图片

**端点**: `POST /search`

**请求体**:
```json
{
  "query": "天问一号成功登陆火星",
  "top_k": 5
}
```

**响应**:
```json
{
  "status": "success",
  "total_results": 5,
  "query": "天问一号成功登陆火星",
  "results": [
    {
      "image_id": "abc123",
      "file_path": "ChinaDaily_images/mars_landing.jpg",
      "source": "ChinaDaily",
      "score": 0.92
    }
  ]
}
```

### 2. 图片情感分析

**端点**: `POST /sentiment`

**请求体**:
```json
{
  "image_path": "BBC_images/rocket_launch.jpg",
  "visual_weight": 0.6,
  "text_weight": 0.4
}
```

**响应**:
```json
{
  "status": "success",
  "result": {
    "final_sentiment": "positive",
    "final_score": 0.85,
    "extracted_texts": ["成功发射", "历史时刻"],
    "details": {
      "visual_sentiment": {"positive": 0.9, "negative": 0.05, "neutral": 0.05},
      "text_sentiment": {"overall_sentiment": "positive", "confidence": 0.92}
    }
  }
}
```

### 3. 批量情感分析

**端点**: `POST /batch-sentiment`

**请求体**:
```json
{
  "image_paths": [
    "BBC_images/img1.jpg",
    "ChinaDaily_images/img2.jpg"
  ],
  "visual_weight": 0.6,
  "text_weight": 0.4
}
```

### 4. 系统状态

**端点**: `GET /status`

**响应**:
```json
{
  "status": "正常",
  "models_loaded": true,
  "image_count": 1102,
  "index_built": true
}
```

## 📊 运行完整分析

执行完整的对比分析流程：

```bash
# 运行完整对比分析
python comparative_analysis.py
```

这将生成：
- 情感分布对比图
- 视觉聚类结果
- 对象检测统计
- 综合HTML报告

## 🎨 输出文件说明

### 主要输出文件

| 文件名 | 描述 | 格式 |
|--------|------|------|
| `image_metadata.csv` | 图片元数据 | CSV |
| `clip_index.faiss` | FAISS向量索引 | 二进制 |
| `sentiment_distribution_comparison.png` | 情感分布对比图 | PNG |
| `visual_clustering_results.png` | 视觉聚类结果图 | PNG |
| `object_detection_comparison.png` | 对象检测对比图 | PNG |
| `comparative_analysis_report.html` | 综合分析报告 | HTML |

### 交互式报告

- `sentiment_dashboard.html` - 情感分析交互仪表板
- `object_detection_chart.html` - 对象检测交互图表
- `clustering_visualization.html` - 聚类可视化
- `comprehensive_report.html` - 综合分析报告

## ⚙️ 配置说明

### 模型配置

可以在各模块中调整以下参数：

```python
# CLIP模型
model_name = "openai/clip-vit-base-patch32"  # 或其他CLIP变体

# 情感分析权重
visual_weight = 0.6  # 视觉情感权重
text_weight = 0.4    # 文本情感权重

# 聚类参数
n_clusters = 5       # 聚类数量

# YOLO模型
yolo_model = "yolov8n.pt"  # 或yolov8s.pt, yolov8m.pt等
```

### API配置

```python
# FastAPI服务配置
host = "0.0.0.0"
port = 8000
reload = True  # 开发模式

# CORS配置
allow_origins = ["*"]  # 生产环境应限制具体域名
```

## 🧪 性能优化

### 1. GPU加速

确保安装CUDA版本的PyTorch：

```bash
# 检查CUDA可用性
python -c "import torch; print(torch.cuda.is_available())"

# 安装CUDA版本PyTorch (如果需要)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. 批处理优化

```python
# 批量特征提取
batch_size = 32  # 根据GPU内存调整

# 批量情感分析
batch_size = 16  # 根据模型复杂度调整
```

### 3. 内存优化

```python
# 启用梯度检查点
model.gradient_checkpointing_enable()

# 使用混合精度
from torch.cuda.amp import autocast
```

## 🔍 故障排除

### 常见问题

1. **CUDA内存不足**
   ```bash
   # 解决方案：减小batch_size
   batch_size = 8  # 或更小
   ```

2. **OCR识别错误**
   ```bash
   # 解决方案：更新PaddleOCR
   pip install paddleocr --upgrade
   ```

3. **FAISS索引加载失败**
   ```bash
   # 解决方案：重建索引
   rm clip_index.faiss clip_metadata.pkl
   python clip_retrieval.py
   ```

4. **模型下载缓慢**
   ```bash
   # 解决方案：设置代理或使用镜像
   export HF_ENDPOINT=https://hf-mirror.com
   ```

### 日志调试

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

### 代码规范

- 使用 PEP 8 代码风格
- 添加适当的注释和文档字符串
- 确保所有测试通过

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 项目Issues: [GitHub Issues](https://github.com/your-username/your-repo/issues)
- 邮箱: your-email@example.com

## 🙏 致谢

感谢以下开源项目和数据源：

- [OpenAI CLIP](https://github.com/openai/CLIP) - 多模态模型
- [Hugging Face Transformers](https://github.com/huggingface/transformers) - 预训练模型
- [FAISS](https://github.com/facebookresearch/faiss) - 向量相似度搜索
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - OCR识别
- [YOLOv8](https://github.com/ultralytics/ultralytics) - 目标检测
- [Plotly](https://plotly.com/python/) - 数据可视化

## 📈 更新日志

### v1.0.0 (2024-11-16)
- ✨ 初始版本发布
- 🎯 完整的CLIP检索系统
- 💭 多模态情感分析
- 📊 对比分析工具
- 🎨 可视化报告系统
- 🔌 FastAPI Web服务

---

**注意**: 本项目仅用于学术研究和数据分析目的。请确保遵守相关媒体的版权和使用条款。