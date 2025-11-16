"""
FastAPI Web服务
提供图片检索和情感分析API
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import logging
from pathlib import Path
import json
import asyncio
import uvicorn
from clip_retrieval import CLIPRetrievalSystem
from sentiment_analysis import MultimodalSentimentAnalyzer

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="中国航天舆情多模态分析系统",
    description="基于CLIP和深度学习的图片检索与情感分析API",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该限制具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量存储模型实例
clip_system = None
sentiment_analyzer = None
models_loaded = False

# 请求/响应模型
class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 10

class SearchResponse(BaseModel):
    status: str
    total_results: int
    query: str
    results: List[Dict[str, Any]]

class SentimentRequest(BaseModel):
    image_path: str
    visual_weight: Optional[float] = 0.6
    text_weight: Optional[float] = 0.4

class SentimentResponse(BaseModel):
    status: str
    result: Optional[Dict[str, Any]] = None
    message: Optional[str] = None

class BatchAnalysisRequest(BaseModel):
    image_paths: List[str]
    visual_weight: Optional[float] = 0.6
    text_weight: Optional[float] = 0.4

class SystemStatusResponse(BaseModel):
    status: str
    models_loaded: bool
    image_count: Optional[int] = None
    index_built: Optional[bool] = None

# 启动时加载模型
async def load_models():
    """后台加载模型"""
    global clip_system, sentiment_analyzer, models_loaded

    try:
        logger.info("开始加载模型...")

        # 初始化CLIP检索系统
        clip_system = CLIPRetrievalSystem()

        # 尝试加载现有索引，如果不存在则构建新索引
        if not clip_system.load_index():
            if os.path.exists("image_metadata.csv"):
                logger.info("构建新的图片索引...")
                clip_system.build_index()
            else:
                logger.warning("未找到图片元数据文件，请先运行数据预处理")

        # 初始化情感分析器
        sentiment_analyzer = MultimodalSentimentAnalyzer()

        models_loaded = True
        logger.info("所有模型加载完成")

    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        models_loaded = False

@app.on_event("startup")
async def startup_event():
    """应用启动时的事件"""
    # 在后台加载模型
    asyncio.create_task(load_models())

@app.get("/", summary="系统健康检查")
async def root():
    """根路径，返回系统信息"""
    return {
        "message": "中国航天舆情多模态分析系统API",
        "version": "1.0.0",
        "status": "运行中",
        "models_loaded": models_loaded
    }

@app.get("/status", response_model=SystemStatusResponse, summary="系统状态")
async def get_system_status():
    """获取系统状态"""
    image_count = None
    index_built = None

    if clip_system and clip_system.image_metadata is not None:
        image_count = len(clip_system.image_metadata)

    if clip_system and clip_system.faiss_index is not None:
        index_built = True

    return SystemStatusResponse(
        status="正常" if models_loaded else "模型加载中",
        models_loaded=models_loaded,
        image_count=image_count,
        index_built=index_built
    )

@app.post("/search", response_model=SearchResponse, summary="文本检索图片")
async def search_images(request: SearchRequest):
    """
    根据文本查询检索相关图片

    - **query**: 查询文本（支持中英文）
    - **top_k**: 返回结果数量，默认10
    """
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型正在加载中，请稍后再试")

    if not clip_system or clip_system.faiss_index is None:
        raise HTTPException(status_code=503, detail="检索系统未就绪")

    try:
        # 执行搜索
        results = clip_system.search_images(request.query, request.top_k)

        return SearchResponse(
            status="success",
            total_results=len(results),
            query=request.query,
            results=results
        )

    except Exception as e:
        logger.error(f"搜索失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")

@app.post("/sentiment", response_model=SentimentResponse, summary="图片情感分析")
async def analyze_sentiment(request: SentimentRequest):
    """
    对单张图片进行情感分析

    - **image_path**: 图片文件路径
    - **visual_weight**: 视觉情感权重，默认0.6
    - **text_weight**: 文本情感权重，默认0.4
    """
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型正在加载中，请稍后再试")

    if not sentiment_analyzer:
        raise HTTPException(status_code=503, detail="情感分析系统未就绪")

    try:
        # 检查图片文件是否存在
        if not os.path.exists(request.image_path):
            raise HTTPException(status_code=404, detail="图片文件不存在")

        # 执行情感分析
        result = sentiment_analyzer.analyze_sentiment(
            request.image_path,
            request.visual_weight,
            request.text_weight
        )

        return SentimentResponse(
            status=result['status'],
            result=result if result['status'] == 'success' else None,
            message=result.get('message') if result['status'] == 'error' else None
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"情感分析失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"情感分析失败: {str(e)}")

@app.post("/batch-sentiment", summary="批量情感分析")
async def batch_analyze_sentiment(request: BatchAnalysisRequest, background_tasks: BackgroundTasks):
    """
    批量分析图片情感（异步任务）

    - **image_paths**: 图片文件路径列表
    - **visual_weight**: 视觉情感权重，默认0.6
    - **text_weight**: 文本情感权重，默认0.4
    """
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型正在加载中，请稍后再试")

    if not sentiment_analyzer:
        raise HTTPException(status_code=503, detail="情感分析系统未就绪")

    # 创建任务ID
    task_id = f"batch_sentiment_{len(request.image_paths)}_images"

    # 在后台执行批量分析
    background_tasks.add_task(
        perform_batch_sentiment_analysis,
        request.image_paths,
        request.visual_weight,
        request.text_weight,
        task_id
    )

    return {
        "status": "accepted",
        "message": f"批量分析任务已启动，任务ID: {task_id}",
        "image_count": len(request.image_paths),
        "task_id": task_id
    }

async def perform_batch_sentiment_analysis(image_paths: List[str], visual_weight: float, text_weight: float, task_id: str):
    """执行批量情感分析"""
    results = []
    for image_path in image_paths:
        try:
            if os.path.exists(image_path):
                result = sentiment_analyzer.analyze_sentiment(image_path, visual_weight, text_weight)
                results.append(result)
            else:
                results.append({
                    'status': 'error',
                    'image_path': image_path,
                    'message': '图片文件不存在'
                })
        except Exception as e:
            results.append({
                'status': 'error',
                'image_path': image_path,
                'message': str(e)
            })

    # 保存结果到文件
    output_file = f"{task_id}_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"批量分析完成，结果保存到: {output_file}")

@app.get("/statistics", summary="获取统计信息")
async def get_statistics():
    """获取图片库统计信息"""
    if not models_loaded or not clip_system or not clip_system.image_metadata is not None:
        raise HTTPException(status_code=503, detail="系统未就绪")

    try:
        metadata = clip_system.image_metadata

        # 基本统计
        total_images = len(metadata)
        bbc_count = len(metadata[metadata['source'] == 'BBC'])
        china_daily_count = len(metadata[metadata['source'] == 'ChinaDaily'])

        # 文件格式统计
        file_extensions = metadata['file_name'].str.lower().str.extract(r'(\.[^.]+)$')[0].value_counts()

        return {
            "total_images": total_images,
            "source_distribution": {
                "BBC": bbc_count,
                "ChinaDaily": china_daily_count
            },
            "file_format_distribution": file_extensions.to_dict(),
            "index_status": "已构建" if clip_system.faiss_index is not None else "未构建"
        }

    except Exception as e:
        logger.error(f"获取统计信息失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")

if __name__ == "__main__":
    print("启动中国航天舆情多模态分析系统API服务器...")
    print("API文档地址: http://localhost:8000/docs")
    print("健康检查: http://localhost:8000/status")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )