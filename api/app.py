"""
FastAPI应用主文件
提供AI模型的RESTful API接口
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

from config.config import API_CONFIG
from src.inference import Predictor

# 创建FastAPI应用实例
app = FastAPI(
    title="AI文本分类API",
    description="提供文本分类功能的RESTful API接口",
    version="1.0.0"
)

# 添加CORS中间件，允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该限制具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局预测器实例
predictor = None

# 请求/响应模型
class TextPredictionRequest(BaseModel):
    """单个文本预测请求模型"""
    text: str
    return_probability: Optional[bool] = False

class BatchPredictionRequest(BaseModel):
    """批量文本预测请求模型"""
    texts: List[str]
    return_probabilities: Optional[bool] = False

class PredictionResponse(BaseModel):
    """预测响应模型"""
    text: str
    predicted_label: str
    confidence: Optional[float] = None
    processed_text: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    """批量预测响应模型"""
    predictions: List[PredictionResponse]
    total_count: int

class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str
    message: str
    model_loaded: bool

@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    global predictor
    try:
        # 在实际应用中，这里应该加载训练好的模型
        # predictor = Predictor('data/models/svm_model.pkl', 'data/models/tfidf_extractor.pkl')
        predictor = Predictor()
        print("应用启动完成")
    except Exception as e:
        print(f"模型加载失败: {e}")

@app.get("/", response_model=HealthResponse)
async def root():
    """根路径，返回API基本信息"""
    return HealthResponse(
        status="success",
        message="AI文本分类API服务正常运行",
        model_loaded=predictor is not None
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查接口"""
    return HealthResponse(
        status="healthy",
        message="服务状态正常",
        model_loaded=predictor is not None
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: TextPredictionRequest):
    """
    单个文本预测接口
    
    参数:
        request: 预测请求，包含文本和是否返回概率
    
    返回:
        预测结果，包括预测标签和置信度
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载，请稍后重试")
    
    try:
        if request.return_probability:
            label, confidence = predictor.predict_single(request.text, return_probability=True)
            processed_text = predictor.preprocess_text(request.text)
            
            return PredictionResponse(
                text=request.text,
                predicted_label=label,
                confidence=confidence,
                processed_text=processed_text
            )
        else:
            label = predictor.predict_single(request.text)
            
            return PredictionResponse(
                text=request.text,
                predicted_label=label
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    批量文本预测接口
    
    参数:
        request: 批量预测请求，包含文本列表和是否返回概率
    
    返回:
        批量预测结果
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载，请稍后重试")
    
    try:
        if request.return_probabilities:
            labels, confidences = predictor.predict_batch(request.texts, return_probabilities=True)
            processed_texts = [predictor.preprocess_text(text) for text in request.texts]
            
            predictions = []
            for i, (text, label, confidence, processed) in enumerate(zip(request.texts, labels, confidences, processed_texts)):
                predictions.append(PredictionResponse(
                    text=text,
                    predicted_label=label,
                    confidence=confidence,
                    processed_text=processed
                ))
        else:
            labels = predictor.predict_batch(request.texts)
            
            predictions = []
            for i, (text, label) in enumerate(zip(request.texts, labels)):
                predictions.append(PredictionResponse(
                    text=text,
                    predicted_label=label
                ))
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {str(e)}")

@app.get("/model/info")
async def get_model_info():
    """
    获取模型信息接口
    
    返回:
        模型相关信息
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    return {
        "status": "loaded",
        "model_type": "SVM",  # 实际应该从predictor获取
        "feature_method": "TF-IDF",
        "supported_labels": ["积极", "消极", "中性", "科技", "体育", "娱乐"]
    }

if __name__ == "__main__":
    """直接运行时的启动代码"""
    uvicorn.run(
        "app:app",
        host=API_CONFIG['host'],
        port=API_CONFIG['port'],
        reload=API_CONFIG['reload'],
        workers=API_CONFIG['workers']
    )