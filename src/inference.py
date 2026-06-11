"""
推理预测模块
使用训练好的模型进行实时预测
支持批量预测、概率输出、置信度分析等
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union, Optional
import joblib

from config.config import DATA_PATHS
from src.data_preprocessing import TextPreprocessor
from src.feature_engineering import FeatureEngineer

class Predictor:
    """
    预测器
    封装模型预测的完整流程
    """
    
    def __init__(self, model_path: str = None, feature_extractor_path: str = None):
        """
        初始化预测器
        
        参数:
            model_path: 模型文件路径
            feature_extractor_path: 特征提取器文件路径
        """
        self.model = None
        self.feature_extractor = None
        self.preprocessor = TextPreprocessor()
        self.feature_engineer = FeatureEngineer()
        
        # 加载模型和特征提取器
        if model_path:
            self.load_model(model_path)
        if feature_extractor_path:
            self.load_feature_extractor(feature_extractor_path)
    
    def load_model(self, model_path: str):
        """
        加载训练好的模型
        
        参数:
            model_path: 模型文件路径
        """
        try:
            self.model = joblib.load(model_path)
            print(f"模型加载成功: {model_path}")
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise
    
    def load_feature_extractor(self, extractor_path: str):
        """
        加载特征提取器
        
        参数:
            extractor_path: 特征提取器文件路径
        """
        try:
            self.feature_extractor = joblib.load(extractor_path)
            print(f"特征提取器加载成功: {extractor_path}")
        except Exception as e:
            print(f"特征提取器加载失败: {e}")
            raise
    
    def preprocess_text(self, text: str) -> str:
        """
        预处理单个文本
        
        参数:
            text: 原始文本
            
        返回:
            预处理后的文本
        """
        return self.preprocessor.preprocess_single_text(text)
    
    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        提取文本特征
        
        参数:
            texts: 文本列表
            
        返回:
            特征矩阵
        """
        if self.feature_extractor:
            return self.feature_extractor.transform(texts)
        else:
            # 如果没有加载特征提取器，使用默认方法
            return self.feature_engineer.extract_features(texts, 'tfidf', fit=False)
    
    def predict_single(self, text: str, return_probability: bool = False) -> Union[str, Tuple[str, float]]:
        """
        预测单个文本
        
        参数:
            text: 待预测文本
            return_probability: 是否返回概率
            
        返回:
            预测结果（标签或标签+概率）
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        # 预处理文本
        processed_text = self.preprocess_text(text)
        
        # 提取特征
        features = self.extract_features([processed_text])
        
        # 预测
        if return_probability:
            probabilities = self.model.predict_proba(features)[0]
            predicted_class = self.model.predict(features)[0]
            
            # 获取标签名称
            if hasattr(self.model, 'label_encoder'):
                label_encoder = self.model.label_encoder
                reverse_encoder = {v: k for k, v in label_encoder.items()}
                predicted_label = reverse_encoder.get(predicted_class, str(predicted_class))
                confidence = probabilities[predicted_class]
            else:
                predicted_label = str(predicted_class)
                confidence = np.max(probabilities)
            
            return predicted_label, confidence
        else:
            predicted_class = self.model.predict(features)[0]
            
            if hasattr(self.model, 'label_encoder'):
                label_encoder = self.model.label_encoder
                reverse_encoder = {v: k for k, v in label_encoder.items()}
                return reverse_encoder.get(predicted_class, str(predicted_class))
            else:
                return str(predicted_class)
    
    def predict_batch(self, texts: List[str], return_probabilities: bool = False) -> Union[List[str], Tuple[List[str], List[float]]]:
        """
        批量预测
        
        参数:
            texts: 文本列表
            return_probabilities: 是否返回概率
            
        返回:
            预测结果列表
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        # 预处理文本
        processed_texts = [self.preprocess_text(text) for text in texts]
        
        # 提取特征
        features = self.extract_features(processed_texts)
        
        # 预测
        if return_probabilities:
            probabilities = self.model.predict_proba(features)
            predicted_classes = self.model.predict(features)
            
            # 获取标签名称和置信度
            if hasattr(self.model, 'label_encoder'):
                label_encoder = self.model.label_encoder
                reverse_encoder = {v: k for k, v in label_encoder.items()}
                
                predicted_labels = []
                confidences = []
                
                for i, class_idx in enumerate(predicted_classes):
                    label = reverse_encoder.get(class_idx, str(class_idx))
                    confidence = probabilities[i][class_idx]
                    
                    predicted_labels.append(label)
                    confidences.append(confidence)
                
                return predicted_labels, confidences
            else:
                predicted_labels = [str(cls) for cls in predicted_classes]
                confidences = [np.max(probs) for probs in probabilities]
                
                return predicted_labels, confidences
        else:
            predicted_classes = self.model.predict(features)
            
            if hasattr(self.model, 'label_encoder'):
                label_encoder = self.model.label_encoder
                reverse_encoder = {v: k for k, v in label_encoder.items()}
                return [reverse_encoder.get(cls, str(cls)) for cls in predicted_classes]
            else:
                return [str(cls) for cls in predicted_classes]
    
    def get_prediction_details(self, text: str) -> Dict:
        """
        获取详细的预测信息
        
        参数:
            text: 待预测文本
            
        返回:
            包含详细预测信息的字典
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        # 预处理文本
        processed_text = self.preprocess_text(text)
        
        # 提取特征
        features = self.extract_features([processed_text])
        
        # 获取预测概率
        probabilities = self.model.predict_proba(features)[0]
        predicted_class = self.model.predict(features)[0]
        
        # 构建详细结果
        details = {
            'original_text': text,
            'processed_text': processed_text,
            'predicted_class': int(predicted_class),
            'confidence': float(probabilities[predicted_class])
        }
        
        # 添加标签名称
        if hasattr(self.model, 'label_encoder'):
            label_encoder = self.model.label_encoder
            reverse_encoder = {v: k for k, v in label_encoder.items()}
            details['predicted_label'] = reverse_encoder.get(predicted_class, str(predicted_class))
        else:
            details['predicted_label'] = str(predicted_class)
        
        # 添加所有类别的概率
        if hasattr(self.model, 'label_encoder'):
            label_encoder = self.model.label_encoder
            class_probabilities = {}
            for label, class_idx in label_encoder.items():
                if class_idx < len(probabilities):
                    class_probabilities[label] = float(probabilities[class_idx])
            details['class_probabilities'] = class_probabilities
        else:
            details['class_probabilities'] = {
                f'Class_{i}': float(prob) for i, prob in enumerate(probabilities)
            }
        
        return details
    
    def analyze_confidence(self, texts: List[str], confidence_threshold: float = 0.7) -> Dict:
        """
        分析预测置信度
        
        参数:
            texts: 文本列表
            confidence_threshold: 置信度阈值
            
        返回:
            置信度分析结果
        """
        predictions, confidences = self.predict_batch(texts, return_probabilities=True)
        
        analysis = {
            'total_samples': len(texts),
            'high_confidence_samples': sum(1 for conf in confidences if conf >= confidence_threshold),
            'low_confidence_samples': sum(1 for conf in confidences if conf < confidence_threshold),
            'average_confidence': np.mean(confidences),
            'min_confidence': np.min(confidences),
            'max_confidence': np.max(confidences),
            'confidence_distribution': {
                '>= 0.9': sum(1 for conf in confidences if conf >= 0.9),
                '0.7-0.9': sum(1 for conf in confidences if 0.7 <= conf < 0.9),
                '0.5-0.7': sum(1 for conf in confidences if 0.5 <= conf < 0.7),
                '< 0.5': sum(1 for conf in confidences if conf < 0.5)
            }
        }
        
        return analysis

def demo_inference():
    """
    演示推理预测功能
    """
    print("=== 推理预测演示 ===")
    
    # 创建示例文本
    test_texts = [
        "今天天气真好，适合出去散步",
        "这部电影太糟糕了，浪费了我的时间",
        "苹果公司发布了新的iPhone产品",
        "这个游戏太好玩了，我玩了整整一天"
    ]
    
    # 初始化预测器
    predictor = Predictor()
    
    # 注意：在实际使用中需要先训练并保存模型
    # 这里使用模拟数据进行演示
    print("\n注意: 由于没有训练好的模型，以下演示使用模拟数据")
    print("在实际使用中，请先训练模型并保存到 data/models/ 目录")
    
    # 模拟预测功能
    print("\n模拟预测功能:")
    for text in test_texts:
        print(f"\n文本: {text}")
        print(f"预处理后: {predictor.preprocess_text(text)}")
        print("预测: [需要加载训练好的模型]")
    
    # 模拟详细预测信息
    print("\n模拟详细预测信息:")
    sample_text = "今天天气真好"
    details = {
        'original_text': sample_text,
        'processed_text': predictor.preprocess_text(sample_text),
        'predicted_label': '积极',
        'confidence': 0.85,
        'class_probabilities': {
            '积极': 0.85,
            '消极': 0.10,
            '中性': 0.05
        }
    }
    print(f"详细预测信息: {details}")
    
    print("\n推理预测演示完成!")
    print("\n使用说明:")
    print("1. 首先训练模型: python src/model_training.py")
    print("2. 然后加载模型进行预测:")
    print("   predictor = Predictor('data/models/svm_model.pkl', 'data/models/tfidf_extractor.pkl')")
    print("   result = predictor.predict_single('你的文本')")

if __name__ == "__main__":
    # 直接运行此文件时执行演示
    demo_inference()