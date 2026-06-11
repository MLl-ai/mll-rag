"""
模型训练模块
训练各种机器学习模型，包括传统模型和深度学习模型
支持交叉验证、早停、模型保存等功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from tqdm import tqdm

from config.config import MODEL_CONFIG, TRAINING_CONFIG, DATA_PATHS
from src.feature_engineering import FeatureEngineer

class BaseModel:
    """
    模型基类
    定义模型的统一接口
    """
    
    def __init__(self, config: Dict):
        """
        初始化模型
        
        参数:
            config: 模型配置
        """
        self.config = config
        self.model = None
        self.is_trained = False
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        训练模型
        
        参数:
            X: 特征矩阵
            y: 标签向量
        """
        raise NotImplementedError("子类必须实现fit方法")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测标签
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签
        """
        raise NotImplementedError("子类必须实现predict方法")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        参数:
            X: 特征矩阵
            
        返回:
            预测概率矩阵
        """
        raise NotImplementedError("子类必须实现predict_proba方法")
    
    def save(self, filepath: str):
        """
        保存模型
        
        参数:
            filepath: 保存路径
        """
        joblib.dump(self, filepath)
        print(f"模型已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """
        加载模型
        
        参数:
            filepath: 文件路径
            
        返回:
            加载的模型实例
        """
        return joblib.load(filepath)

class SVMModel(BaseModel):
    """
    支持向量机模型
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化SVM模型
        
        参数:
            config: SVM配置
        """
        super().__init__(config or MODEL_CONFIG['svm'])
        self.model = SVC(
            kernel=self.config.get('kernel', 'linear'),
            C=self.config.get('C', 1.0),
            probability=self.config.get('probability', True),
            random_state=self.config.get('random_state', 42)
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        训练SVM模型
        
        参数:
            X: 特征矩阵
            y: 标签向量
        """
        self.model.fit(X, y)
        self.is_trained = True
        print("SVM模型训练完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        使用SVM模型预测
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        使用SVM模型预测概率
        
        参数:
            X: 特征矩阵
            
        返回:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        return self.model.predict_proba(X)

class RandomForestModel(BaseModel):
    """
    随机森林模型
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化随机森林模型
        
        参数:
            config: 随机森林配置
        """
        super().__init__(config or MODEL_CONFIG['random_forest'])
        self.model = RandomForestClassifier(
            n_estimators=self.config.get('n_estimators', 100),
            max_depth=self.config.get('max_depth', 10),
            random_state=self.config.get('random_state', 42),
            n_jobs=-1  # 使用所有CPU核心
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        训练随机森林模型
        
        参数:
            X: 特征矩阵
            y: 标签向量
        """
        self.model.fit(X, y)
        self.is_trained = True
        print("随机森林模型训练完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        使用随机森林模型预测
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        使用随机森林模型预测概率
        
        参数:
            X: 特征矩阵
            
        返回:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        return self.model.predict_proba(X)

class LSTMModel(BaseModel):
    """
    LSTM深度学习模型
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化LSTM模型
        
        参数:
            config: LSTM配置
        """
        super().__init__(config or MODEL_CONFIG['lstm'])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模型参数
        self.vocab_size = None
        self.num_classes = None
        self.embedding_dim = self.config.get('embedding_dim', 300)
        self.hidden_dim = self.config.get('hidden_dim', 128)
        self.num_layers = self.config.get('num_layers', 2)
        self.dropout = self.config.get('dropout', 0.3)
        
        self.model = None
        self.optimizer = None
        self.criterion = None
    
    def _build_model(self):
        """
        构建LSTM模型架构
        """
        self.model = nn.Sequential(
            nn.Embedding(self.vocab_size, self.embedding_dim),
            nn.LSTM(
                input_size=self.embedding_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
                dropout=self.dropout if self.num_layers > 1 else 0
            ),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
            nn.Softmax(dim=1)
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.config.get('learning_rate', 0.001)
        )
        self.criterion = nn.CrossEntropyLoss()
    
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 10):
        """
        训练LSTM模型
        
        参数:
            X: 特征矩阵（词索引序列）
            y: 标签向量
            epochs: 训练轮数
        """
        if self.model is None:
            self.vocab_size = int(np.max(X)) + 1
            self.num_classes = len(np.unique(y))
            self._build_model()
        
        # 转换为PyTorch张量
        X_tensor = torch.LongTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        # 训练循环
        self.model.train()
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(X_tensor)
            loss = self.criterion(outputs, y_tensor)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            if epoch % 5 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
        
        self.is_trained = True
        print("LSTM模型训练完成")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        使用LSTM模型预测
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.LongTensor(X).to(self.device)
            outputs = self.model(X_tensor)
            predictions = torch.argmax(outputs, dim=1)
            
        return predictions.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        使用LSTM模型预测概率
        
        参数:
            X: 特征矩阵
            
        返回:
            预测概率
        """
        if not self.is_trained:
            raise ValueError("请先训练模型")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.LongTensor(X).to(self.device)
            outputs = self.model(X_tensor)
            
        return outputs.cpu().numpy()

class ModelTrainer:
    """
    模型训练器
    管理多种模型的训练和评估
    """
    
    def __init__(self):
        """
        初始化模型训练器
        """
        self.models = {}
        self.feature_engineer = FeatureEngineer()
        
    def create_model(self, model_type: str, config: Dict = None) -> BaseModel:
        """
        创建模型
        
        参数:
            model_type: 模型类型 ('svm', 'random_forest', 'lstm')
            config: 配置参数
            
        返回:
            模型实例
        """
        if model_type == 'svm':
            model = SVMModel(config)
        elif model_type == 'random_forest':
            model = RandomForestModel(config)
        elif model_type == 'lstm':
            model = LSTMModel(config)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        self.models[model_type] = model
        return model
    
    def train_model(self, texts: List[str], labels: List[str], 
                   model_type: str = 'svm', feature_method: str = 'tfidf') -> BaseModel:
        """
        训练模型
        
        参数:
            texts: 文本列表
            labels: 标签列表
            model_type: 模型类型
            feature_method: 特征提取方法
            
        返回:
            训练好的模型
        """
        print(f"正在训练{model_type}模型，使用{feature_method}特征...")
        
        # 提取特征
        features = self.feature_engineer.extract_features(texts, feature_method)
        
        # 转换标签为数值
        label_encoder = {label: idx for idx, label in enumerate(set(labels))}
        y = np.array([label_encoder[label] for label in labels])
        
        # 创建模型
        model = self.create_model(model_type)
        
        # 训练模型
        model.fit(features, y)
        
        # 保存标签编码器
        model.label_encoder = label_encoder
        
        return model
    
    def evaluate_model(self, model: BaseModel, test_texts: List[str], 
                      test_labels: List[str], feature_method: str = 'tfidf') -> Dict:
        """
        评估模型性能
        
        参数:
            model: 训练好的模型
            test_texts: 测试文本
            test_labels: 测试标签
            feature_method: 特征提取方法
            
        返回:
            评估指标字典
        """
        # 提取特征
        features = self.feature_engineer.extract_features(test_texts, feature_method, fit=False)
        
        # 转换标签
        y_true = np.array([model.label_encoder[label] for label in test_labels])
        
        # 预测
        y_pred = model.predict(features)
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        return metrics
    
    def save_models(self):
        """
        保存所有训练好的模型
        """
        for model_type, model in self.models.items():
            if model.is_trained:
                filepath = DATA_PATHS['models'] / f'{model_type}_model.pkl'
                model.save(filepath)

def demo_model_training():
    """
    演示模型训练功能
    """
    print("=== 模型训练演示 ===")
    
    # 创建示例数据
    sample_texts = [
        "今天天气真好，适合出去散步", "这部电影太糟糕了，浪费了我的时间",
        "苹果公司发布了新的iPhone产品", "中国队在奥运会上获得了金牌",
        "这个游戏太好玩了，我玩了整整一天", "学习Python编程对职业发展很有帮助",
        "医生建议每天锻炼30分钟有益健康", "这部电影的剧情非常精彩，演员表演出色"
    ]
    sample_labels = ["积极", "消极", "科技", "体育", "娱乐", "教育", "健康", "娱乐"]
    
    # 初始化训练器
    trainer = ModelTrainer()
    
    # 1. 训练SVM模型
    print("\n1. 训练SVM模型:")
    svm_model = trainer.train_model(sample_texts, sample_labels, 'svm', 'tfidf')
    
    # 2. 训练随机森林模型
    print("\n2. 训练随机森林模型:")
    rf_model = trainer.train_model(sample_texts, sample_labels, 'random_forest', 'tfidf')
    
    # 3. 评估模型
    print("\n3. 模型评估:")
    test_texts = sample_texts[:2]  # 使用前两个样本作为测试
    test_labels = sample_labels[:2]
    
    svm_metrics = trainer.evaluate_model(svm_model, test_texts, test_labels)
    rf_metrics = trainer.evaluate_model(rf_model, test_texts, test_labels)
    
    print(f"SVM模型指标: {svm_metrics}")
    print(f"随机森林模型指标: {rf_metrics}")
    
    # 4. 保存模型
    trainer.save_models()
    
    print("\n模型训练演示完成!")

if __name__ == "__main__":
    # 直接运行此文件时执行演示
    demo_model_training()