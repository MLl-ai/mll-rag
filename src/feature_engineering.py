"""
特征工程模块
将文本数据转换为机器学习模型可以理解的数值特征
包括：TF-IDF、Word2Vec、BERT等多种特征提取方法
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec
from transformers import AutoTokenizer, AutoModel
import torch
import joblib

from config.config import FEATURE_CONFIG, DATA_PATHS

class FeatureExtractor:
    """
    特征提取器基类
    定义特征提取的统一接口
    """
    
    def __init__(self, config: Dict):
        """
        初始化特征提取器
        
        参数:
            config: 特征提取配置
        """
        self.config = config
        self.is_fitted = False  # 标记是否已经拟合
        
    def fit(self, texts: List[str]):
        """
        在训练数据上拟合特征提取器
        
        参数:
            texts: 训练文本列表
        """
        raise NotImplementedError("子类必须实现fit方法")
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为特征向量
        
        参数:
            texts: 待转换的文本列表
            
        返回:
            特征矩阵
        """
        raise NotImplementedError("子类必须实现transform方法")
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        拟合并转换文本数据
        
        参数:
            texts: 文本列表
            
        返回:
            特征矩阵
        """
        self.fit(texts)
        return self.transform(texts)
    
    def save(self, filepath: str):
        """
        保存特征提取器
        
        参数:
            filepath: 保存路径
        """
        joblib.dump(self, filepath)
        print(f"特征提取器已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """
        加载特征提取器
        
        参数:
            filepath: 文件路径
            
        返回:
            加载的特征提取器实例
        """
        return joblib.load(filepath)

class TFIDFExtractor(FeatureExtractor):
    """
    TF-IDF特征提取器
    将文本转换为TF-IDF特征向量
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化TF-IDF提取器
        
        参数:
            config: TF-IDF配置
        """
        super().__init__(config or FEATURE_CONFIG['tfidf'])
        self.vectorizer = None
        
    def fit(self, texts: List[str]):
        """
        拟合TF-IDF向量器
        
        参数:
            texts: 训练文本列表
        """
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.get('max_features', 5000),
            ngram_range=self.config.get('ngram_range', (1, 2)),
            min_df=self.config.get('min_df', 2),
            max_df=self.config.get('max_df', 0.8),
            sublinear_tf=True  # 使用子线性TF缩放
        )
        self.vectorizer.fit(texts)
        self.is_fitted = True
        print(f"TF-IDF特征提取器拟合完成，词汇表大小: {len(self.vectorizer.vocabulary_)}")
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为TF-IDF特征
        
        参数:
            texts: 待转换文本列表
            
        返回:
            TF-IDF特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("请先调用fit方法拟合特征提取器")
        
        return self.vectorizer.transform(texts).toarray()
    
    def get_feature_names(self) -> List[str]:
        """
        获取特征名称
        
        返回:
            特征名称列表
        """
        if self.vectorizer:
            return self.vectorizer.get_feature_names_out().tolist()
        return []

class Word2VecExtractor(FeatureExtractor):
    """
    Word2Vec特征提取器
    使用Word2Vec模型生成词向量，然后聚合为文档向量
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化Word2Vec提取器
        
        参数:
            config: Word2Vec配置
        """
        super().__init__(config or FEATURE_CONFIG['word2vec'])
        self.model = None
        
    def fit(self, texts: List[str]):
        """
        训练Word2Vec模型
        
        参数:
            texts: 分词后的文本列表（每个文本是词语列表）
        """
        # 确保文本已经分词
        tokenized_texts = [text.split() if isinstance(text, str) else text for text in texts]
        
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.config.get('vector_size', 300),
            window=self.config.get('window', 5),
            min_count=self.config.get('min_count', 2),
            workers=self.config.get('workers', 4),
            sg=1  # 使用skip-gram模型
        )
        self.is_fitted = True
        print(f"Word2Vec模型训练完成，词汇表大小: {len(self.model.wv.key_to_index)}")
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为Word2Vec特征
        
        参数:
            texts: 分词后的文本列表
            
        返回:
            Word2Vec特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("请先调用fit方法训练Word2Vec模型")
        
        tokenized_texts = [text.split() if isinstance(text, str) else text for text in texts]
        features = []
        
        for tokens in tokenized_texts:
            vectors = []
            for token in tokens:
                if token in self.model.wv:
                    vectors.append(self.model.wv[token])
            
            if vectors:
                # 使用平均池化生成文档向量
                doc_vector = np.mean(vectors, axis=0)
            else:
                # 如果没有有效词语，使用零向量
                doc_vector = np.zeros(self.config.get('vector_size', 300))
            
            features.append(doc_vector)
        
        return np.array(features)

class BERTExtractor(FeatureExtractor):
    """
    BERT特征提取器
    使用预训练的BERT模型提取文本特征
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化BERT提取器
        
        参数:
            config: BERT配置
        """
        super().__init__(config or FEATURE_CONFIG.get('bert', {}))
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def fit(self, texts: List[str]):
        """
        加载BERT模型和分词器
        
        参数:
            texts: 训练文本列表（仅用于获取模型，BERT不需要训练）
        """
        model_name = self.config.get('model_name', 'bert-base-chinese')
        
        print(f"正在加载BERT模型: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # 设置为评估模式
        
        self.is_fitted = True
        print(f"BERT模型加载完成，设备: {self.device}")
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        使用BERT提取文本特征
        
        参数:
            texts: 待转换文本列表
            
        返回:
            BERT特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("请先调用fit方法加载BERT模型")
        
        features = []
        max_length = self.config.get('max_length', 512)
        batch_size = self.config.get('batch_size', 16)
        
        # 分批处理文本
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # 分词和编码
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            ).to(self.device)
            
            # 前向传播
            with torch.no_grad():
                outputs = self.model(**inputs)
                
                # 使用[CLS] token的输出作为文档表示
                batch_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                features.extend(batch_features)
        
        return np.array(features)

class FeatureEngineer:
    """
    特征工程师
    管理多种特征提取方法
    """
    
    def __init__(self):
        """
        初始化特征工程师
        """
        self.extractors = {}
        
    def create_extractor(self, method: str, config: Dict = None) -> FeatureExtractor:
        """
        创建特征提取器
        
        参数:
            method: 特征提取方法 ('tfidf', 'word2vec', 'bert')
            config: 配置参数
            
        返回:
            特征提取器实例
        """
        if method == 'tfidf':
            extractor = TFIDFExtractor(config)
        elif method == 'word2vec':
            extractor = Word2VecExtractor(config)
        elif method == 'bert':
            extractor = BERTExtractor(config)
        else:
            raise ValueError(f"不支持的特征提取方法: {method}")
        
        self.extractors[method] = extractor
        return extractor
    
    def extract_features(self, texts: List[str], method: str = 'tfidf', 
                        fit: bool = True) -> np.ndarray:
        """
        提取特征
        
        参数:
            texts: 文本列表
            method: 特征提取方法
            fit: 是否拟合提取器
            
        返回:
            特征矩阵
        """
        if method not in self.extractors:
            self.create_extractor(method)
        
        extractor = self.extractors[method]
        
        if fit:
            return extractor.fit_transform(texts)
        else:
            return extractor.transform(texts)
    
    def save_extractors(self):
        """
        保存所有特征提取器
        """
        for method, extractor in self.extractors.items():
            if extractor.is_fitted:
                filepath = DATA_PATHS['models'] / f'{method}_extractor.pkl'
                extractor.save(filepath)

def demo_feature_engineering():
    """
    演示特征工程功能
    """
    print("=== 特征工程演示 ===")
    
    # 创建示例文本数据
    sample_texts = [
        "今天天气真好，适合出去散步",
        "这部电影太糟糕了，浪费了我的时间",
        "苹果公司发布了新的iPhone产品",
        "中国队在奥运会上获得了金牌"
    ]
    
    # 初始化特征工程师
    engineer = FeatureEngineer()
    
    # 1. TF-IDF特征提取
    print("\n1. TF-IDF特征提取:")
    tfidf_features = engineer.extract_features(sample_texts, 'tfidf')
    print(f"TF-IDF特征形状: {tfidf_features.shape}")
    print(f"前5个特征值: {tfidf_features[0][:5]}")
    
    # 2. Word2Vec特征提取
    print("\n2. Word2Vec特征提取:")
    word2vec_features = engineer.extract_features(sample_texts, 'word2vec')
    print(f"Word2Vec特征形状: {word2vec_features.shape}")
    print(f"前5个特征值: {word2vec_features[0][:5]}")
    
    # 3. BERT特征提取（需要网络连接）
    print("\n3. BERT特征提取:")
    try:
        bert_features = engineer.extract_features(sample_texts, 'bert')
        print(f"BERT特征形状: {bert_features.shape}")
        print(f"前5个特征值: {bert_features[0][:5]}")
    except Exception as e:
        print(f"BERT特征提取失败: {e}")
    
    # 保存特征提取器
    engineer.save_extractors()
    
    print("\n特征工程演示完成!")

if __name__ == "__main__":
    # 直接运行此文件时执行演示
    demo_feature_engineering()