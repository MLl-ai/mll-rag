"""
数据预处理模块
负责文本数据的清洗、转换和准备
包括：文本清洗、分词、停用词处理、数据标准化等
"""

import re
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import jieba
from config.config import FEATURE_CONFIG, DATA_PATHS

class TextPreprocessor:
    """
    文本预处理类
    实现文本数据的各种清洗和转换操作
    """
    
    def __init__(self, config: Dict = None):
        """
        初始化文本预处理器
        
        参数:
            config: 配置字典，包含预处理参数
        """
        self.config = config or FEATURE_CONFIG['text_preprocessing']  # 使用默认配置
        self.stopwords = self._load_stopwords()  # 加载停用词表
        
    def _load_stopwords(self) -> set:
        """
        加载停用词表
        
        返回:
            停用词集合
        """
        stopwords_path = DATA_PATHS['raw'] / 'stopwords.txt'  # 停用词文件路径
        stopwords = set()
        
        if stopwords_path.exists():
            # 如果存在自定义停用词文件，加载它
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                stopwords = set(line.strip() for line in f)
        else:
            # 否则使用内置的常见停用词
            stopwords = {
                '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '他', '来', '下', '时候', '看', '得', '想', '她', '多', '天', '可以', '对', '小', '知道', '工作', '中国', '中', '年', '得', '能', '等', '与', '但', '而', '且', '或', '及', '其', '已', '因', '仍', '从', '对于', '关于', '由于', '为了', '通过', '根据', '按照', '随着', '作为', '对于', '关于', '由于', '为了', '通过', '根据', '按照', '随着', '作为'
            }
        
        return stopwords
    
    def clean_text(self, text: str) -> str:
        """
        清洗单个文本
        
        参数:
            text: 原始文本字符串
            
        返回:
            清洗后的文本
        """
        if not isinstance(text, str):
            return ""  # 如果输入不是字符串，返回空字符串
        
        cleaned_text = text
        
        # 1. 转换为小写（如果配置启用）
        if self.config.get('lowercase', True):
            cleaned_text = cleaned_text.lower()
        
        # 2. 移除标点符号（如果配置启用）
        if self.config.get('remove_punctuation', True):
            # 使用正则表达式移除标点符号
            cleaned_text = re.sub(r'[^\w\s]', ' ', cleaned_text)
        
        # 3. 移除数字（如果配置启用）
        if self.config.get('remove_numbers', True):
            cleaned_text = re.sub(r'\d+', ' ', cleaned_text)
        
        # 4. 移除多余空格
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        return cleaned_text
    
    def segment_text(self, text: str) -> List[str]:
        """
        对文本进行分词
        
        参数:
            text: 清洗后的文本
            
        返回:
            分词后的词语列表
        """
        if not text:
            return []  # 空文本返回空列表
        
        # 使用jieba进行中文分词
        words = jieba.cut(text)
        
        # 过滤停用词（如果配置启用）
        if self.config.get('remove_stopwords', True):
            words = [word for word in words if word not in self.stopwords and len(word) > 1]
        
        return list(words)
    
    def preprocess_single_text(self, text: str) -> str:
        """
        预处理单个文本（完整流程）
        
        参数:
            text: 原始文本
            
        返回:
            预处理后的文本（分词后用空格连接）
        """
        cleaned = self.clean_text(text)  # 清洗文本
        segmented = self.segment_text(cleaned)  # 分词
        
        return ' '.join(segmented)  # 用空格连接分词结果
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'text', 
                           label_column: str = 'label') -> pd.DataFrame:
        """
        预处理整个DataFrame
        
        参数:
            df: 包含文本数据的DataFrame
            text_column: 文本列名
            label_column: 标签列名
            
        返回:
            预处理后的DataFrame
        """
        if text_column not in df.columns:
            raise ValueError(f"文本列 '{text_column}' 不存在于DataFrame中")
        
        # 复制DataFrame避免修改原始数据
        processed_df = df.copy()
        
        # 应用文本预处理
        processed_df['processed_text'] = processed_df[text_column].apply(
            lambda x: self.preprocess_single_text(str(x) if pd.notna(x) else "")
        )
        
        # 移除空文本
        processed_df = processed_df[processed_df['processed_text'].str.len() > 0]
        
        return processed_df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str = 'processed_data.csv'):
        """
        保存处理后的数据
        
        参数:
            df: 处理后的DataFrame
            filename: 保存文件名
        """
        output_path = DATA_PATHS['processed'] / filename
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"处理后的数据已保存到: {output_path}")

def load_sample_data() -> pd.DataFrame:
    """
    加载示例数据
    
    返回:
        包含示例文本数据的DataFrame
    """
    # 创建示例数据
    sample_data = [
        {"text": "今天天气真好，适合出去散步。", "label": "积极"},
        {"text": "这部电影太糟糕了，浪费了我的时间。", "label": "消极"},
        {"text": "苹果公司发布了新的iPhone产品。", "label": "科技"},
        {"text": "中国队在奥运会上获得了金牌。", "label": "体育"},
        {"text": "这家餐厅的食物味道一般，服务还可以。", "label": "中性"},
        {"text": "股市今天大幅上涨，投资者都很高兴。", "label": "财经"},
        {"text": "这个游戏太好玩了，我玩了整整一天。", "label": "娱乐"},
        {"text": "学习Python编程对职业发展很有帮助。", "label": "教育"},
        {"text": "医生建议每天锻炼30分钟有益健康。", "label": "健康"},
        {"text": "这部电影的剧情非常精彩，演员表演出色。", "label": "娱乐"}
    ]
    
    return pd.DataFrame(sample_data)

def demo_preprocessing():
    """
    演示数据预处理功能
    """
    print("=== 数据预处理演示 ===")
    
    # 1. 加载示例数据
    df = load_sample_data()
    print(f"原始数据:\n{df.head()}")
    
    # 2. 初始化预处理器
    preprocessor = TextPreprocessor()
    
    # 3. 预处理单个文本示例
    sample_text = "今天天气真好，适合出去散步！123"
    processed = preprocessor.preprocess_single_text(sample_text)
    print(f"\n单个文本预处理示例:")
    print(f"原始: {sample_text}")
    print(f"处理后: {processed}")
    
    # 4. 预处理整个数据集
    processed_df = preprocessor.preprocess_dataframe(df)
    print(f"\n数据集预处理结果:")
    print(processed_df[['text', 'processed_text', 'label']].head())
    
    # 5. 保存处理后的数据
    preprocessor.save_processed_data(processed_df)
    
    print("\n数据预处理演示完成!")

if __name__ == "__main__":
    # 直接运行此文件时执行演示
    demo_preprocessing()