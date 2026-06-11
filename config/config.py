"""
AI文本分类系统配置文件
这个文件包含项目的所有配置参数，包括路径、模型参数、训练参数等
"""

import os
from pathlib import Path

# 项目根目录路径配置
# 使用pathlib.Path确保跨平台兼容性
PROJECT_ROOT = Path(__file__).parent.parent  # 获取项目根目录

# 数据路径配置
DATA_PATHS = {
    'raw': PROJECT_ROOT / 'data' / 'raw',           # 原始数据存放路径
    'processed': PROJECT_ROOT / 'data' / 'processed',  # 处理后数据存放路径
    'models': PROJECT_ROOT / 'data' / 'models',     # 模型保存路径
    'temp': PROJECT_ROOT / 'data' / 'temp'          # 临时文件路径
}

# 确保所有数据目录都存在
for path in DATA_PATHS.values():
    path.mkdir(parents=True, exist_ok=True)

# 模型配置
MODEL_CONFIG = {
    # 传统机器学习模型配置
    'svm': {
        'kernel': 'linear',                         # SVM核函数类型
        'C': 1.0,                                   # 正则化参数
        'probability': True                         # 是否启用概率预测
    },
    'random_forest': {
        'n_estimators': 100,                        # 决策树数量
        'max_depth': 10,                            # 树的最大深度
        'random_state': 42                          # 随机种子
    },
    'naive_bayes': {
        'alpha': 1.0                                # 平滑参数
    },
    
    # 深度学习模型配置
    'bert': {
        'model_name': 'bert-base-chinese',          # BERT模型名称
        'max_length': 512,                          # 最大序列长度
        'batch_size': 16,                           # 批处理大小
        'learning_rate': 2e-5,                      # 学习率
        'num_epochs': 3                             # 训练轮数
    },
    'lstm': {
        'embedding_dim': 300,                       # 词向量维度
        'hidden_dim': 128,                          # LSTM隐藏层维度
        'num_layers': 2,                            # LSTM层数
        'dropout': 0.3,                             # 丢弃率
        'learning_rate': 0.001                      # 学习率
    }
}

# 特征工程配置
FEATURE_CONFIG = {
    'tfidf': {
        'max_features': 5000,                       # TF-IDF最大特征数
        'ngram_range': (1, 2),                      # n-gram范围
        'min_df': 2,                                # 最小文档频率
        'max_df': 0.8                               # 最大文档频率
    },
    'word2vec': {
        'vector_size': 300,                         # 词向量维度
        'window': 5,                                # 上下文窗口大小
        'min_count': 2,                             # 最小词频
        'workers': 4                                # 并行工作数
    },
    'text_preprocessing': {
        'remove_punctuation': True,                 # 是否移除标点
        'remove_numbers': True,                     # 是否移除数字
        'remove_stopwords': True,                   # 是否移除停用词
        'lemmatization': True,                      # 是否词形还原
        'lowercase': True                           # 是否转为小写
    }
}

# 训练配置
TRAINING_CONFIG = {
    'test_size': 0.2,                               # 测试集比例
    'validation_size': 0.1,                         # 验证集比例
    'random_state': 42,                             # 随机种子
    'cv_folds': 5,                                  # 交叉验证折数
    'early_stopping_patience': 3                    # 早停耐心值
}

# API配置
API_CONFIG = {
    'host': '0.0.0.0',                              # API服务器地址
    'port': 8000,                                   # API服务器端口
    'debug': True,                                  # 调试模式
    'reload': True,                                 # 自动重载
    'workers': 1                                    # 工作进程数
}

# 日志配置
LOGGING_CONFIG = {
    'level': 'INFO',                                # 日志级别
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': PROJECT_ROOT / 'logs' / 'app.log'       # 日志文件路径
}

# 确保日志目录存在
(LOGGING_CONFIG['file'].parent).mkdir(parents=True, exist_ok=True)

# 类别标签配置
CLASS_LABELS = {
    'news': ['体育', '财经', '科技', '娱乐', '健康', '教育'],  # 新闻分类标签
    'sentiment': ['积极', '消极', '中性']                    # 情感分析标签
}

# 性能指标配置
METRICS_CONFIG = {
    'classification': ['accuracy', 'precision', 'recall', 'f1'],
    'regression': ['mse', 'mae', 'r2']
}

# 环境变量配置（可从.env文件加载）
ENV_CONFIG = {
    'model_cache_dir': os.getenv('MODEL_CACHE_DIR', DATA_PATHS['models']),
    'api_key': os.getenv('API_KEY', ''),
    'database_url': os.getenv('DATABASE_URL', 'sqlite:///app.db')
}

def get_config():
    """
    获取完整配置字典
    返回: 包含所有配置的字典
    """
    return {
        'data_paths': DATA_PATHS,
        'model_config': MODEL_CONFIG,
        'feature_config': FEATURE_CONFIG,
        'training_config': TRAINING_CONFIG,
        'api_config': API_CONFIG,
        'logging_config': LOGGING_CONFIG,
        'class_labels': CLASS_LABELS,
        'metrics_config': METRICS_CONFIG,
        'env_config': ENV_CONFIG
    }

def print_config_summary():
    """
    打印配置摘要信息
    """
    config = get_config()
    print("=== AI文本分类系统配置摘要 ===")
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据目录: {config['data_paths']['raw']}")
    print(f"模型保存路径: {config['data_paths']['models']}")
    print(f"API地址: {config['api_config']['host']}:{config['api_config']['port']}")
    print(f"可用分类标签: {list(config['class_labels'].keys())}")

# 如果直接运行此文件，打印配置摘要
if __name__ == "__main__":
    print_config_summary()