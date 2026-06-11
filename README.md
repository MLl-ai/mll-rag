# 🤖 AI文本分类系统

一个完整的基于机器学习的智能文本分类系统，集成了数据处理、特征工程、模型训练、评估预测、API接口和Web界面。

## 📋 项目简介

本项目演示了一个完整的AI应用开发流程，涵盖了从数据处理到模型部署的所有环节。系统支持多种机器学习模型和特征提取方法，提供RESTful API和Web界面。

## 🚀 主要特性

- **📊 数据处理**: 文本清洗、分词、停用词处理
- **⚡ 特征工程**: TF-IDF、Word2Vec、BERT等多种特征提取
- **🤖 模型训练**: SVM、随机森林、LSTM等多种模型
- **📈 模型评估**: 多种评估指标、可视化分析
- **🔮 推理预测**: 单文本/批量预测、置信度分析
- **🌐 API接口**: RESTful API，支持多种预测方式
- **💻 Web界面**: 用户友好的Web操作界面
- **🔧 配置管理**: 集中式配置管理
- **🧪 测试框架**: 完整的测试用例

## 🛠️ 技术栈

### 后端技术
- **Python 3.8+** - 主要编程语言
- **FastAPI** - 现代高性能Web框架
- **scikit-learn** - 机器学习库
- **PyTorch** - 深度学习框架
- **transformers** - 预训练模型库
- **pandas/numpy** - 数据处理
- **matplotlib/seaborn** - 数据可视化

### 前端技术
- **HTML5/CSS3** - 页面结构和样式
- **JavaScript** - 前端交互逻辑
- **现代CSS特性** - Flexbox、Grid布局

### 开发工具
- **pytest** - 测试框架
- **joblib** - 模型序列化
- **uvicorn** - ASGI服务器

## 📁 项目结构

```
ai-text-classifier/
├── data/                    # 数据目录
│   ├── raw/                # 原始数据
│   ├── processed/          # 处理后的数据
│   └── models/             # 训练好的模型
├── src/                    # 源代码
│   ├── data_preprocessing.py    # 数据预处理
│   ├── feature_engineering.py   # 特征工程
│   ├── model_training.py        # 模型训练
│   ├── model_evaluation.py      # 模型评估
│   └── inference.py            # 推理预测
├── api/                    # API接口
│   └── app.py              # FastAPI应用
├── web/                    # Web界面
│   ├── index.html          # 主页面
│   ├── style.css           # 样式文件
│   └── app.js              # 前端逻辑
├── config/                 # 配置文件
│   └── config.py           # 主配置
├── tests/                  # 测试文件
├── utils/                  # 工具函数
├── requirements.txt        # Python依赖
├── run.py                 # 启动脚本
└── README.md              # 项目说明
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <项目地址>
cd ai-text-classifier

# 安装依赖
pip install -r requirements.txt
```

### 2. 检查依赖

```bash
python run.py check
```

### 3. 运行完整演示

```bash
python run.py all
```

### 4. 启动API服务

```bash
python run.py api
```

访问API文档: http://localhost:8000/docs

### 5. 使用Web界面

打开 `web/index.html` 文件在浏览器中查看Web界面

## 📚 详细使用说明

### 数据预处理

```python
from src.data_preprocessing import TextPreprocessor

preprocessor = TextPreprocessor()
processed_text = preprocessor.preprocess_single_text("今天天气真好！")
print(processed_text)  # 输出: 今天 天气 真好
```

### 特征工程

```python
from src.feature_engineering import FeatureEngineer

engineer = FeatureEngineer()
features = engineer.extract_features(["示例文本"], 'tfidf')
```

### 模型训练

```python
from src.model_training import ModelTrainer

trainer = ModelTrainer()
model = trainer.train_model(texts, labels, 'svm', 'tfidf')
```

### 推理预测

```python
from src.inference import Predictor

predictor = Predictor('data/models/svm_model.pkl', 'data/models/tfidf_extractor.pkl')
result = predictor.predict_single("测试文本")
```

### API使用

```bash
# 单个文本预测
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "今天天气真好", "return_probability": true}'

# 批量预测
curl -X POST "http://localhost:8000/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["文本1", "文本2"], "return_probabilities": true}'
```

## 🔧 配置说明

项目配置集中在 `config/config.py` 文件中，包括：

- **模型参数**: SVM、随机森林、LSTM等模型的超参数
- **特征工程**: TF-IDF、Word2Vec、BERT的配置
- **训练设置**: 数据集划分、交叉验证参数
- **API配置**: 服务器地址、端口等
- **路径配置**: 数据、模型、日志等路径

## 🧪 测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试
pytest tests/test_data.py
```

## 📈 性能指标

系统支持多种评估指标：
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数 (F1-Score)
- AUC曲线
- 混淆矩阵
- 学习曲线

## 🔮 扩展功能

### 支持的模型类型
- 传统机器学习: SVM、随机森林、朴素贝叶斯、逻辑回归
- 深度学习: LSTM、BERT、Transformer

### 支持的特征提取
- 统计特征: TF-IDF、词袋模型
- 词向量: Word2Vec、GloVe
- 上下文嵌入: BERT、RoBERTa

### 部署选项
- 本地部署
- Docker容器化
- 云服务部署 (AWS、Azure、GCP)

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🙏 致谢

感谢以下开源项目的支持：
- [scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [FastAPI](https://fastapi.tiangolo.com/)

## 📞 联系我们

如有问题或建议，请通过以下方式联系：
- 提交 Issue
- 发送邮件
- 参与讨论

---

**🎉 感谢使用AI文本分类系统！**