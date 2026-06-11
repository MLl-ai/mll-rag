#!/usr/bin/env python3
"""
AI文本分类系统启动脚本
提供统一的启动接口，支持多种运行模式
"""

import argparse
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def run_api():
    """
    启动API服务
    """
    print("🚀 启动AI文本分类API服务...")
    
    try:
        # 导入并运行FastAPI应用
        from api.app import app
        import uvicorn
        from config.config import API_CONFIG
        
        print(f"📡 API服务地址: http://{API_CONFIG['host']}:{API_CONFIG['port']}")
        print("📚 API文档地址: http://localhost:8000/docs")
        print("⏹️  按 Ctrl+C 停止服务")
        
        uvicorn.run(
            "api.app:app",
            host=API_CONFIG['host'],
            port=API_CONFIG['port'],
            reload=API_CONFIG['reload'],
            workers=API_CONFIG['workers']
        )
    except KeyboardInterrupt:
        print("\n👋 API服务已停止")
    except Exception as e:
        print(f"❌ API服务启动失败: {e}")
        sys.exit(1)

def run_training():
    """
    运行模型训练
    """
    print("🤖 开始模型训练...")
    
    try:
        from src.model_training import demo_model_training
        demo_model_training()
    except Exception as e:
        print(f"❌ 模型训练失败: {e}")
        sys.exit(1)

def run_evaluation():
    """
    运行模型评估
    """
    print("📊 开始模型评估...")
    
    try:
        from src.model_evaluation import demo_model_evaluation
        demo_model_evaluation()
    except Exception as e:
        print(f"❌ 模型评估失败: {e}")
        sys.exit(1)

def run_preprocessing():
    """
    运行数据预处理演示
    """
    print("🔧 开始数据预处理演示...")
    
    try:
        from src.data_preprocessing import demo_preprocessing
        demo_preprocessing()
    except Exception as e:
        print(f"❌ 数据预处理失败: {e}")
        sys.exit(1)

def run_feature_engineering():
    """
    运行特征工程演示
    """
    print("⚡ 开始特征工程演示...")
    
    try:
        from src.feature_engineering import demo_feature_engineering
        demo_feature_engineering()
    except Exception as e:
        print(f"❌ 特征工程失败: {e}")
        sys.exit(1)

def run_inference():
    """
    运行推理预测演示
    """
    print("🔮 开始推理预测演示...")
    
    try:
        from src.inference import demo_inference
        demo_inference()
    except Exception as e:
        print(f"❌ 推理预测失败: {e}")
        sys.exit(1)

def check_dependencies():
    """
    检查项目依赖
    """
    print("🔍 检查项目依赖...")
    
    required_packages = [
        'numpy', 'pandas', 'scikit-learn', 'torch', 'transformers',
        'fastapi', 'uvicorn', 'pydantic', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} - 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} - 未安装")
    
    if missing_packages:
        print(f"\n⚠️  缺少以下依赖包:")
        for package in missing_packages:
            print(f"   pip install {package}")
        print("\n💡 建议运行: pip install -r requirements.txt")
    else:
        print("\n🎉 所有依赖包检查通过!")

def show_project_info():
    """
    显示项目信息
    """
    print("""
🤖 AI文本分类系统
==================

📋 项目简介:
   基于机器学习的智能文本分类系统，支持多种模型和特征提取方法

🚀 主要功能:
   • 文本预处理和清洗
   • 多种特征提取方法 (TF-IDF, Word2Vec, BERT)
   • 多种机器学习模型 (SVM, 随机森林, LSTM等)
   • 模型评估和可视化
   • RESTful API接口
   • Web用户界面

📁 项目结构:
   ai-text-classifier/
   ├── data/           # 数据目录
   ├── src/            # 源代码
   ├── api/            # API接口
   ├── web/            # Web界面
   ├── config/         # 配置文件
   └── tests/          # 测试文件

🛠️ 使用方法:
   python run.py api           # 启动API服务
   python run.py train         # 训练模型
   python run.py evaluate      # 评估模型
   python run.py check         # 检查依赖
   python run.py info          # 显示项目信息

📚 技术栈:
   • 机器学习: scikit-learn, transformers
   • 深度学习: PyTorch
   • Web框架: FastAPI
   • 前端: HTML/CSS/JavaScript
   • 数据处理: pandas, numpy

🔗 API文档:
   启动API服务后访问: http://localhost:8000/docs

📄 许可证: MIT License
    """)

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='AI文本分类系统启动脚本')
    parser.add_argument('command', choices=[
        'api', 'train', 'evaluate', 'preprocess', 'features', 
        'inference', 'check', 'info', 'all'
    ], help='要执行的命令')
    
    args = parser.parse_args()
    
    # 执行对应命令
    if args.command == 'api':
        run_api()
    elif args.command == 'train':
        run_training()
    elif args.command == 'evaluate':
        run_evaluation()
    elif args.command == 'preprocess':
        run_preprocessing()
    elif args.command == 'features':
        run_feature_engineering()
    elif args.command == 'inference':
        run_inference()
    elif args.command == 'check':
        check_dependencies()
    elif args.command == 'info':
        show_project_info()
    elif args.command == 'all':
        # 运行完整演示流程
        print("🎬 运行完整演示流程...")
        run_preprocessing()
        print("\n" + "="*50)
        run_feature_engineering()
        print("\n" + "="*50)
        run_training()
        print("\n" + "="*50)
        run_evaluation()
        print("\n" + "="*50)
        run_inference()
        print("\n🎉 完整演示流程完成!")

if __name__ == "__main__":
    # 如果没有参数，显示帮助信息
    if len(sys.argv) == 1:
        print("使用方法: python run.py <command>")
        print("可用命令: api, train, evaluate, preprocess, features, inference, check, info, all")
        print("\n示例:")
        print("  python run.py api        # 启动API服务")
        print("  python run.py train      # 训练模型")
        print("  python run.py all        # 运行完整演示")
        sys.exit(1)
    
    main()