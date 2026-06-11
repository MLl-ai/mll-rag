"""
模型评估模块
评估模型性能，包括多种评估指标、可视化、交叉验证等
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve
)
from sklearn.model_selection import cross_val_score, learning_curve
import joblib

from config.config import METRICS_CONFIG, DATA_PATHS

class ModelEvaluator:
    """
    模型评估器
    提供全面的模型性能评估功能
    """
    
    def __init__(self):
        """
        初始化模型评估器
        """
        self.results = {}
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_proba: np.ndarray = None) -> Dict:
        """
        计算分类指标
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率
            
        返回:
            指标字典
        """
        metrics = {}
        
        # 基础分类指标
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['f1'] = f1_score(y_true, y_pred, average='weighted')
        
        # 如果提供了概率，计算AUC
        if y_proba is not None:
            try:
                # 对于多分类，计算每个类别的AUC并取平均
                fpr = {}
                tpr = {}
                roc_auc = {}
                
                n_classes = y_proba.shape[1]
                for i in range(n_classes):
                    fpr[i], tpr[i], _ = roc_curve((y_true == i).astype(int), y_proba[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                
                metrics['auc'] = np.mean(list(roc_auc.values()))
            except:
                metrics['auc'] = 0.0
        
        return metrics
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                     labels: List[str] = None) -> str:
        """
        生成详细分类报告
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            labels: 标签名称
            
        返回:
            分类报告字符串
        """
        return classification_report(y_true, y_pred, target_names=labels)
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            labels: List[str], title: str = 'Confusion Matrix'):
        """
        绘制混淆矩阵
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            labels: 标签名称
            title: 图表标题
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # 保存图片
        output_path = DATA_PATHS['models'] / 'confusion_matrix.png'
        plt.savefig(output_path)
        plt.show()
        
        print(f"混淆矩阵已保存到: {output_path}")
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray, 
                      labels: List[str]):
        """
        绘制ROC曲线
        
        参数:
            y_true: 真实标签
            y_proba: 预测概率
            labels: 标签名称
        """
        n_classes = y_proba.shape[1]
        
        plt.figure(figsize=(8, 6))
        
        # 计算每个类别的ROC曲线
        fpr = {}
        tpr = {}
        roc_auc = {}
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve((y_true == i).astype(int), y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # 绘制每个类别的ROC曲线
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
        for i, color in zip(range(n_classes), colors):
            if i < len(labels):
                plt.plot(fpr[i], tpr[i], color=color, lw=2,
                        label=f'{labels[i]} (AUC = {roc_auc[i]:.2f})')
        
        # 绘制对角线
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        
        # 保存图片
        output_path = DATA_PATHS['models'] / 'roc_curve.png'
        plt.savefig(output_path)
        plt.show()
        
        print(f"ROC曲线已保存到: {output_path}")
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray, 
                                  labels: List[str]):
        """
        绘制精确率-召回率曲线
        
        参数:
            y_true: 真实标签
            y_proba: 预测概率
            labels: 标签名称
        """
        n_classes = y_proba.shape[1]
        
        plt.figure(figsize=(8, 6))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
        for i, color in zip(range(n_classes), colors):
            if i < len(labels):
                precision, recall, _ = precision_recall_curve(
                    (y_true == i).astype(int), y_proba[:, i]
                )
                plt.plot(recall, precision, color=color, lw=2,
                        label=f'{labels[i]}')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True)
        
        # 保存图片
        output_path = DATA_PATHS['models'] / 'precision_recall_curve.png'
        plt.savefig(output_path)
        plt.show()
        
        print(f"精确率-召回率曲线已保存到: {output_path}")
    
    def cross_validate_model(self, model, X: np.ndarray, y: np.ndarray, 
                           cv: int = 5) -> Dict:
        """
        交叉验证模型
        
        参数:
            model: 模型实例
            X: 特征矩阵
            y: 标签向量
            cv: 交叉验证折数
            
        返回:
            交叉验证结果
        """
        scoring_metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        cv_results = {}
        
        for metric in scoring_metrics:
            scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
            cv_results[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores.tolist()
            }
        
        return cv_results
    
    def plot_learning_curve(self, model, X: np.ndarray, y: np.ndarray, 
                          cv: int = 5, train_sizes: np.ndarray = None):
        """
        绘制学习曲线
        
        参数:
            model: 模型实例
            X: 特征矩阵
            y: 标签向量
            cv: 交叉验证折数
            train_sizes: 训练集大小数组
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        train_sizes_abs, train_scores, test_scores = learning_curve(
            model, X, y, cv=cv, train_sizes=train_sizes, scoring='accuracy'
        )
        
        plt.figure(figsize=(8, 6))
        
        # 计算均值和标准差
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)
        test_scores_std = np.std(test_scores, axis=1)
        
        # 绘制学习曲线
        plt.fill_between(train_sizes_abs, train_scores_mean - train_scores_std,
                        train_scores_mean + train_scores_std, alpha=0.1, color="r")
        plt.fill_between(train_sizes_abs, test_scores_mean - test_scores_std,
                        test_scores_mean + test_scores_std, alpha=0.1, color="g")
        plt.plot(train_sizes_abs, train_scores_mean, 'o-', color="r", 
                label="Training score")
        plt.plot(train_sizes_abs, test_scores_mean, 'o-', color="g", 
                label="Cross-validation score")
        
        plt.xlabel("Training examples")
        plt.ylabel("Score")
        plt.title("Learning Curve")
        plt.legend(loc="best")
        plt.grid(True)
        
        # 保存图片
        output_path = DATA_PATHS['models'] / 'learning_curve.png'
        plt.savefig(output_path)
        plt.show()
        
        print(f"学习曲线已保存到: {output_path}")
    
    def save_evaluation_results(self, results: Dict, filename: str = 'evaluation_results.json'):
        """
        保存评估结果
        
        参数:
            results: 评估结果字典
            filename: 保存文件名
        """
        import json
        
        output_path = DATA_PATHS['models'] / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"评估结果已保存到: {output_path}")

def demo_model_evaluation():
    """
    演示模型评估功能
    """
    print("=== 模型评估演示 ===")
    
    # 创建示例数据
    np.random.seed(42)
    
    # 生成模拟数据
    n_samples = 100
    n_features = 20
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features)
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    y_proba = np.random.rand(n_samples, n_classes)
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
    
    labels = ['Class A', 'Class B', 'Class C']
    
    # 初始化评估器
    evaluator = ModelEvaluator()
    
    # 1. 计算指标
    print("\n1. 计算评估指标:")
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_proba)
    print(f"评估指标: {metrics}")
    
    # 2. 生成分类报告
    print("\n2. 分类报告:")
    report = evaluator.generate_classification_report(y_true, y_pred, labels)
    print(report)
    
    # 3. 绘制混淆矩阵
    print("\n3. 绘制混淆矩阵:")
    evaluator.plot_confusion_matrix(y_true, y_pred, labels)
    
    # 4. 绘制ROC曲线
    print("\n4. 绘制ROC曲线:")
    evaluator.plot_roc_curve(y_true, y_proba, labels)
    
    # 5. 绘制精确率-召回率曲线
    print("\n5. 绘制精确率-召回率曲线:")
    evaluator.plot_precision_recall_curve(y_true, y_proba, labels)
    
    # 6. 交叉验证演示
    print("\n6. 交叉验证演示:")
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    cv_results = evaluator.cross_validate_model(model, X, y_true, cv=3)
    print(f"交叉验证结果: {cv_results}")
    
    # 7. 绘制学习曲线
    print("\n7. 绘制学习曲线:")
    evaluator.plot_learning_curve(model, X, y_true, cv=3)
    
    # 8. 保存评估结果
    all_results = {
        'metrics': metrics,
        'classification_report': report,
        'cross_validation': cv_results
    }
    evaluator.save_evaluation_results(all_results)
    
    print("\n模型评估演示完成!")

if __name__ == "__main__":
    # 直接运行此文件时执行演示
    demo_model_evaluation()