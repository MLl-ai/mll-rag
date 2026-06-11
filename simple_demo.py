#!/usr/bin/env python3
"""
AI文本分类系统 - 简化演示版本
只需要基础Python库，立即可运行
"""

# 导入基础库（这些通常都是自带的）
import re
import math
import random
from collections import Counter, defaultdict
import json

class SimpleTextClassifier:
    """
    简化的文本分类器
    使用基础的词频统计进行分类
    """
    
    def __init__(self):
        """
        初始化分类器
        """
        self.word_counts = {}  # 存储每个类别的词频
        self.class_counts = {}  # 存储每个类别的文档数量
        self.total_docs = 0    # 总文档数量
        self.vocabulary = set() # 词汇表
        
    def clean_text(self, text):
        """
        清洗文本：移除标点、转小写、分词
        
        参数:
            text: 原始文本
            
        返回:
            清洗后的词列表
        """
        # 转小写
        text = text.lower()
        
        # 移除标点（简单的正则表达式）
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # 移除数字
        text = re.sub(r'\d+', ' ', text)
        
        # 分词并过滤空词
        words = text.split()
        
        # 过滤停用词（简单的中文停用词）
        stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '他', '来', '下', '时候'}
        
        return [word for word in words if len(word) > 1 and word not in stopwords]
    
    def train(self, texts, labels):
        """
        训练分类器
        
        参数:
            texts: 文本列表
            labels: 对应的标签列表
        """
        print(f"🤖 开始训练分类器，训练样本数量: {len(texts)}")
        
        # 初始化统计
        for label in set(labels):
            self.word_counts[label] = defaultdict(int)
            self.class_counts[label] = 0
        
        # 训练过程
        for text, label in zip(texts, labels):
            words = self.clean_text(text)
            
            # 更新类别文档计数
            self.class_counts[label] += 1
            self.total_docs += 1
            
            # 更新词频统计
            for word in words:
                self.word_counts[label][word] += 1
                self.vocabulary.add(word)
        
        print(f"✅ 训练完成！")
        print(f"   - 词汇表大小: {len(self.vocabulary)}")
        print(f"   - 类别数量: {len(self.class_counts)}")
        for label, count in self.class_counts.items():
            print(f"   - {label}: {count} 个文档")
    
    def predict(self, text):
        """
        预测单个文本的类别
        
        参数:
            text: 待预测文本
            
        返回:
            预测结果字典，包含类别和置信度
        """
        words = self.clean_text(text)
        
        if not words:
            return {"predicted_label": "未知", "confidence": 0.0}
        
        # 使用朴素贝叶斯进行预测
        best_label = None
        best_log_prob = float('-inf')
        
        for label in self.class_counts:
            # 先验概率
            prior = math.log(self.class_counts[label] / self.total_docs)
            
            # 似然概率（避免数值下溢使用对数）
            log_likelihood = prior
            total_words_in_class = sum(self.word_counts[label].values())
            
            for word in words:
                # 拉普拉斯平滑
                word_count = self.word_counts[label].get(word, 0) + 1
                total_count = total_words_in_class + len(self.vocabulary)
                word_prob = word_count / total_count
                
                log_likelihood += math.log(word_prob)
            
            # 比较并选择最佳类别
            if log_likelihood > best_log_prob:
                best_log_prob = log_likelihood
                best_label = label
        
        # 计算置信度（简单的归一化）
        confidence = min(0.95, max(0.5, best_log_prob / (best_log_prob - abs(best_log_prob) * 0.1)))
        
        return {
            "predicted_label": best_label,
            "confidence": round(confidence, 3),
            "processed_text": " ".join(words)
        }
    
    def predict_batch(self, texts):
        """
        批量预测
        
        参数:
            texts: 文本列表
            
        返回:
            预测结果列表
        """
        results = []
        for text in texts:
            result = self.predict(text)
            result["original_text"] = text
            results.append(result)
        return results
    
    def get_statistics(self):
        """
        获取分类器统计信息
        
        返回:
            统计信息字典
        """
        return {
            "total_documents": self.total_docs,
            "vocabulary_size": len(self.vocabulary),
            "classes": list(self.class_counts.keys()),
            "class_distribution": dict(self.class_counts)
        }

def create_sample_data():
    """
    创建示例数据
    
    返回:
        (texts, labels) 文本和标签元组
    """
    # 示例文本数据 - 涵盖多个类别
    texts = [
        # 积极情感
        "今天天气真好，适合出去散步",
        "这个电影太精彩了，推荐大家去看",
        "学习新技能让我感到很充实",
        "和朋友聊天总是很开心",
        
        # 消极情感
        "今天上班路上堵车，迟到了",
        "这个产品质量太差，很失望",
        "考试没考好，心情很糟糕",
        "网络连接有问题，影响工作",
        
        # 科技类别
        "苹果公司发布了最新的iPhone手机",
        "人工智能技术在医疗领域应用广泛",
        "5G网络将改变我们的生活方式",
        "区块链技术在金融行业有重要应用",
        
        # 体育类别
        "中国队在奥运会上获得了金牌",
        "足球比赛非常激烈，最后时刻绝杀",
        "篮球运动员的体能训练很重要",
        "马拉松比赛考验选手的耐力和意志",
        
        # 娱乐类别
        "这部电影的演员表演很出色",
        "音乐节的气氛非常热烈",
        "综艺节目很搞笑，适合放松",
        "电视剧的剧情发展很吸引人",
        
        # 教育类别
        "在线学习平台提供了丰富的课程",
        "老师的教学方法很有效",
        "学生的创新能力需要培养",
        "教育公平是社会发展的基础"
    ]
    
    labels = [
        "积极", "积极", "积极", "积极",
        "消极", "消极", "消极", "消极", 
        "科技", "科技", "科技", "科技",
        "体育", "体育", "体育", "体育",
        "娱乐", "娱乐", "娱乐", "娱乐",
        "教育", "教育", "教育", "教育"
    ]
    
    return texts, labels

def demo_classification():
    """
    演示文本分类功能
    """
    print("🤖 AI文本分类系统 - 简化演示版本")
    print("=" * 50)
    
    # 1. 创建示例数据
    print("\n📊 1. 准备训练数据...")
    texts, labels = create_sample_data()
    print(f"   - 训练样本: {len(texts)} 个")
    print(f"   - 类别: {set(labels)}")
    
    # 2. 训练分类器
    print("\n🎯 2. 训练分类器...")
    classifier = SimpleTextClassifier()
    classifier.train(texts, labels)
    
    # 3. 显示统计信息
    print("\n📈 3. 分类器统计信息:")
    stats = classifier.get_statistics()
    for key, value in stats.items():
        print(f"   - {key}: {value}")
    
    # 4. 单文本预测演示
    print("\n🔮 4. 单文本预测演示:")
    test_texts = [
        "今天心情很好，阳光明媚",
        "电脑配置不错，运行流畅",
        "球队表现很好，赢了比赛",
        "这节课很有收获"
    ]
    
    for text in test_texts:
        result = classifier.predict(text)
        print(f"   原文: {text}")
        print(f"   预测: {result['predicted_label']} (置信度: {result['confidence']})")
        print(f"   处理后: {result['processed_text']}")
        print()
    
    # 5. 批量预测演示
    print("\n📋 5. 批量预测演示:")
    batch_texts = [
        "这个游戏很有趣",
        "股价上涨了",
        "餐厅服务很好",
        "论文发表成功"
    ]
    
    batch_results = classifier.predict_batch(batch_texts)
    for i, result in enumerate(batch_results):
        print(f"   {i+1}. {result['original_text']}")
        print(f"      -> {result['predicted_label']} ({result['confidence']})")
    
    # 6. 交互式预测
    print("\n💬 6. 交互式预测 (输入 'quit' 退出):")
    while True:
        try:
            user_input = input("   请输入要分类的文本: ").strip()
            if user_input.lower() in ['quit', '退出', 'q']:
                break
            if not user_input:
                continue
            
            result = classifier.predict(user_input)
            print(f"   🎯 预测结果: {result['predicted_label']} (置信度: {result['confidence']})")
            print()
            
        except KeyboardInterrupt:
            break
    
    print("\n🎉 演示完成！")
    print("\n💡 技术说明:")
    print("   - 使用朴素贝叶斯算法")
    print("   - 基于词频统计的特征提取")
    print("   - 拉普拉斯平滑处理未登录词")
    print("   - 对数概率避免数值下溢")

def save_model(classifier, filename="simple_classifier.json"):
    """
    保存模型到文件
    
    参数:
        classifier: 训练好的分类器
        filename: 保存文件名
    """
    # 将数据转换为可序列化的格式
    model_data = {
        'word_counts': {label: dict(counts) for label, counts in classifier.word_counts.items()},
        'class_counts': classifier.class_counts,
        'total_docs': classifier.total_docs,
        'vocabulary': list(classifier.vocabulary)
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 模型已保存到: {filename}")

if __name__ == "__main__":
    """主函数"""
    # 运行演示
    demo_classification()
    
    # 保存训练好的模型
    print("\n💾 保存模型...")
    texts, labels = create_sample_data()
    classifier = SimpleTextClassifier()
    classifier.train(texts, labels)
    save_model(classifier)