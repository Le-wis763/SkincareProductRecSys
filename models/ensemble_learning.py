#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
集成学习方法实现
目标：通过多种集成学习算法提高化妆品推荐系统的分类准确率
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class EnsembleLearningModel:
    """集成学习模型类，实现多种集成算法的训练和评估"""
    
    def __init__(self, data_path, random_state=42):
        """初始化集成学习模型
        
        Args:
            data_path: 数据文件路径
            random_state: 随机种子
        """
        self.data_path = data_path
        self.random_state = random_state
        self.df = None
        self.X = None
        self.y = None
        self.models = {}
        self.results = {}
        self.label_encoder = LabelEncoder()
        
    def load_and_preprocess_data(self):
        """加载和预处理数据，与之前的评估器保持一致"""
        print(f"正在加载数据: {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        print(f"数据集形状: {self.df.shape}")
        print(f"数据集列名: {list(self.df.columns)}")
        
        # 数据清洗
        self.df = self.df.dropna(subset=['Brand', 'Price', 'Rank'])
        print(f"清洗后数据集形状: {self.df.shape}")
        
        # 特征工程
        self._feature_engineering()
        
        # 准备特征和目标变量
        self._prepare_features()
        
        print(f"特征矩阵形状: {self.X.shape}")
        print(f"目标变量类别数: {len(np.unique(self.y))}")
        print(f"特征列表: {list(self.X.columns)}")
    
    def _feature_engineering(self):
        """特征工程，与之前的评估器保持一致"""
        # 价格特征处理
        if 'Price' in self.df.columns:
            self.df['price'] = pd.to_numeric(self.df['Price'], errors='coerce')
            self.df['price_normalized'] = (self.df['price'] - self.df['price'].mean()) / self.df['price'].std()
        
        # 评分特征处理
        if 'Rank' in self.df.columns:
            self.df['rank'] = pd.to_numeric(self.df['Rank'], errors='coerce')
            
        # 成分特征处理
        if 'Ingredients' in self.df.columns:
            self.df['ingredients'] = self.df['Ingredients'].fillna('')
            self.df['ingredient_count'] = self.df['ingredients'].apply(lambda x: len(x.split(',')) if pd.notna(x) else 0)
            # 是否含有蛋白质
            self.df['has_protein'] = self.df['ingredients'].str.contains('protein|肽|amino', case=False, regex=True).astype(int)
        
        # 品牌编码
        if 'Brand' in self.df.columns:
            self.df['brand_encoded'] = self.label_encoder.fit_transform(self.df['Brand'])
    
    def _prepare_features(self):
        """准备特征和目标变量"""
        # 特征选择
        features = []
        
        # 基本特征
        if 'price' in self.df.columns:
            features.append('price')
        if 'price_normalized' in self.df.columns:
            features.append('price_normalized')
        if 'rank' in self.df.columns:
            features.append('rank')
        if 'ingredient_count' in self.df.columns:
            features.append('ingredient_count')
        if 'has_protein' in self.df.columns:
            features.append('has_protein')
        if 'brand_encoded' in self.df.columns:
            features.append('brand_encoded')
        
        # 皮肤类型特征
        skin_types = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
        for skin_type in skin_types:
            if skin_type in self.df.columns:
                features.append(skin_type)
        
        # 准备特征矩阵
        self.X = self.df[features].copy()
        
        # 处理缺失值
        self.X = self.X.fillna(0)
        
        # 目标变量处理
        if 'Label' in self.df.columns:
            self.y = self.df['Label'].values
        elif 'label' in self.df.columns:
            self.y = self.df['label'].values
        else:
            # 如果没有标签，使用品牌作为目标变量
            print("警告: 未找到Label列，使用Brand作为目标变量")
            self.y = self.df['Brand'].values
            
        # 确保目标变量是数值型
        if not np.issubdtype(self.y.dtype, np.number):
            self.y = self.label_encoder.fit_transform(self.y)
    
    def build_models(self):
        """构建多种集成学习模型"""
        print("构建集成学习模型...")
        
        # 随机森林
        self.models['RandomForest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            class_weight='balanced'
        )
        
        # AdaBoost
        self.models['AdaBoost'] = AdaBoostClassifier(
            n_estimators=100,
            random_state=self.random_state
        )
        
        # 梯度提升树
        self.models['GradientBoosting'] = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=self.random_state
        )
        
        print(f"已构建 {len(self.models)} 个集成模型")
    
    def evaluate_models(self, cv=5):
        """使用交叉验证评估所有模型
        
        Args:
            cv: 交叉验证折数
        """
        print(f"使用 {cv}-折交叉验证评估模型...")
        
        # 定义评估指标
        scoring = {
            'accuracy': make_scorer(accuracy_score),
            'precision': make_scorer(precision_score, average='macro'),
            'recall': make_scorer(recall_score, average='macro'),
            'f1': make_scorer(f1_score, average='macro')
        }
        
        # 进行交叉验证
        for model_name, model in self.models.items():
            print(f"评估模型: {model_name}")
            
            # 交叉验证
            cv_results = cross_validate(
                model,
                self.X,
                self.y,
                cv=KFold(n_splits=cv, shuffle=True, random_state=self.random_state),
                scoring=scoring,
                return_train_score=True
            )
            
            # 保存结果
            self.results[model_name] = {
                'train_accuracy': np.mean(cv_results['train_accuracy']),
                'train_precision': np.mean(cv_results['train_precision']),
                'train_recall': np.mean(cv_results['train_recall']),
                'train_f1': np.mean(cv_results['train_f1']),
                'test_accuracy': np.mean(cv_results['test_accuracy']),
                'test_precision': np.mean(cv_results['test_precision']),
                'test_recall': np.mean(cv_results['test_recall']),
                'test_f1': np.mean(cv_results['test_f1']),
                'cv_std_accuracy': np.std(cv_results['test_accuracy']),
                'cv_std_f1': np.std(cv_results['test_f1'])
            }
            
            # 打印结果
            print(f"  {model_name} 测试准确率: {self.results[model_name]['test_accuracy']:.4f} ± {self.results[model_name]['cv_std_accuracy']:.4f}")
            print(f"  {model_name} 测试F1分数: {self.results[model_name]['test_f1']:.4f} ± {self.results[model_name]['cv_std_f1']:.4f}")
    
    def compare_models(self):
        """比较所有模型的性能"""
        if not self.results:
            print("请先评估模型")
            return
        
        print("\n模型性能比较:")
        print("-" * 70)
        print(f"{'模型':<20} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10}")
        print("-" * 70)
        
        # 按F1分数排序
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1]['test_f1'],
            reverse=True
        )
        
        for model_name, metrics in sorted_results:
            print(f"{model_name:<20} {metrics['test_accuracy']:.4f}    {metrics['test_precision']:.4f}    {metrics['test_recall']:.4f}    {metrics['test_f1']:.4f}")
        
        print("-" * 70)
        
        # 找出最佳模型
        best_model = sorted_results[0][0]
        best_metrics = sorted_results[0][1]
        print(f"最佳模型: {best_model}")
        print(f"最佳F1分数: {best_metrics['test_f1']:.4f} ± {best_metrics['cv_std_f1']:.4f}")
        
        return best_model, best_metrics
    
    def visualize_results(self):
        """可视化模型性能比较"""
        if not self.results:
            print("请先评估模型")
            return
        
        print("\n生成性能可视化...")
        
        # 准备数据
        model_names = list(self.results.keys())
        accuracy = [self.results[model]['test_accuracy'] for model in model_names]
        precision = [self.results[model]['test_precision'] for model in model_names]
        recall = [self.results[model]['test_recall'] for model in model_names]
        f1 = [self.results[model]['test_f1'] for model in model_names]
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('集成学习模型性能比较', fontsize=16)
        
        # 准确率条形图
        axes[0, 0].bar(model_names, accuracy, color='skyblue')
        axes[0, 0].set_title('准确率比较')
        axes[0, 0].set_ylim(0, 1)
        for i, v in enumerate(accuracy):
            axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        # 精确率条形图
        axes[0, 1].bar(model_names, precision, color='lightgreen')
        axes[0, 1].set_title('精确率比较')
        axes[0, 1].set_ylim(0, 1)
        for i, v in enumerate(precision):
            axes[0, 1].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        # 召回率条形图
        axes[1, 0].bar(model_names, recall, color='salmon')
        axes[1, 0].set_title('召回率比较')
        axes[1, 0].set_ylim(0, 1)
        for i, v in enumerate(recall):
            axes[1, 0].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        # F1分数条形图
        axes[1, 1].bar(model_names, f1, color='gold')
        axes[1, 1].set_title('F1分数比较')
        axes[1, 1].set_ylim(0, 1)
        for i, v in enumerate(f1):
            axes[1, 1].text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        # 保存图表
        output_path = 'ensemble_models_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"性能比较图表已保存至: {output_path}")
        
        # 显示图表
        plt.close()
    
    def save_results(self):
        """保存评估结果到文件"""
        if not self.results:
            print("请先评估模型")
            return
        
        # 准备保存的数据
        save_data = {
            'models': {}
        }
        
        # 保存每个模型的参数和结果
        for model_name, model in self.models.items():
            try:
                # 保存模型参数
                params = model.get_params()
                # 过滤不可序列化的参数
                serializable_params = {}
                for key, value in params.items():
                    try:
                        json.dumps(value)
                        serializable_params[key] = value
                    except (TypeError, OverflowError):
                        serializable_params[key] = str(value)
                
                save_data['models'][model_name] = {
                    'params': serializable_params,
                    'metrics': self.results[model_name]
                }
            except Exception as e:
                print(f"保存模型 {model_name} 参数时出错: {e}")
                save_data['models'][model_name] = {
                    'metrics': self.results[model_name]
                }
        
        # 保存到文件
        output_file = 'ensemble_learning_results.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        print(f"评估结果已保存至: {output_file}")
        return output_file

    def run_ensemble_learning(self, cv=5):
        """运行完整的集成学习流程
        
        Args:
            cv: 交叉验证折数
        """
        print("===== 开始集成学习流程 =====")
        
        # 加载和预处理数据
        self.load_and_preprocess_data()
        
        # 构建模型
        self.build_models()
        
        # 评估模型
        self.evaluate_models(cv=cv)
        
        # 比较模型
        best_model, best_metrics = self.compare_models()
        
        # 可视化结果
        self.visualize_results()
        
        # 保存结果
        results_file = self.save_results()
        
        print("\n===== 集成学习流程完成 =====")
        print(f"最佳模型: {best_model}")
        print(f"最佳F1分数: {best_metrics['test_f1']:.4f} ± {best_metrics['cv_std_f1']:.4f}")
        
        return best_model, best_metrics, results_file


def main():
    """主函数"""
    # 数据文件路径
    data_path = '../data/cosmatics dataset.csv'
    
    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在: {data_path}")
        # 尝试使用绝对路径
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/cosmatics dataset.csv')
        if not os.path.exists(data_path):
            print(f"错误: 绝对路径下数据文件也不存在: {data_path}")
            return
    
    print(f"使用数据文件: {data_path}")
    
    # 创建集成学习模型实例
    ensemble_model = EnsembleLearningModel(data_path)
    
    # 运行集成学习流程
    best_model, best_metrics, results_file = ensemble_model.run_ensemble_learning(cv=5)
    
    print(f"集成学习结果已保存至: {results_file}")


if __name__ == "__main__":
    main()