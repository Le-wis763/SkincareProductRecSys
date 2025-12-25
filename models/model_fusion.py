#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型融合和投票机制模块
目标：通过集成多个基分类器，提高化妆品推荐系统的分类性能和稳定性
"""

import os
import json
import random
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.utils import resample
from sklearn.base import BaseEstimator, ClassifierMixin
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class EnsembleVotingClassifier(BaseEstimator, ClassifierMixin):
    """
    自定义集成投票分类器，支持硬投票、软投票和加权投票
    """
    def __init__(self, estimators, voting='hard', weights=None, random_state=42):
        """
        初始化集成投票分类器
        
        Args:
            estimators: 基分类器列表
            voting: 投票方式，支持'hard', 'soft', 'weighted'
            weights: 权重列表，None表示等权重
            random_state: 随机种子
        """
        self.estimators = estimators
        self.voting = voting
        self.weights = weights
        self.random_state = random_state
        self.le = None
        self.n_classes_ = None
    
    def fit(self, X, y):
        """
        训练集成分类器
        
        Args:
            X: 特征矩阵
            y: 目标变量
        """
        # 标签编码
        if y.dtype == object:
            self.le = LabelEncoder()
            y = self.le.fit_transform(y)
        
        self.n_classes_ = len(np.unique(y))
        
        # 训练每个基分类器
        self.fitted_estimators_ = []
        for name, estimator in self.estimators:
            # 检查估计器是否支持random_state参数
            if hasattr(estimator, 'random_state'):
                # 如果支持random_state参数，则设置它
                est = estimator.set_params(random_state=self.random_state)
            else:
                # 如果不支持random_state参数，则直接使用原始估计器
                est = estimator
            
            est.fit(X, y)
            self.fitted_estimators_.append((name, est))
        
        # 计算权重（如果使用自动权重）
        if self.weights is None and self.voting == 'weighted':
            self.weights = self._calculate_weights(X, y)
        
        return self
    
    def _calculate_weights(self, X, y):
        """
        根据每个模型的性能自动计算权重
        """
        weights = []
        for name, estimator in self.fitted_estimators_:
            y_pred = estimator.predict(X)
            # 使用准确率作为权重基础
            weight = accuracy_score(y, y_pred)
            weights.append(weight)
        
        # 归一化权重
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        
        return weights
    
    def predict(self, X):
        """
        预测类别
        """
        if self.voting == 'hard':
            predictions = self._hard_voting([est.predict(X) for _, est in self.fitted_estimators_])
        else:
            probabilities = self.predict_proba(X)
            predictions = np.argmax(probabilities, axis=1)
        
        # 如果使用了标签编码器，转回原始标签
        if self.le is not None:
            predictions = self.le.inverse_transform(predictions)
        
        return predictions
    
    def predict_proba(self, X):
        """
        预测概率
        """
        probabilities = [est.predict_proba(X) for _, est in self.fitted_estimators_]
        
        if self.voting == 'soft':
            return self._soft_voting(probabilities)
        elif self.voting == 'weighted':
            return self._weighted_voting(probabilities)
        else:
            # 对于硬投票，返回多数投票的概率
            hard_predictions = self._hard_voting([np.argmax(prob, axis=1) for prob in probabilities])
            result = np.zeros((X.shape[0], self.n_classes_))
            for i, pred in enumerate(hard_predictions):
                result[i, pred] = 1
            return result
    
    def _hard_voting(self, predictions):
        """
        硬投票实现
        """
        result = []
        for i in range(len(predictions[0])):
            # 获取每个样本的所有预测
            votes = [pred[i] for pred in predictions]
            # 统计每个类别的投票数
            vote_counts = Counter(votes)
            # 选择得票最多的类别
            # 如果有平局，选择索引较小的类别
            max_count = max(vote_counts.values())
            candidates = [cls for cls, count in vote_counts.items() if count == max_count]
            result.append(min(candidates))
        
        return np.array(result)
    
    def _soft_voting(self, probabilities):
        """
        软投票实现
        """
        # 平均所有模型的概率
        avg_proba = np.mean(probabilities, axis=0)
        return avg_proba
    
    def _weighted_voting(self, probabilities):
        """
        加权投票实现
        """
        # 确保权重存在
        if self.weights is None:
            self.weights = [1.0 / len(probabilities)] * len(probabilities)
        
        # 加权平均概率
        weighted_proba = np.zeros_like(probabilities[0])
        for i, prob in enumerate(probabilities):
            weighted_proba += prob * self.weights[i]
        
        return weighted_proba

class StackingClassifier(BaseEstimator, ClassifierMixin):
    """
    自定义Stacking分类器
    """
    def __init__(self, base_estimators, meta_estimator, cv=5, random_state=42):
        """
        初始化Stacking分类器
        
        Args:
            base_estimators: 基分类器列表
            meta_estimator: 元分类器
            cv: 交叉验证折数
            random_state: 随机种子
        """
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.cv = cv
        self.random_state = random_state
        self.le = None
    
    def fit(self, X, y):
        """
        训练Stacking分类器
        """
        # 标签编码
        if y.dtype == object:
            self.le = LabelEncoder()
            y = self.le.fit_transform(y)
        
        # 保存类别数
        self.n_classes_ = len(np.unique(y))
        
        # 创建K折交叉验证
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        # 存储元特征
        meta_features = np.zeros((X.shape[0], len(self.base_estimators) * self.n_classes_))
        
        # 训练基分类器并生成元特征
        self.fitted_base_estimators_ = []
        
        for estimator_idx, (name, estimator) in enumerate(self.base_estimators):
            # 检查估计器是否支持random_state参数
            try:
                # 尝试设置random_state参数
                est = estimator.set_params(random_state=self.random_state)
            except ValueError:
                # 如果不支持random_state参数，则直接使用原始估计器
                est = estimator
            
            for train_idx, val_idx in kf.split(X):
                # 在训练折上训练基分类器
                est.fit(X[train_idx], y[train_idx])
                # 在验证折上预测概率，作为元特征
                proba = est.predict_proba(X[val_idx])
                start_col = estimator_idx * self.n_classes_
                end_col = start_col + self.n_classes_
                meta_features[val_idx, start_col:end_col] = proba
            
            # 在整个数据集上训练基分类器
            est.fit(X, y)
            self.fitted_base_estimators_.append((name, est))
        
        # 训练元分类器
        try:
            self.fitted_meta_estimator_ = self.meta_estimator.set_params(random_state=self.random_state)
        except ValueError:
            self.fitted_meta_estimator_ = self.meta_estimator
        self.fitted_meta_estimator_.fit(meta_features, y)
        
        return self
    
    def predict_proba(self, X):
        """
        预测概率
        """
        # 生成元特征
        meta_features = np.zeros((X.shape[0], len(self.fitted_base_estimators_) * self.n_classes_))
        
        for estimator_idx, (name, estimator) in enumerate(self.fitted_base_estimators_):
            proba = estimator.predict_proba(X)
            start_col = estimator_idx * self.n_classes_
            end_col = start_col + self.n_classes_
            meta_features[:, start_col:end_col] = proba
        
        # 使用元分类器预测
        return self.fitted_meta_estimator_.predict_proba(meta_features)
    
    def predict(self, X):
        """
        预测类别
        """
        proba = self.predict_proba(X)
        predictions = np.argmax(proba, axis=1)
        
        # 如果使用了标签编码器，转回原始标签
        if self.le is not None:
            predictions = self.le.inverse_transform(predictions)
        
        return predictions

class BlendingClassifier(BaseEstimator, ClassifierMixin):
    """
    自定义Blending分类器
    """
    def __init__(self, base_estimators, meta_estimator, val_size=0.2, random_state=42):
        """
        初始化Blending分类器
        
        Args:
            base_estimators: 基分类器列表
            meta_estimator: 元分类器
            val_size: 验证集比例
            random_state: 随机种子
        """
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.val_size = val_size
        self.random_state = random_state
        self.le = None
    
    def fit(self, X, y):
        """
        训练Blending分类器
        """
        # 标签编码
        if y.dtype == object:
            self.le = LabelEncoder()
            y = self.le.fit_transform(y)
        
        # 保存类别数
        self.n_classes_ = len(np.unique(y))
        
        # 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.val_size, random_state=self.random_state
        )
        
        # 训练基分类器并生成元特征
        self.fitted_base_estimators_ = []
        meta_features = np.zeros((X_val.shape[0], len(self.base_estimators) * self.n_classes_))
        
        for estimator_idx, (name, estimator) in enumerate(self.base_estimators):
            # 检查估计器是否支持random_state参数
            try:
                # 尝试设置random_state参数
                est = estimator.set_params(random_state=self.random_state)
            except ValueError:
                # 如果不支持random_state参数，则直接使用原始估计器
                est = estimator
            # 在训练集上训练基分类器
            est.fit(X_train, y_train)
            self.fitted_base_estimators_.append((name, est))
            
            # 在验证集上预测概率，作为元特征
            proba = est.predict_proba(X_val)
            start_col = estimator_idx * self.n_classes_
            end_col = start_col + self.n_classes_
            meta_features[:, start_col:end_col] = proba
        
        # 训练元分类器
        try:
            self.fitted_meta_estimator_ = self.meta_estimator.set_params(random_state=self.random_state)
        except ValueError:
            self.fitted_meta_estimator_ = self.meta_estimator
        self.fitted_meta_estimator_.fit(meta_features, y_val)
        
        # 在整个数据集上重新训练基分类器
        for i, (name, estimator) in enumerate(self.base_estimators):
            # 检查估计器是否支持random_state参数
            try:
                # 尝试设置random_state参数
                est = estimator.set_params(random_state=self.random_state)
            except ValueError:
                # 如果不支持random_state参数，则直接使用原始估计器
                est = estimator
            est.fit(X, y)
            self.fitted_base_estimators_[i] = (name, est)
        
        return self
    
    def predict_proba(self, X):
        """
        预测概率
        """
        # 生成元特征
        meta_features = np.zeros((X.shape[0], len(self.fitted_base_estimators_) * self.n_classes_))
        
        for estimator_idx, (name, estimator) in enumerate(self.fitted_base_estimators_):
            proba = estimator.predict_proba(X)
            start_col = estimator_idx * self.n_classes_
            end_col = start_col + self.n_classes_
            meta_features[:, start_col:end_col] = proba
        
        # 使用元分类器预测
        return self.fitted_meta_estimator_.predict_proba(meta_features)
    
    def predict(self, X):
        """
        预测类别
        """
        proba = self.predict_proba(X)
        predictions = np.argmax(proba, axis=1)
        
        # 如果使用了标签编码器，转回原始标签
        if self.le is not None:
            predictions = self.le.inverse_transform(predictions)
        
        return predictions

# 修改ModelFusionSystem类，添加文件日志记录功能
class ModelFusionSystem:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.base_models = {}
        self.fusion_models = {}
        self.performance_results = {}
        self.log_file = 'model_fusion_log.txt'
        self._initialize_log_file()
    
    def _initialize_log_file(self):
        # 创建或清空日志文件
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write("===== 模型融合系统日志 =====\n")
    
    def _log(self, message):
        # 打印到控制台并写入日志文件
        print(message)
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(message + '\n')
    
    def load_data(self, features_path, target_path):
        try:
            self._log("加载数据: " + features_path)
            # 加载特征和目标变量
            self.X = pd.read_csv(features_path)
            self.y = np.load(target_path, allow_pickle=True)  # 添加allow_pickle=True以支持对象数组
            
            self._log(f"特征形状: {self.X.shape}")
            self._log(f"目标变量形状: {self.y.shape}")
            
            # 检查并处理目标变量的数据类型和维度
            if self.y.ndim > 1 and self.y.shape[1] == 1:
                self.y = self.y.ravel()
                self._log("目标变量已从二维数组转换为一维数组")
            
            return True
        except Exception as e:
            self._log(f"数据加载失败: {str(e)}")
            return False
    
    def split_data(self, test_size=0.2):
        try:
            self._log(f"划分数据，测试集比例: {test_size}")
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=self.random_state, stratify=self.y
            )
            self._log(f"训练集形状: {self.X_train.shape}")
            self._log(f"测试集形状: {self.X_test.shape}")
            return True
        except Exception as e:
            self._log(f"数据划分失败: {str(e)}")
            return False
    
    def build_base_models(self):
        try:
            self._log("构建基础模型...")
            
            # 初始化基础模型
            self.base_models = {
                'RandomForest': RandomForestClassifier(random_state=self.random_state),
                'GradientBoosting': GradientBoostingClassifier(random_state=self.random_state),
                'AdaBoost': AdaBoostClassifier(random_state=self.random_state),
                'LogisticRegression': LogisticRegression(random_state=self.random_state),
                'SVC': SVC(probability=True, random_state=self.random_state),
                'KNN': KNeighborsClassifier(),
                'GaussianNB': GaussianNB(),
                'LDA': LinearDiscriminantAnalysis()
            }
            
            self._log(f"已构建 {len(self.base_models)} 个基础模型")
            return self.base_models
        except Exception as e:
            self._log(f"基础模型构建失败: {str(e)}")
            return None
        
    def train_base_models(self):
        try:
            self._log("训练基础模型...")
            
            # 训练每个基础模型
            for name, model in self.base_models.items():
                self._log(f"训练模型: {name}")
                start_time = time.time()
                
                # 检查模型是否有random_state参数
                if hasattr(model, 'random_state'):
                    model.random_state = self.random_state
                
                model.fit(self.X_train, self.y_train)
                train_time = time.time() - start_time
                
                # 评估模型性能
                y_train_pred = model.predict(self.X_train)
                y_test_pred = model.predict(self.X_test)
                
                train_accuracy = accuracy_score(self.y_train, y_train_pred)
                test_accuracy = accuracy_score(self.y_test, y_test_pred)
                train_f1 = f1_score(self.y_train, y_train_pred, average='weighted')
                test_f1 = f1_score(self.y_test, y_test_pred, average='weighted')
                
                self._log(f"{name} - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")
                self._log(f"{name} - 训练F1分数: {train_f1:.4f}, 测试F1分数: {test_f1:.4f}")
                self._log(f"{name} - 训练时间: {train_time:.4f}秒")
                
                # 存储模型性能结果
                self.performance_results[name] = {
                    'train_accuracy': train_accuracy,
                    'test_accuracy': test_accuracy,
                    'train_f1': train_f1,
                    'test_f1': test_f1,
                    'train_time': train_time
                }
            
            return True
        except Exception as e:
            self._log(f"基础模型训练失败: {str(e)}")
            return False

# 修改build_fusion_models方法，使用_log替代print
    def build_fusion_models(self, trained_models=None):
        """
        构建多种融合模型
        
        参数:
            trained_models: 可选，已训练的基础模型字典。如果为None，则使用内部存储的模型
        
        返回:
            融合模型字典
        """
        try:
            fusion_models = {}
            # 使用传入的模型或内部存储的模型
            models_to_use = trained_models if trained_models is not None else self.base_models
            models_list = list(models_to_use.items())
            
            self._log(f"已构建 {len(models_list)} 个基础模型")
            
            # 构建投票模型
            fusion_models['HardVoting'] = EnsembleVotingClassifier(
                estimators=models_list, 
                voting='hard',
                random_state=self.random_state
            )
            
            fusion_models['SoftVoting'] = EnsembleVotingClassifier(
                estimators=models_list, 
                voting='soft',
                random_state=self.random_state
            )
            
            # 构建Stacking模型（修复cv参数）
            fusion_models['Stacking'] = StackingClassifier(
                base_estimators=models_list,
                meta_estimator=LogisticRegression(random_state=self.random_state),
                cv=3,  # 使用3折交叉验证，避免索引问题
                random_state=self.random_state
            )
            
            # 构建Blending模型
            fusion_models['Blending'] = BlendingClassifier(
                base_estimators=models_list,
                meta_estimator=LogisticRegression(random_state=self.random_state),
                val_size=0.2,
                random_state=self.random_state
            )
            
            # 保存到实例变量
            self.fusion_models = fusion_models
            return True
        except Exception as e:
            self._log(f"构建融合模型失败: {str(e)}")
            return False

# 修改train_fusion_models方法，添加日志记录
    def train_fusion_models(self):
        try:
            self._log("训练融合模型...")
            
            # 训练每个融合模型
            for name, model in self.fusion_models.items():
                self._log(f"训练模型: {name}")
                start_time = time.time()
                
                model.fit(self.X_train, self.y_train)
                train_time = time.time() - start_time
                
                # 评估模型性能
                y_train_pred = model.predict(self.X_train)
                y_test_pred = model.predict(self.X_test)
                
                train_accuracy = accuracy_score(self.y_train, y_train_pred)
                test_accuracy = accuracy_score(self.y_test, y_test_pred)
                train_f1 = f1_score(self.y_train, y_train_pred, average='weighted')
                test_f1 = f1_score(self.y_test, y_test_pred, average='weighted')
                
                self._log(f"{name} - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")
                self._log(f"{name} - 训练F1分数: {train_f1:.4f}, 测试F1分数: {test_f1:.4f}")
                self._log(f"{name} - 训练时间: {train_time:.4f}秒")
                
                # 存储模型性能结果
                self.performance_results[name] = {
                    'train_accuracy': train_accuracy,
                    'test_accuracy': test_accuracy,
                    'train_f1': train_f1,
                    'test_f1': test_f1,
                    'train_time': train_time
                }
            
            return True
        except Exception as e:
            self._log(f"融合模型训练失败: {str(e)}")
            return False

# 修改save_results方法，增强结果保存功能
    def save_results(self, output_dir='results'):
        try:
            # 确保输出目录存在
            os.makedirs(output_dir, exist_ok=True)
            
            # 保存JSON格式的详细结果
            json_path = os.path.join(output_dir, 'fusion_results.json')
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(self.performance_results, f, indent=2, ensure_ascii=False, default=str)
            
            self._log(f"结果已保存到: {json_path}")
            
            # 保存可读的文本格式结果
            txt_path = os.path.join(output_dir, 'model_performance_summary.txt')
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write("===== 模型性能摘要 =====\n\n")
                
                # 找出最佳基础模型
                base_model_names = [name for name in self.performance_results.keys() if name not in self.fusion_models.keys()]
                if base_model_names:
                    best_base_test_accuracy = max(
                        [self.performance_results[name]['test_accuracy'] for name in base_model_names]
                    )
                    best_base_model = [name for name in base_model_names if 
                                      self.performance_results[name]['test_accuracy'] == best_base_test_accuracy][0]
                    
                    f.write("最佳基础模型:\n")
                    f.write(f"模型名称: {best_base_model}\n")
                    f.write(f"训练准确率: {self.performance_results[best_base_model]['train_accuracy']:.4f}\n")
                    f.write(f"测试准确率: {self.performance_results[best_base_model]['test_accuracy']:.4f}\n")
                    f.write(f"训练F1分数: {self.performance_results[best_base_model]['train_f1']:.4f}\n")
                    f.write(f"测试F1分数: {self.performance_results[best_base_model]['test_f1']:.4f}\n")
                    f.write(f"训练时间: {self.performance_results[best_base_model]['train_time']:.4f}秒\n\n")
                
                # 找出最佳融合模型
                fusion_model_names = list(self.fusion_models.keys())
                if fusion_model_names:
                    best_fusion_test_accuracy = max(
                        [self.performance_results[name]['test_accuracy'] for name in fusion_model_names]
                    )
                    best_fusion_model = [name for name in fusion_model_names if 
                                        self.performance_results[name]['test_accuracy'] == best_fusion_test_accuracy][0]
                    
                    f.write("最佳融合模型:\n")
                    f.write(f"模型名称: {best_fusion_model}\n")
                    f.write(f"训练准确率: {self.performance_results[best_fusion_model]['train_accuracy']:.4f}\n")
                    f.write(f"测试准确率: {self.performance_results[best_fusion_model]['test_accuracy']:.4f}\n")
                    f.write(f"训练F1分数: {self.performance_results[best_fusion_model]['train_f1']:.4f}\n")
                    f.write(f"测试F1分数: {self.performance_results[best_fusion_model]['test_f1']:.4f}\n")
                    f.write(f"训练时间: {self.performance_results[best_fusion_model]['train_time']:.4f}秒\n\n")
                
                # 基础模型性能详情
                f.write("基础模型性能详情:\n")
                for name in base_model_names:
                    f.write(f"\n{name}:\n")
                    f.write(f"  训练准确率: {self.performance_results[name]['train_accuracy']:.4f}\n")
                    f.write(f"  测试准确率: {self.performance_results[name]['test_accuracy']:.4f}\n")
                    f.write(f"  训练F1分数: {self.performance_results[name]['train_f1']:.4f}\n")
                    f.write(f"  测试F1分数: {self.performance_results[name]['test_f1']:.4f}\n")
                    f.write(f"  训练时间: {self.performance_results[name]['train_time']:.4f}秒\n")
                
                # 融合模型性能详情
                if fusion_model_names:
                    f.write("\n融合模型性能详情:\n")
                    for name in fusion_model_names:
                        f.write(f"\n{name}:\n")
                        f.write(f"  训练准确率: {self.performance_results[name]['train_accuracy']:.4f}\n")
                        f.write(f"  测试准确率: {self.performance_results[name]['test_accuracy']:.4f}\n")
                        f.write(f"  训练F1分数: {self.performance_results[name]['train_f1']:.4f}\n")
                        f.write(f"  测试F1分数: {self.performance_results[name]['test_f1']:.4f}\n")
                        f.write(f"  训练时间: {self.performance_results[name]['train_time']:.4f}秒\n")
            
            self._log(f"性能摘要已保存到: {txt_path}")
            return True
        except Exception as e:
            self._log(f"结果保存失败: {str(e)}")
            return False

# 修改main函数，使用_log替代print
    def main(self):
        self._log("===== 开始模型融合流程 =====")
        
        # 加载数据
        if not self.load_data('processed_features/features.csv', 'processed_features/target.npy'):
            self._log("数据加载失败，程序退出")
            return False
        
        # 划分数据
        if not self.split_data(test_size=0.2):
            self._log("数据划分失败，程序退出")
            return False
        
        # 构建基础模型
        if not self.build_base_models():
            self._log("基础模型构建失败，程序退出")
            return False
        
        # 训练基础模型
        if not self.train_base_models():
            self._log("基础模型训练失败，程序退出")
            return False
        
        # 构建融合模型
        if not self.build_fusion_models():
            self._log("融合模型构建失败，程序退出")
            return False
        
        # 训练融合模型
        if not self.train_fusion_models():
            self._log("融合模型训练失败，程序退出")
            return False
        
        # 保存结果
        if not self.save_results():
            self._log("结果保存失败，但程序继续")
        
        # 显示最佳模型
        if self.performance_results:
            best_test_accuracy = max([metrics['test_accuracy'] for metrics in self.performance_results.values()])
            best_model = [name for name, metrics in self.performance_results.items() 
                         if metrics['test_accuracy'] == best_test_accuracy][0]
            
            self._log(f"\n===== 最佳模型: {best_model} =====")
            self._log(f"测试准确率: {best_test_accuracy:.4f}")
            self._log(f"测试F1分数: {self.performance_results[best_model]['test_f1']:.4f}")
        
        self._log("\n===== 模型融合流程完成 =====")
        return True

def main():
    """主函数"""
    print("===== 开始模型融合流程 =====")
    
    # 设置随机种子
    random_state = 42
    np.random.seed(random_state)
    random.seed(random_state)
    
    try:
        # 加载数据
        print("加载数据: processed_features/features.csv")
        features_path = 'processed_features/features.csv'
        target_path = 'processed_features/target.npy'
        
        # 检查文件是否存在
        if not os.path.exists(features_path):
            print(f"错误: 特征文件不存在: {features_path}")
            # 尝试使用绝对路径
            features_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), features_path)
            if not os.path.exists(features_path):
                print(f"错误: 特征文件不存在，请先运行特征工程脚本")
                return
        
        X = pd.read_csv(features_path)
        y = np.load(target_path, allow_pickle=True)
        
        print(f"特征形状: {X.shape}")
        print(f"目标变量形状: {y.shape}")
        
        # 划分训练集和测试集
        test_size = 0.2
        print(f"划分数据，测试集比例: {test_size}")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y)) > 1 else None
        )
        
        print(f"训练集形状: {X_train.shape}")
        print(f"测试集形状: {X_test.shape}")
        
        # 构建融合器
        fusion_system = ModelFusionSystem(random_state=random_state)
        
        # 设置数据
        fusion_system.X = X
        fusion_system.y = y
        fusion_system.X_train = X_train
        fusion_system.X_test = X_test
        fusion_system.y_train = y_train
        fusion_system.y_test = y_test
        
        # 构建基础模型
        print("构建基础模型...")
        base_models = fusion_system.build_base_models()
        print(f"已构建 {len(base_models)} 个基础模型")
        
        # 训练基础模型
        print("训练基础模型...")
        fusion_system.train_base_models()
        
        # 构建融合模型
        print("构建融合模型...")
        fusion_system.build_fusion_models()
        print(f"已构建 {len(fusion_system.fusion_models)} 个融合模型")
        
        # 训练融合模型
        print("训练融合模型...")
        fusion_system.train_fusion_models()
        
        # 保存结果
        print("保存结果...")
        fusion_system.save_results()
        
        # 显示最佳模型
        if fusion_system.performance_results:
            best_test_accuracy = max([metrics['test_accuracy'] for metrics in fusion_system.performance_results.values()])
            best_model = [name for name, metrics in fusion_system.performance_results.items() 
                         if metrics['test_accuracy'] == best_test_accuracy][0]
            
            print(f"\n===== 最佳模型: {best_model} =====")
            print(f"测试准确率: {best_test_accuracy:.4f}")
            print(f"测试F1分数: {fusion_system.performance_results[best_model]['test_f1']:.4f}")
        
        print("\n===== 模型融合流程完成 =====")
        
    except Exception as e:
        print(f"流程执行过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()