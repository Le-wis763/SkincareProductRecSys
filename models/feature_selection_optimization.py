#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
化妆品推荐系统 - 特征选择和降维优化
实现各种特征选择和降维技术，提高模型性能
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import RFE, SelectFromModel, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

class FeatureOptimizer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.original_features = None
        self.optimized_features = None
        self.optimization_results = {}
        
    def load_and_preprocess_data(self):
        """加载并预处理数据，与评估器保持一致"""
        print("=== 加载并预处理数据 ===")
        # 加载数据集
        self.df = pd.read_csv(self.data_path)
        print(f"数据集形状: {self.df.shape}")
        print(f"数据集列名: {list(self.df.columns)}")
        
        # 基础特征工程（与简化版评估器保持一致）
        self._feature_engineering()
        
        # 准备特征矩阵和目标变量
        self._prepare_features()
        
        print(f"特征矩阵形状: {self.X.shape}")
        print(f"目标变量类别数: {len(np.unique(self.y))}")
    
    def _feature_engineering(self):
        """基础特征工程，与评估器保持一致"""
        # 价格特征处理
        if 'Price' in self.df.columns:
            self.df['price'] = pd.to_numeric(self.df['Price'], errors='coerce')
            price_median = self.df['price'].median()
            self.df['price'] = self.df['price'].fillna(price_median)
        else:
            self.df['price'] = 0
        
        # 归一化价格
        self.df['price_normalized'] = (self.df['price'] - self.df['price'].mean()) / self.df['price'].std()
        
        # 评分特征处理
        if 'Rank' in self.df.columns:
            self.df['rank'] = self.df['Rank'].astype(str).str.extract(r'([\d.]+)')
            self.df['rank'] = pd.to_numeric(self.df['rank'], errors='coerce')
            rank_median = self.df['rank'].median()
            self.df['rank'] = self.df['rank'].fillna(rank_median)
        else:
            self.df['rank'] = 0
        
        # 成分数量特征
        if 'Ingredients' in self.df.columns:
            self.df['ingredient_count'] = self.df['Ingredients'].fillna('').apply(lambda x: len(str(x).split(',')))
        else:
            self.df['ingredient_count'] = 0
        
        # 成分特征提取
        ingredient_features = ['hydrating', 'antioxidant', 'anti_aging', 'sensitivity', 
                               'organic', 'natural', 'vitamin', 'protein', 'plant_extract']
        
        if 'Ingredients' in self.df.columns:
            for feature in ingredient_features:
                self.df[f'has_{feature}'] = self.df['Ingredients'].fillna('').str.lower().str.contains(feature.lower()).astype(int)
        
        # 品牌编码
        brand_encoder = LabelEncoder()
        if 'Brand' in self.df.columns:
            self.df['brand_encoded'] = brand_encoder.fit_transform(self.df['Brand'].fillna('Unknown'))
        else:
            self.df['brand_encoded'] = 0
    
    def _prepare_features(self):
        """准备特征矩阵，与评估器保持一致"""
        # 数值特征
        numeric_features = ['price', 'price_normalized', 'rank', 'ingredient_count']
        
        # 成分特征
        ingredient_features = [f'has_{f}' for f in ['hydrating', 'antioxidant', 'anti_aging', 'sensitivity', 
                                                   'organic', 'natural', 'vitamin', 'protein', 'plant_extract']]
        
        # 皮肤类型特征
        skin_type_features = []
        if 'Combination' in self.df.columns:
            skin_type_features.append('Combination')
        if 'Dry' in self.df.columns:
            skin_type_features.append('Dry')
        if 'Normal' in self.df.columns:
            skin_type_features.append('Normal')
        if 'Oily' in self.df.columns:
            skin_type_features.append('Oily')
        if 'Sensitive' in self.df.columns:
            skin_type_features.append('Sensitive')
        
        # 品牌编码特征
        encoded_features = ['brand_encoded']
        
        # 合并所有特征
        all_features = numeric_features + ingredient_features + skin_type_features + encoded_features
        
        # 去重并确保存在
        valid_features = [col for col in all_features if col in self.df.columns]
        self.original_features = valid_features.copy()
        
        # 创建特征矩阵
        X = self.df[valid_features].copy()
        
        # 填充缺失值
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                if X[col].isnull().sum() > 0:
                    X[col] = X[col].fillna(X[col].median())
        
        # 标准化
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
        
        self.X = X
        
        # 目标变量
        if 'Label' in self.df.columns:
            self.y = self.label_encoder.fit_transform(self.df['Label'])
        else:
            # 使用品牌作为临时目标（仅用于特征选择）
            self.y = self.label_encoder.fit_transform(self.df['Brand'].fillna('Unknown'))
    
    def analyze_feature_correlation(self):
        """分析特征相关性，识别冗余特征"""
        print("=== 分析特征相关性 ===")
        
        # 计算相关性矩阵
        corr_matrix = self.X.corr()
        
        # 找出高相关性的特征对（相关系数 > 0.8）
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i):
                if abs(corr_matrix.iloc[i, j]) > 0.8:
                    pair = (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
                    high_corr_pairs.append(pair)
        
        print(f"找到 {len(high_corr_pairs)} 对高相关性特征 (相关系数 > 0.8):")
        for pair in high_corr_pairs:
            print(f"  {pair[0]} 和 {pair[1]}: {pair[2]:.4f}")
        
        self.optimization_results['high_corr_pairs'] = high_corr_pairs
        
        # 绘制相关性热力图（使用matplotlib替代seaborn）
        plt.figure(figsize=(12, 10))
        plt.imshow(corr_matrix, cmap='coolwarm')
        plt.colorbar()
        plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
        plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
        plt.title('特征相关性热力图')
        plt.tight_layout()
        plt.savefig('feature_correlation_heatmap.png')
        plt.close()
        
        return high_corr_pairs
    
    def select_features_with_rfe(self, n_features_to_select=10):
        """使用递归特征消除(RFE)进行特征选择"""
        print(f"\n=== 使用RFE选择 {n_features_to_select} 个特征 ===")
        
        # 使用随机森林作为基模型
        estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        selector = RFE(estimator, n_features_to_select=n_features_to_select, step=1)
        selector = selector.fit(self.X, self.y)
        
        # 获取选定的特征
        selected_features = [feature for i, feature in enumerate(self.original_features) if selector.support_[i]]
        feature_ranking = list(zip(self.original_features, selector.ranking_))
        
        print("选定的特征:")
        for feature in selected_features:
            print(f"  {feature}")
        
        print("\n特征排名:")
        for feature, rank in sorted(feature_ranking, key=lambda x: x[1]):
            print(f"  {feature}: {rank}")
        
        self.optimization_results['rfe_selected_features'] = selected_features
        self.optimization_results['rfe_ranking'] = feature_ranking
        
        return selected_features
    
    def select_features_with_lasso(self, C=0.1):
        """使用LASSO回归进行特征选择"""
        print(f"\n=== 使用LASSO进行特征选择 (C={C}) ===")
        
        # 使用LinearSVC实现LASSO效果
        lsvc = LinearSVC(C=C, penalty="l1", dual=False, random_state=42).fit(self.X, self.y)
        selector = SelectFromModel(lsvc, prefit=True)
        
        # 获取选定的特征
        selected_indices = selector.get_support()
        selected_features = [feature for i, feature in enumerate(self.original_features) if selected_indices[i]]
        feature_coefficients = list(zip(self.original_features, lsvc.coef_[0]))
        
        print("选定的特征:")
        for feature in selected_features:
            print(f"  {feature}")
        
        print("\n特征系数（非零）:")
        non_zero_coeffs = [(f, c) for f, c in feature_coefficients if abs(c) > 0.001]
        for feature, coeff in sorted(non_zero_coeffs, key=lambda x: abs(x[1]), reverse=True):
            print(f"  {feature}: {coeff:.4f}")
        
        self.optimization_results['lasso_selected_features'] = selected_features
        self.optimization_results['lasso_coefficients'] = feature_coefficients
        
        return selected_features
    
    def select_features_with_mutual_info(self, n_features_to_select=10):
        """使用互信息进行特征选择"""
        print(f"\n=== 使用互信息选择 {n_features_to_select} 个特征 ===")
        
        # 计算互信息得分
        mi_scores = mutual_info_classif(self.X, self.y, random_state=42)
        feature_mi_scores = list(zip(self.original_features, mi_scores))
        
        # 按互信息得分排序
        sorted_features = sorted(feature_mi_scores, key=lambda x: x[1], reverse=True)
        selected_features = [feature for feature, score in sorted_features[:n_features_to_select]]
        
        print("选定的特征（按互信息得分排序）:")
        for feature, score in sorted_features[:n_features_to_select]:
            print(f"  {feature}: {score:.4f}")
        
        self.optimization_results['mi_selected_features'] = selected_features
        self.optimization_results['mi_scores'] = feature_mi_scores
        
        # 绘制互信息得分条形图
        plt.figure(figsize=(12, 8))
        features = [f[0] for f in sorted_features[:15]]
        scores = [f[1] for f in sorted_features[:15]]
        plt.barh(features, scores)
        plt.xlabel('互信息得分')
        plt.title('前15个特征的互信息得分')
        plt.tight_layout()
        plt.savefig('mutual_info_scores.png')
        plt.close()
        
        return selected_features
    
    def apply_pca(self, n_components=10):
        """应用PCA进行降维"""
        print(f"\n=== 应用PCA降维到 {n_components} 个维度 ===")
        
        # 应用PCA
        pca = PCA(n_components=n_components, random_state=42)
        X_pca = pca.fit_transform(self.X)
        
        # 计算解释方差比
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
        
        print(f"总解释方差: {cumulative_variance_ratio[-1]:.4f}")
        print("各主成分解释方差比:")
        for i, (ratio, cumulative) in enumerate(zip(explained_variance_ratio, cumulative_variance_ratio)):
            print(f"  成分{i+1}: {ratio:.4f} (累计: {cumulative:.4f})")
        
        self.optimization_results['pca_explained_variance'] = explained_variance_ratio.tolist()
        self.optimization_results['pca_cumulative_variance'] = cumulative_variance_ratio.tolist()
        
        # 绘制解释方差比图
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, 'o-')
        plt.xlabel('主成分数量')
        plt.ylabel('累计解释方差比')
        plt.title('PCA累计解释方差比')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('pca_variance.png')
        plt.close()
        
        return X_pca, pca
    
    def apply_truncated_svd(self, n_components=10):
        """应用TruncatedSVD进行降维"""
        print(f"\n=== 应用TruncatedSVD降维到 {n_components} 个维度 ===")
        
        # 应用TruncatedSVD
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        X_svd = svd.fit_transform(self.X)
        
        # 计算解释方差比
        explained_variance_ratio = svd.explained_variance_ratio_
        cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
        
        print(f"总解释方差: {cumulative_variance_ratio[-1]:.4f}")
        print("各主成分解释方差比:")
        for i, (ratio, cumulative) in enumerate(zip(explained_variance_ratio, cumulative_variance_ratio)):
            print(f"  成分{i+1}: {ratio:.4f} (累计: {cumulative:.4f})")
        
        self.optimization_results['svd_explained_variance'] = explained_variance_ratio.tolist()
        self.optimization_results['svd_cumulative_variance'] = cumulative_variance_ratio.tolist()
        
        return X_svd, svd
    
    def evaluate_feature_set(self, selected_features):
        """评估选定特征集的性能"""
        print(f"\n=== 评估选定特征集性能 (特征数量: {len(selected_features)}) ===")
        
        # 获取选定的特征矩阵
        X_selected = self.X[selected_features]
        
        # 分层k折交叉验证
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accuracies = []
        f1_scores = []
        
        for train_idx, val_idx in skf.split(X_selected, self.y):
            X_train, X_val = X_selected.iloc[train_idx], X_selected.iloc[val_idx]
            y_train, y_val = self.y[train_idx], self.y[val_idx]
            
            # 使用随机森林评估
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_val)
            acc = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred, average='weighted')
            
            accuracies.append(acc)
            f1_scores.append(f1)
        
        avg_accuracy = np.mean(accuracies)
        avg_f1 = np.mean(f1_scores)
        
        print(f"平均准确率: {avg_accuracy:.4f} ± {np.std(accuracies):.4f}")
        print(f"平均F1分数: {avg_f1:.4f} ± {np.std(f1_scores):.4f}")
        
        return avg_accuracy, avg_f1
    
    def find_optimal_feature_count(self, min_features=5, max_features=15):
        """找出最优特征数量"""
        print(f"\n=== 寻找最优特征数量 ({min_features}-{max_features}) ===")
        
        feature_counts = range(min_features, max_features + 1)
        accuracies = []
        f1_scores = []
        
        for n in feature_counts:
            print(f"\n评估 {n} 个特征...")
            # 使用互信息选择特征
            mi_scores = mutual_info_classif(self.X, self.y, random_state=42)
            feature_mi_scores = list(zip(self.original_features, mi_scores))
            sorted_features = sorted(feature_mi_scores, key=lambda x: x[1], reverse=True)
            selected_features = [feature for feature, score in sorted_features[:n]]
            
            # 评估性能
            acc, f1 = self.evaluate_feature_set(selected_features)
            accuracies.append(acc)
            f1_scores.append(f1)
        
        # 找出最优特征数量
        best_idx = np.argmax(f1_scores)
        best_feature_count = feature_counts[best_idx]
        best_accuracy = accuracies[best_idx]
        best_f1 = f1_scores[best_idx]
        
        print(f"\n最优特征数量: {best_feature_count}")
        print(f"最优性能 - 准确率: {best_accuracy:.4f}, F1分数: {best_f1:.4f}")
        
        # 绘制特征数量与性能的关系图
        plt.figure(figsize=(10, 6))
        plt.plot(feature_counts, accuracies, 'o-', label='准确率')
        plt.plot(feature_counts, f1_scores, 's-', label='F1分数')
        plt.axvline(x=best_feature_count, color='r', linestyle='--', label=f'最优特征数: {best_feature_count}')
        plt.xlabel('特征数量')
        plt.ylabel('性能')
        plt.title('特征数量对模型性能的影响')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('feature_count_vs_performance.png')
        plt.close()
        
        self.optimization_results['best_feature_count'] = best_feature_count
        self.optimization_results['feature_count_performance'] = {
            'feature_counts': list(feature_counts),
            'accuracies': accuracies,
            'f1_scores': f1_scores
        }
        
        return best_feature_count
    
    def generate_optimized_features(self):
        """生成优化后的特征集"""
        print("\n=== 生成优化后的特征集 ===")
        
        # 使用多种方法的交集或并集
        rfe_features = self.optimization_results.get('rfe_selected_features', [])
        lasso_features = self.optimization_results.get('lasso_selected_features', [])
        mi_features = self.optimization_results.get('mi_selected_features', [])
        
        # 计算特征出现次数
        feature_counts = {}
        for features in [rfe_features, lasso_features, mi_features]:
            for feature in features:
                feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        # 选择至少在两种方法中出现的特征
        optimized_features = [feature for feature, count in feature_counts.items() if count >= 2]
        
        # 如果太少，使用所有方法的并集
        if len(optimized_features) < 5:
            optimized_features = list(set(rfe_features + lasso_features + mi_features))
        
        # 如果还是太多，按互信息排序选择前N个
        best_count = self.optimization_results.get('best_feature_count', 10)
        if len(optimized_features) > best_count:
            mi_scores = self.optimization_results.get('mi_scores', [])
            if mi_scores:
                sorted_features = sorted(mi_scores, key=lambda x: x[1], reverse=True)
                top_features = [feature for feature, score in sorted_features[:best_count]]
                optimized_features = [f for f in optimized_features if f in top_features]
        
        self.optimized_features = optimized_features
        self.optimization_results['optimized_features'] = optimized_features
        
        print(f"优化后的特征集 (数量: {len(optimized_features)}):")
        for feature in optimized_features:
            print(f"  {feature}")
        
        # 评估优化后的特征集
        if optimized_features:
            acc, f1 = self.evaluate_feature_set(optimized_features)
            self.optimization_results['optimized_features_performance'] = {
                'accuracy': acc,
                'f1_score': f1
            }
        
        return optimized_features
    
    def save_optimization_results(self):
        """保存优化结果"""
        output_file = 'feature_optimization_results.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.optimization_results, f, ensure_ascii=False, indent=2)
        print(f"\n特征优化结果已保存到: {output_file}")
    
    def run_full_optimization(self):
        """运行完整的特征优化流程"""
        # 1. 相关性分析
        self.analyze_feature_correlation()
        
        # 2. 多种特征选择方法
        self.select_features_with_rfe()
        self.select_features_with_lasso()
        self.select_features_with_mutual_info()
        
        # 3. 降维技术
        self.apply_pca()
        self.apply_truncated_svd()
        
        # 4. 寻找最优特征数量
        self.find_optimal_feature_count()
        
        # 5. 生成最终优化特征集
        self.generate_optimized_features()
        
        # 6. 保存结果
        self.save_optimization_results()
        
        print("\n=== 特征优化完成 ===")
        print(f"原始特征数量: {len(self.original_features)}")
        print(f"优化后特征数量: {len(self.optimized_features)}")
        
        # 输出优化性能
        if 'optimized_features_performance' in self.optimization_results:
            perf = self.optimization_results['optimized_features_performance']
            print(f"优化特征集准确率: {perf['accuracy']:.4f}")
            print(f"优化特征集F1分数: {perf['f1_score']:.4f}")

def main():
    """主函数"""
    print("=== 化妆品推荐系统 - 特征选择和降维优化 ===")
    
    # 数据集路径
    data_path = os.path.join('..', 'data', 'cosmatics dataset.csv')
    
    # 创建优化器实例
    optimizer = FeatureOptimizer(data_path)
    
    # 加载数据
    optimizer.load_and_preprocess_data()
    
    # 运行完整优化
    optimizer.run_full_optimization()
    
    print("\n=== 特征优化流程结束 ===")

if __name__ == "__main__":
    main()