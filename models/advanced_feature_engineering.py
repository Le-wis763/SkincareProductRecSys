#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
高级数据预处理和特征工程模块
目标：通过优化特征处理流程，提高化妆品推荐系统的分类性能
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import GradientBoostingClassifier
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureEngineering:
    """高级特征工程类，实现优化的数据预处理和特征工程流程"""
    
    def __init__(self, data_path, random_state=42):
        """初始化高级特征工程模块
        
        Args:
            data_path: 数据文件路径
            random_state: 随机种子
        """
        self.data_path = data_path
        self.random_state = random_state
        self.df = None
        self.X = None
        self.y = None
        self.original_df = None
        self.tfidf_vectorizer = None
        self.svd = None
        self.price_scaler = RobustScaler()  # 对异常值更鲁棒
        self.rank_scaler = MinMaxScaler()
        
    def load_data(self):
        """加载原始数据"""
        print(f"正在加载数据: {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        self.original_df = self.df.copy()
        print(f"数据集形状: {self.df.shape}")
        print(f"数据集列名: {list(self.df.columns)}")
        
        # 显示数据基本信息
        print("\n数据基本信息:")
        print(self.df.info())
        
        # 显示类别分布
        if 'Label' in self.df.columns:
            print("\n类别分布:")
            print(self.df['Label'].value_counts())
        
        return self.df
    
    def advanced_data_cleaning(self):
        """高级数据清洗"""
        print("\n执行高级数据清洗...")
        
        # 复制数据
        cleaned_df = self.df.copy()
        
        # 处理价格异常值 - 使用IQR方法
        if 'Price' in cleaned_df.columns:
            cleaned_df['Price'] = pd.to_numeric(cleaned_df['Price'], errors='coerce')
            Q1 = cleaned_df['Price'].quantile(0.25)
            Q3 = cleaned_df['Price'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 用边界值替换异常值
            cleaned_df['Price'] = np.clip(cleaned_df['Price'], lower_bound, upper_bound)
            print(f"价格处理: IQR边界 [{lower_bound:.2f}, {upper_bound:.2f}]")
        
        # 处理评分异常值
        if 'Rank' in cleaned_df.columns:
            cleaned_df['Rank'] = pd.to_numeric(cleaned_df['Rank'], errors='coerce')
            # 评分通常在0-5之间
            cleaned_df['Rank'] = np.clip(cleaned_df['Rank'], 0, 5)
            print(f"评分处理: 范围限制在 [0, 5]")
        
        # 处理空值
        # 数值型列用中位数填充
        numeric_cols = cleaned_df.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
        
        # 类别型列用众数填充
        categorical_cols = cleaned_df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != 'Ingredients':  # 成分列特殊处理
                mode_val = cleaned_df[col].mode()[0]
                cleaned_df[col] = cleaned_df[col].fillna(mode_val)
                print(f"使用众数 '{mode_val}' 填充 {col} 的缺失值")
        
        # 成分列用空字符串填充
        if 'Ingredients' in cleaned_df.columns:
            cleaned_df['Ingredients'] = cleaned_df['Ingredients'].fillna('')
        
        # 处理重复行
        duplicate_count = cleaned_df.duplicated().sum()
        if duplicate_count > 0:
            cleaned_df.drop_duplicates(inplace=True)
            print(f"删除了 {duplicate_count} 行重复数据")
        
        # 文本标准化处理
        text_columns = ['Ingredients', 'Description', 'Name', 'Brand']
        for col in text_columns:
            if col in cleaned_df.columns and cleaned_df[col].dtype == 'object':
                cleaned_df[col] = cleaned_df[col].str.lower()
                cleaned_df[col] = cleaned_df[col].str.strip()
                print(f"对 {col} 列进行了文本标准化处理")
        
        print(f"清洗后数据形状: {cleaned_df.shape}")
        self.df = cleaned_df
        return cleaned_df
    
    def feature_transformation(self):
        """特征变换和标准化 - 增强版
        """
        print("\n执行特征变换...")
        
        transformed_df = self.df.copy()
        
        # 价格特征变换
        if 'Price' in transformed_df.columns:
            # 对数变换 - 使分布更接近正态
            transformed_df['price_log'] = np.log1p(transformed_df['Price'])
            # 标准化
            transformed_df['price_robust_scaled'] = self.price_scaler.fit_transform(
                transformed_df[['Price']]
            ).flatten()
            self.scalers['price'] = self.price_scaler
            # 创建价格分桶特征
            transformed_df['price_bin'] = pd.cut(
                transformed_df['Price'], 
                bins=5, 
                labels=['very_low', 'low', 'medium', 'high', 'very_high']
            )
            # 价格等级编码
            transformed_df['price_level'] = pd.Categorical(transformed_df['price_bin']).codes
            print("价格特征: 创建对数变换、鲁棒标准化、分桶特征和等级编码")
        
        # 评分特征变换
        if 'Rank' in transformed_df.columns:
            # 归一化到0-1
            transformed_df['rank_normalized'] = self.rank_scaler.fit_transform(
                transformed_df[['Rank']]
            ).flatten()
            self.scalers['rank'] = self.rank_scaler
            # 创建评分等级特征
            transformed_df['rank_level'] = pd.cut(
                transformed_df['Rank'], 
                bins=[0, 3, 4, 5], 
                labels=['低', '中', '高']
            ).cat.codes
            # 评分偏差特征（相对于整体平均值）
            avg_rank = transformed_df['Rank'].mean()
            transformed_df['rank_deviation'] = transformed_df['Rank'] - avg_rank
            print("评分特征: 创建归一化、等级特征和评分偏差")
        
        # 品牌特征高级处理
        if 'Brand' in transformed_df.columns:
            # 品牌频次编码
            brand_counts = transformed_df['Brand'].value_counts()
            transformed_df['brand_frequency'] = transformed_df['Brand'].map(brand_counts)
            # 品牌频率归一化
            transformed_df['brand_frequency_norm'] = transformed_df['brand_frequency'] / len(transformed_df)
            # 品牌稀有度特征
            transformed_df['brand_rarity'] = 1 / (transformed_df['brand_frequency'] + 1)
            print("品牌特征: 创建频次、频率编码和稀有度特征")
        
        # 评论数特征（如果有）
        if 'ReviewCount' in transformed_df.columns:
            transformed_df['ReviewCount'] = pd.to_numeric(transformed_df['ReviewCount'], errors='coerce')
            # 评论数对数变换
            transformed_df['review_count_log'] = np.log1p(transformed_df['ReviewCount'])
            # 评论活跃度得分
            if 'Rank' in transformed_df.columns:
                transformed_df['engagement_score'] = transformed_df['Rank'] * np.sqrt(transformed_df['ReviewCount'])
            print("评论特征: 创建对数变换和活跃度得分")
        
        self.df = transformed_df
        return transformed_df
    
    def text_feature_engineering(self):
        """文本特征工程 - 成分分析增强版
        """
        print("\n执行文本特征工程...")
        
        if 'Ingredients' not in self.df.columns:
            print("警告: 未找到Ingredients列，跳过文本特征工程")
            return self.df
        
        text_df = self.df.copy()
        ingredients = text_df['Ingredients'].astype(str)
        
        # 基础文本统计特征
        text_df['ingredients_length'] = ingredients.apply(len)
        text_df['ingredients_word_count'] = ingredients.apply(lambda x: len(x.split()))
        text_df['ingredients_unique_words'] = ingredients.apply(
            lambda x: len(set(x.lower().split()))
        )
        # 平均词长特征
        text_df['avg_word_length'] = ingredients.apply(
            lambda x: np.mean([len(w) for w in x.split()]) if x else 0
        )
        
        # 提取特定成分特征 - 使用扩充的成分列表
        ingredient_features = []
        for category, ingredient_list in self.key_ingredients.items():
            category_count = 0
            for ingredient in ingredient_list:
                feature_name = f'has_{ingredient.replace(" ", "_").lower().replace("-", "_")}'
                text_df[feature_name] = ingredients.str.contains(
                    ingredient, 
                    case=False, 
                    regex=False
                ).astype(int)
                ingredient_features.append(feature_name)
                category_count += text_df[feature_name]
            # 添加类别总特征
            category_feature = f'{category}_count'.replace(' ', '_').lower()
            text_df[category_feature] = category_count
        
        print(f"文本特征工程: 创建 {len(ingredient_features)} 个关键成分特征")
        
        # 敏感成分特征
        text_df['has_sensitive_ingredients'] = ingredients.apply(
            lambda x: 1 if any(ing in x.lower() for ing in self.sensitive_ingredients) else 0
        )
        text_df['sensitive_ingredient_count'] = ingredients.apply(
            lambda x: sum(1 for ing in self.sensitive_ingredients if ing in x.lower())
        )
        
        # 提取成分浓度信息
        def extract_concentration(text):
            # 尝试匹配xx%形式的浓度，支持更复杂的格式
            matches = re.findall(r'(\d+(?:\.\d+)?)\s*%', text.lower())
            if matches:
                return float(max(matches))  # 返回最高浓度
            return 0
        
        text_df['max_concentration'] = ingredients.apply(extract_concentration)
        text_df['has_concentration_info'] = (text_df['max_concentration'] > 0).astype(int)
        
        # 成分多样性评分
        text_df['ingredient_diversity_score'] = ingredients.apply(
            lambda x: self._calculate_ingredient_diversity(x)
        )
        print("添加了成分多样性评分特征")
        
        # 自动启用TF-IDF特征
        self._create_tfidf_features(text_df)
        
        self.df = text_df
        return text_df
    
    def _calculate_ingredient_diversity(self, text):
        """
        计算成分多样性评分
        
        Args:
            text: 成分文本
            
        Returns:
            多样性评分 (0-1)
        """
        if not text:
            return 0
            
        # 计算覆盖的功能类别数量
        covered_categories = 0
        for category, ingredient_list in self.key_ingredients.items():
            if any(ingredient.lower() in text.lower() for ingredient in ingredient_list):
                covered_categories += 1
        
        # 多样性评分 = 覆盖的类别数 / 总类别数
        diversity_score = covered_categories / len(self.key_ingredients)
        return diversity_score
    
    def _create_tfidf_features(self, text_df):
        """
        创建TF-IDF特征并进行降维 - 增强版
        """
        ingredients = text_df['Ingredients'].astype(str)
        
        # 创建TF-IDF向量 - 增加参数优化
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=300,  # 增加特征数量
            stop_words='english',
            ngram_range=(1, 3),  # 增加到3-gram以捕获更多组合
            min_df=3,  # 降低最小文档频率
            max_df=0.9  # 过滤掉过于常见的词
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(ingredients)
        print(f"TF-IDF矩阵形状: {tfidf_matrix.shape}")
        
        # 使用SVD降维 - 调整维度
        n_components = 50
        self.svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        tfidf_svd = self.svd.fit_transform(tfidf_matrix)
        
        # 添加到DataFrame
        for i in range(n_components):
            text_df[f'tfidf_svd_{i}'] = tfidf_svd[:, i]
        
        # 计算解释方差比
        explained_variance = np.sum(self.svd.explained_variance_ratio_)
        print(f"TF-IDF降维: 从 {tfidf_matrix.shape[1]} 降到 {n_components} 个特征")
        print(f"SVD解释方差比: {explained_variance:.4f}")
        
        # 保存向量化器和降维器
        self.scalers['tfidf_svd'] = self.svd
    
    def cross_feature_engineering(self):
        """
        创建交叉特征 - 增强版
        """
        print("\n执行交叉特征工程...")
        
        cross_df = self.df.copy()
        
        # 价格与评分的交叉特征
        if all(col in cross_df.columns for col in ['Price', 'Rank']):
            cross_df['price_rank_ratio'] = cross_df['Price'] / (cross_df['Rank'] + 1)  # 避免除零
            cross_df['price_rank_product'] = cross_df['Price'] * cross_df['Rank']
            # 性价比特征
            cross_df['value_for_money'] = cross_df['Rank'] / (np.sqrt(cross_df['Price']) + 1e-6)
            print("交叉特征: 创建价格-评分比率、乘积和性价比特征")
        
        # 皮肤类型组合特征
        skin_types = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
        skin_cols = [col for col in skin_types if col in cross_df.columns]
        
        if skin_cols:
            # 多肤质适用标记
            cross_df['multi_skin_compatibility'] = cross_df[skin_cols].sum(axis=1)
            # 肤质兼容性得分
            cross_df['skin_compatibility_score'] = cross_df[skin_cols].mean(axis=1)
            # 肤质适用范围（归一化）
            cross_df['skin_compatibility_range'] = cross_df['multi_skin_compatibility'] / len(skin_cols)
            print(f"交叉特征: 创建 {len(skin_cols)} 个肤质相关交叉特征")
        
        # 品牌与价格交叉特征 - 增强版
        if all(col in cross_df.columns for col in ['brand_frequency', 'Price']):
            # 品牌平均价格比较
            brand_avg_price = cross_df.groupby('Brand')['Price'].transform('mean')
            cross_df['price_vs_brand_avg'] = cross_df['Price'] / (brand_avg_price + 1e-6)
            cross_df['brand_price_ratio'] = cross_df['Price'] / (cross_df['brand_frequency'] + 1)
            # 品牌溢价指标
            cross_df['brand_premium_index'] = (cross_df['Price'] - brand_avg_price) / (brand_avg_price + 1e-6)
            print("交叉特征: 创建品牌-价格比率、价格偏差和溢价指标")
        
        # 成分与价格交叉
        if all(col in cross_df.columns for col in ['ingredients_word_count', 'Price']):
            # 每成分价格
            cross_df['price_per_ingredient'] = cross_df['Price'] / (cross_df['ingredients_word_count'] + 1)
            print("交叉特征: 创建每成分价格特征")
        
        # 评论可信度特征
        if all(col in cross_df.columns for col in ['ReviewCount', 'Rank']):
            # 基于评论数量和评分的可信度
            cross_df['review_credibility'] = cross_df.apply(
                lambda x: min(1.0, x['ReviewCount'] / 100) * x['Rank'] / 5,
                axis=1
            )
            print("交叉特征: 创建评论可信度特征")
        
        # 时间特征处理（如果有日期列）
        date_cols = [col for col in cross_df.columns if 'date' in col.lower() or 'time' in col.lower()]
        for date_col in date_cols:
            try:
                cross_df[date_col] = pd.to_datetime(cross_df[date_col])
                cross_df[f'{date_col}_year'] = cross_df[date_col].dt.year
                cross_df[f'{date_col}_month'] = cross_df[date_col].dt.month
                cross_df[f'{date_col}_season'] = (cross_df[date_col].dt.month % 12 + 3) // 3
                print(f"时间特征: 为 {date_col} 创建年份、月份和季节特征")
            except:
                print(f"无法将 {date_col} 转换为日期时间格式")
        
        self.df = cross_df
        return cross_df
    
    def imbalance_handling_features(self):
        """
        处理类别不平衡的特征 - 增强版
        """
        print("\n处理类别不平衡特征...")
        
        if 'Label' not in self.df.columns:
            print("警告: 未找到Label列，跳过不平衡处理")
            return self.df
        
        imbalance_df = self.df.copy()
        
        # 计算类别权重
        label_counts = imbalance_df['Label'].value_counts()
        total_count = len(imbalance_df)
        
        # 添加类别频率特征
        imbalance_df['label_frequency'] = imbalance_df['Label'].map(label_counts)
        imbalance_df['label_frequency_norm'] = imbalance_df['label_frequency'] / total_count
        
        # 添加类别稀有度特征
        imbalance_df['label_rarity'] = 1 - imbalance_df['label_frequency_norm']
        
        # 类别分层编码
        # 将类别按频率分为高、中、低三类
        freq_percentiles = imbalance_df['label_frequency_norm'].quantile([0.33, 0.66]).values
        imbalance_df['label_frequency_level'] = pd.cut(
            imbalance_df['label_frequency_norm'],
            bins=[-np.inf, freq_percentiles[0], freq_percentiles[1], np.inf],
            labels=['low', 'medium', 'high']
        ).cat.codes
        
        print(f"类别不平衡处理: 创建类别频率、稀有度和频率等级特征")
        print(f"类别分布统计: 最多 {label_counts.max()} 个，最少 {label_counts.min()} 个")
        
        self.df = imbalance_df
        return imbalance_df
    
    def dimensionality_reduction(self, n_components=50):
        """
        特征降维 - 添加PCA降维
        
        Args:
            n_components: 降维后的维度数
        """
        print("\n执行特征降维...")
        
        # 选择数值特征进行降维
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        # 排除目标变量
        if 'Label' in numeric_cols:
            numeric_cols.remove('Label')
        
        if len(numeric_cols) == 0:
            print("警告: 没有找到数值特征，无法进行降维")
            return self.df
        
        # 准备降维数据
        reduction_data = self.df[numeric_cols].copy()
        # 处理可能的异常值
        reduction_data = reduction_data.replace([np.inf, -np.inf], np.nan)
        reduction_data.fillna(reduction_data.median(), inplace=True)
        
        # 标准化数据
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(reduction_data)
        
        # 使用PCA降维
        pca = PCA(n_components=n_components, random_state=self.random_state)
        pca_features = pca.fit_transform(scaled_data)
        
        # 计算解释方差比
        explained_variance = np.sum(pca.explained_variance_ratio_)
        print(f"PCA降维: 从 {len(numeric_cols)} 维降至 {n_components} 维")
        print(f"PCA解释方差比: {explained_variance:.4f}")
        
        # 将PCA特征添加到数据中
        for i in range(n_components):
            self.df[f'pca_component_{i}'] = pca_features[:, i]
        
        # 保存PCA模型
        self.scalers['pca'] = pca
        self.scalers['pca_scaler'] = scaler
        
        return self.df
    
    def feature_selection(self, target_column='Label', n_features=30):
        """
        特征选择 - 增强版
        
        Args:
            target_column: 目标列名
            n_features: 选择的特征数量
        """
        print(f"\n执行特征选择，目标变量: {target_column}")
        
        if target_column not in self.df.columns:
            print(f"错误: 目标变量 {target_column} 不存在")
            return None
        
        # 准备特征和目标变量
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]
        
        # 只选择数值特征
        numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
        X_numeric = X[numeric_cols].copy()
        
        # 处理缺失值
        X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)
        X_numeric.fillna(X_numeric.median(), inplace=True)
        
        # 判断任务类型
        is_classification = len(y.unique()) < len(y) * 0.05
        task_type = "分类" if is_classification else "回归"
        print(f"检测到{task_type}任务")
        
        try:
            if is_classification:
                # 分类任务使用互信息
                selector = SelectKBest(mutual_info_classif, k=min(n_features, len(numeric_cols)))
                selector.fit(X_numeric, y)
                selected_indices = selector.get_support(indices=True)
                self.selected_features = [numeric_cols[i] for i in selected_indices]
            else:
                # 回归任务使用相关性
                corr_with_target = X_numeric.corrwith(y).abs().sort_values(ascending=False)
                self.selected_features = corr_with_target.head(min(n_features, len(numeric_cols))).index.tolist()
            
            print(f"特征选择完成，选择了 {len(self.selected_features)} 个特征")
            print(f"前10个选定特征: {self.selected_features[:10]}")
            
            return self.selected_features
            
        except Exception as e:
            print(f"特征选择出错: {e}")
            return None
    
    def prepare_final_features(self, target_column='Label'):
        """
        准备最终特征集 - 增强版
        
        Args:
            target_column: 目标列名
        """
        print("\n准备最终特征集...")
        
        # 如果已经进行了特征选择，使用选定的特征
        if self.selected_features:
            feature_cols = self.selected_features.copy()
        else:
            # 否则使用所有数值特征
            feature_cols = []
            
            # 原始数值特征
            numeric_features = ['Price', 'Rank']
            for col in numeric_features:
                if col in self.df.columns:
                    feature_cols.append(col)
            
            # 变换后的数值特征
            transformed_features = [
                'price_log', 'price_robust_scaled', 'price_bin', 'price_level',
                'rank_normalized', 'rank_level', 'rank_deviation',
                'brand_frequency', 'brand_frequency_norm', 'brand_rarity',
                'ingredients_length', 'ingredients_word_count', 'ingredients_unique_words',
                'avg_word_length', 'max_concentration', 'has_concentration_info',
                'ingredient_diversity_score', 'has_sensitive_ingredients', 'sensitive_ingredient_count',
                'multi_skin_compatibility', 'skin_compatibility_score', 'skin_compatibility_range',
                'price_rank_ratio', 'price_rank_product', 'value_for_money',
                'brand_price_ratio', 'price_vs_brand_avg', 'brand_premium_index',
                'price_per_ingredient', 'review_count_log', 'engagement_score',
                'review_credibility', 'label_frequency', 'label_frequency_norm', 
                'label_rarity', 'label_frequency_level'
            ]
            for col in transformed_features:
                if col in self.df.columns:
                    feature_cols.append(col)
            
            # 成分特征
            ingredient_cols = [col for col in self.df.columns if col.startswith('has_')]
            feature_cols.extend(ingredient_cols)
            
            # 功能类别成分计数
            category_cols = [col for col in self.df.columns if any(cat.replace(' ', '_').lower() in col 
                                                                 for cat in self.key_ingredients.keys())]
            feature_cols.extend(category_cols)
            
            # 皮肤类型特征
            skin_types = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
            for col in skin_types:
                if col in self.df.columns:
                    feature_cols.append(col)
            
            # TF-IDF特征
            tfidf_cols = [col for col in self.df.columns if col.startswith('tfidf_svd_')]
            feature_cols.extend(tfidf_cols)
            
            # PCA特征
            pca_cols = [col for col in self.df.columns if col.startswith('pca_component_')]
            feature_cols.extend(pca_cols)
            
            # 时间特征
            time_cols = [col for col in self.df.columns if any(suffix in col for suffix in ['_year', '_month', '_season'])]
            feature_cols.extend(time_cols)
        
        # 准备特征矩阵
        self.X = self.df[feature_cols].copy()
        
        # 确保所有特征都是数值型 - 增强的类型处理逻辑
        for col in self.X.columns:
            try:
                # 检查列是否为字符串类型
                if pd.api.types.is_string_dtype(self.X[col]):
                    # 尝试转换为分类类型，然后编码
                    self.X[col] = pd.Categorical(self.X[col]).codes
                else:
                    # 对非字符串列直接尝试转换为数值型
                    self.X[col] = pd.to_numeric(self.X[col], errors='coerce')
                    # 使用中位数填充，比0更合理
                    self.X[col] = self.X[col].fillna(self.X[col].median())
            except Exception as e:
                print(f"处理列 {col} 时出错: {e}")
                # 最后尝试填充为中位数
                try:
                    self.X[col] = self.X[col].fillna(self.X[col].median())
                except:
                    print(f"严重错误: 无法处理列 {col}，使用0填充")
                    self.X[col] = 0
        
        # 目标变量
        if target_column in self.df.columns:
            self.y = self.df[target_column].values
        else:
            print(f"警告: 未找到目标列 {target_column}，使用Label列")
            self.y = self.df['Label'].values
        
        print(f"特征矩阵形状: {self.X.shape}")
        print(f"创建的特征数量: {len(feature_cols)}")
        
        # 特征重要性预览
        if len(feature_cols) > 0:
            print(f"特征列表示例: {feature_cols[:5]}...")
        
        return self.X, self.y, feature_cols
    
    def evaluate_features_performance(self, cv=5):
        """
        评估特征工程的性能 - 增强版
        
        Args:
            cv: 交叉验证折数
        """
        print(f"\n使用 {cv}-折交叉验证评估特征性能...")
        
        if self.X is None or self.y is None:
            print("错误: 特征矩阵和目标变量未准备好")
            return None
        
        # 判断任务类型
        is_classification = len(np.unique(self.y)) < len(self.y) * 0.05
        
        # 使用梯度提升树模型评估
        if is_classification:
            model = GradientBoostingClassifier(
                n_estimators=150,  # 增加树的数量
                max_depth=6,       # 增加树的深度
                learning_rate=0.05, # 降低学习率
                subsample=0.8,     # 添加子采样
                max_features='sqrt', # 特征采样
                random_state=self.random_state
            )
            scoring = 'accuracy'
        else:
            model = GradientBoostingRegressor(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                max_features='sqrt',
                random_state=self.random_state
            )
            scoring = 'neg_mean_squared_error'
        
        # 交叉验证 - 使用分层KFold（对于分类）
        if is_classification:
            cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        else:
            cv_strategy = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        accuracies = []
        f1_scores = []
        
        for fold, (train_idx, test_idx) in enumerate(cv_strategy.split(self.X, self.y if is_classification else None)):
            X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
            y_train, y_test = self.y[train_idx], self.y[test_idx]
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            
            # 评估
            if is_classification:
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='macro')
                accuracies.append(acc)
                f1_scores.append(f1)
                print(f"折 {fold+1}: 准确率={acc:.4f}, F1分数={f1:.4f}")
            else:
                mse = np.mean((y_pred - y_test) ** 2)
                accuracies.append(mse)  # 对于回归，保存MSE
                print(f"折 {fold+1}: MSE={mse:.4f}")
        
        # 平均性能
        avg_metric = np.mean(accuracies)
        std_metric = np.std(accuracies)
        
        if is_classification:
            avg_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            print(f"\n特征工程后平均性能:")
            print(f"准确率: {avg_metric:.4f} ± {std_metric:.4f}")
            print(f"F1分数: {avg_f1:.4f} ± {std_f1:.4f}")
            
            return {
                'avg_accuracy': avg_metric,
                'avg_f1': avg_f1,
                'std_accuracy': std_metric,
                'std_f1': std_f1,
                'fold_accuracies': accuracies,
                'fold_f1_scores': f1_scores,
                'task_type': 'classification'
            }
        else:
            print(f"\n特征工程后平均性能:")
            print(f"MSE: {avg_metric:.4f} ± {std_metric:.4f}")
            
            return {
                'avg_mse': avg_metric,
                'std_mse': std_metric,
                'fold_mses': accuracies,
                'task_type': 'regression'
            }
    
    def analyze_feature_importance(self):
        """
        分析特征重要性 - 增强版
        """
        print("\n分析特征重要性...")
        
        if self.X is None or self.y is None:
            print("错误: 特征矩阵和目标变量未准备好")
            return None
        
        # 判断任务类型
        is_classification = len(np.unique(self.y)) < len(self.y) * 0.05
        
        # 训练梯度提升树模型
        if is_classification:
            model = GradientBoostingClassifier(
                n_estimators=200,  # 增加树的数量以提高重要性估计的稳定性
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                max_features='sqrt',
                random_state=self.random_state
            )
        else:
            model = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                max_features='sqrt',
                random_state=self.random_state
            )
        
        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, 
            test_size=0.2, 
            random_state=self.random_state
        )
        
        model.fit(X_train, y_train)
        
        # 获取特征重要性
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # 打印前15个重要特征
        print("前15个重要特征:")
        top_features = []
        for i in range(min(15, len(importances))):
            feature_idx = indices[i]
            feature_name = self.X.columns[feature_idx]
            importance = importances[feature_idx]
            top_features.append((feature_name, importance))
            print(f"{i+1}. {feature_name}: {importance:.4f}")
        
        # 可视化特征重要性 - 增强版
        plt.figure(figsize=(14, 10))
        plt.title('特征重要性（前20个）', fontsize=16)
        
        # 选择前20个特征
        n_top = min(20, len(importances))
        plt.barh(range(n_top), importances[indices[:n_top]], align='center')
        plt.yticks(range(n_top), [self.X.columns[i] for i in indices[:n_top]], fontsize=12)
        plt.gca().invert_yaxis()  # 重要的在顶部
        plt.xlabel('重要性', fontsize=14)
        plt.grid(axis='x', alpha=0.3)
        
        # 保存图像
        plt.tight_layout()
        plt.savefig('feature_importance_enhanced.png', dpi=300, bbox_inches='tight')
        print("增强版特征重要性图已保存至: feature_importance_enhanced.png")
        plt.close()
        
        return top_features
    
    def save_features(self, output_dir='processed_features_enhanced'):
        """
        保存处理后的特征 - 增强版
        
        Args:
            output_dir: 输出目录
        """
        print(f"\n保存处理后的特征...")
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 保存完整的处理后数据
        full_output_path = os.path.join(output_dir, 'processed_data_enhanced.csv')
        self.df.to_csv(full_output_path, index=False, encoding='utf-8-sig')
        print(f"完整处理后数据已保存至: {full_output_path}")
        
        # 保存特征矩阵和目标变量
        if self.X is not None:
            features_path = os.path.join(output_dir, 'features_enhanced.csv')
            self.X.to_csv(features_path, index=False, encoding='utf-8-sig')
            print(f"特征矩阵已保存至: {features_path}")
        
        if self.y is not None:
            target_path = os.path.join(output_dir, 'target_enhanced.npy')
            np.save(target_path, self.y)
            print(f"目标变量已保存至: {target_path}")
        
        # 保存选定的特征
        if self.selected_features:
            with open(os.path.join(output_dir, 'selected_features.txt'), 'w', encoding='utf-8') as f:
                for feature in self.selected_features:
                    f.write(f"{feature}\n")
            print("选定的特征已保存")
        
        # 保存配置信息
        config_path = os.path.join(output_dir, 'feature_config_enhanced.json')
        config = {
            'feature_columns': list(self.X.columns) if self.X is not None else [],
            'original_columns': list(self.original_df.columns),
            'selected_features': self.selected_features or [],
            'data_shape': {
                'original': self.original_df.shape,
                'processed': self.df.shape,
                'features': self.X.shape if self.X is not None else None
            },
            'key_ingredients': {k: len(v) for k, v in self.key_ingredients.items()},
            'random_state': self.random_state
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        # 保存scaler和transformer对象
        scaler_path = os.path.join(output_dir, 'scalers_and_transformers.joblib')
        joblib.dump({
            'scalers': self.scalers,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'svd': self.svd
        }, scaler_path)
        print(f"scaler和transformer对象已保存至: {scaler_path}")
        
        print(f"特征配置已保存至: {config_path}")
        return output_dir
    
    def load_pipeline(self, input_dir='processed_features_enhanced'):
        """
        加载特征工程管道
        
        Args:
            input_dir: 输入目录
        """
        print(f"\n加载特征工程管道...")
        
        # 加载scaler和transformer对象
        scaler_path = os.path.join(input_dir, 'scalers_and_transformers.joblib')
        if os.path.exists(scaler_path):
            pipeline_objects = joblib.load(scaler_path)
            self.scalers = pipeline_objects.get('scalers', {})
            self.tfidf_vectorizer = pipeline_objects.get('tfidf_vectorizer', None)
            self.svd = pipeline_objects.get('svd', None)
            print(f"已加载scaler和transformer对象")
        
        # 加载选定的特征
        feature_path = os.path.join(input_dir, 'selected_features.txt')
        if os.path.exists(feature_path):
            with open(feature_path, 'r', encoding='utf-8') as f:
                self.selected_features = [line.strip() for line in f.readlines()]
            print(f"已加载 {len(self.selected_features)} 个选定的特征")
        
        # 加载配置信息
        config_path = os.path.join(input_dir, 'feature_config_enhanced.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            print(f"已加载特征配置信息")
        
        return True
    
    def run_full_feature_engineering(self, perform_dimensionality_reduction=True, perform_feature_selection=True):
        """
        运行完整的特征工程流程 - 增强版
        
        Args:
            perform_dimensionality_reduction: 是否执行降维
            perform_feature_selection: 是否执行特征选择
        """
        print("===== 开始增强版高级特征工程流程 =====")
        
        # 步骤1: 加载数据
        self.load_data()
        
        # 步骤2: 高级数据清洗
        self.advanced_data_cleaning()
        
        # 步骤3: 特征变换
        self.feature_transformation()
        
        # 步骤4: 文本特征工程
        self.text_feature_engineering()
        
        # 步骤5: 交叉特征工程
        self.cross_feature_engineering()
        
        # 步骤6: 不平衡处理特征
        self.imbalance_handling_features()
        
        # 步骤7: 降维（可选）
        if perform_dimensionality_reduction and self.df.shape[1] > 100:
            self.dimensionality_reduction()
        
        # 步骤8: 特征选择（可选）
        if perform_feature_selection:
            self.feature_selection()
        
        # 步骤9: 准备最终特征
        X, y, feature_cols = self.prepare_final_features()
        
        print(f"\n特征工程完成！创建了 {len(feature_cols)} 个特征")
        print(f"===== 增强版高级特征工程流程结束 =====")
        
        return X, y, feature_cols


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
    
    # 创建高级特征工程实例
    feature_engineer = AdvancedFeatureEngineering(data_path, random_state=42)
    
    # 运行增强版完整特征工程流程
    X, y, feature_cols = feature_engineer.run_full_feature_engineering(
        perform_dimensionality_reduction=True,
        perform_feature_selection=True
    )
    
    # 评估特征性能
    performance = feature_engineer.evaluate_features_performance(cv=5)
    
    # 分析特征重要性
    top_features = feature_engineer.analyze_feature_importance()
    
    # 保存特征
    output_dir = feature_engineer.save_features()
    
    print(f"\n特征工程结果已保存至: {output_dir}")
    if performance['task_type'] == 'classification':
        print(f"最佳特征性能: 准确率 {performance['avg_accuracy']:.4f}, F1分数 {performance['avg_f1']:.4f}")
    else:
        print(f"最佳特征性能: MSE {performance['avg_mse']:.4f}")


if __name__ == "__main__":
    main()
