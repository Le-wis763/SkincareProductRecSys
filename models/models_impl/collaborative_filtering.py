"""
协同过滤推荐算法实现

本模块实现了基于用户的协同过滤、基于物品的协同过滤以及矩阵分解算法
用于化妆品推荐系统
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.decomposition import TruncatedSVD
import logging
from typing import Dict, List, Tuple, Optional, Any

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UserBasedCF:
    """
    基于用户的协同过滤推荐模型
    通过计算用户之间的相似度来进行推荐
    """
    
    def __init__(self, n_similar_users: int = 10, min_similarity: float = 0.1):
        """
        初始化基于用户的协同过滤模型
        
        Args:
            n_similar_users: 考虑的相似用户数量
            min_similarity: 最小相似度阈值
        """
        self.n_similar_users = n_similar_users
        self.min_similarity = min_similarity
        self.user_similarity_matrix = None
        self.user_item_matrix = None
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_user = None
        self.idx_to_item = None
        self.trained = False
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', item_col: str = 'product_id', 
            rating_col: str = 'rating') -> 'UserBasedCF':
        """
        训练基于用户的协同过滤模型
        
        Args:
            ratings_data: 包含用户-物品-评分的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            rating_col: 评分列名
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练基于用户的协同过滤模型...")
        
        # 创建用户-物品评分矩阵
        users = ratings_data[user_col].unique()
        items = ratings_data[item_col].unique()
        
        # 创建映射字典
        self.user_to_idx = {user: idx for idx, user in enumerate(users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        # 创建用户-物品矩阵
        self.user_item_matrix = np.zeros((len(users), len(items)))
        
        for _, row in ratings_data.iterrows():
            user_idx = self.user_to_idx[row[user_col]]
            item_idx = self.item_to_idx[row[item_col]]
            self.user_item_matrix[user_idx, item_idx] = row[rating_col]
        
        # 计算用户相似度矩阵（使用余弦相似度）
        # 先对用户向量进行标准化处理
        user_mean = np.mean(self.user_item_matrix, axis=1, keepdims=True)
        user_matrix_normalized = self.user_item_matrix - user_mean
        user_matrix_normalized[np.isnan(user_matrix_normalized)] = 0
        
        # 计算余弦相似度
        self.user_similarity_matrix = cosine_similarity(user_matrix_normalized)
        
        # 将相似度矩阵中的对角线元素（自己与自己的相似度）设为0
        np.fill_diagonal(self.user_similarity_matrix, 0)
        
        self.trained = True
        logger.info("基于用户的协同过滤模型训练完成")
        return self
    
    def recommend(self, user_id: Any, n_recommendations: int = 10) -> List[Tuple[Any, float]]:
        """
        为指定用户生成推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐物品数量
            
        Returns:
            推荐物品列表，每个元素为(物品ID, 推荐分数)元组
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if user_id not in self.user_to_idx:
            raise ValueError(f"用户{user_id}不存在于训练数据中")
        
        user_idx = self.user_to_idx[user_id]
        
        # 获取用户已评分的物品索引
        rated_item_indices = np.where(self.user_item_matrix[user_idx] > 0)[0]
        
        # 获取用户相似度，过滤出超过最小阈值的相似用户
        user_similarities = self.user_similarity_matrix[user_idx]
        similar_users_indices = np.where(user_similarities > self.min_similarity)[0]
        
        # 限制相似用户数量
        if len(similar_users_indices) > self.n_similar_users:
            similar_users_indices = similar_users_indices[np.argsort(user_similarities[similar_users_indices])[::-1][:self.n_similar_users]]
        
        # 计算推荐分数
        recommendations_scores = np.zeros(len(self.item_to_idx))
        
        for item_idx in range(len(self.item_to_idx)):
            # 跳过用户已评分的物品
            if item_idx in rated_item_indices:
                continue
            
            # 计算推荐分数
            numerator = 0
            denominator = 0
            
            for sim_user_idx in similar_users_indices:
                sim_score = user_similarities[sim_user_idx]
                rating = self.user_item_matrix[sim_user_idx, item_idx]
                
                if rating > 0:
                    numerator += sim_score * rating
                    denominator += abs(sim_score)
            
            if denominator > 0:
                recommendations_scores[item_idx] = numerator / denominator
        
        # 获取推荐分数最高的物品
        top_item_indices = np.argsort(recommendations_scores)[::-1][:n_recommendations]
        
        # 转换回物品ID并返回推荐列表
        recommendations = []
        for item_idx in top_item_indices:
            if recommendations_scores[item_idx] > 0:  # 只返回有正分数的推荐
                item_id = self.idx_to_item[item_idx]
                recommendations.append((item_id, recommendations_scores[item_idx]))
        
        return recommendations
    
    def get_user_similarity(self, user_id1: Any, user_id2: Any) -> float:
        """
        获取两个用户之间的相似度
        
        Args:
            user_id1: 第一个用户ID
            user_id2: 第二个用户ID
            
        Returns:
            用户相似度
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if user_id1 not in self.user_to_idx or user_id2 not in self.user_to_idx:
            raise ValueError("用户不存在于训练数据中")
        
        user_idx1 = self.user_to_idx[user_id1]
        user_idx2 = self.user_to_idx[user_id2]
        
        return self.user_similarity_matrix[user_idx1, user_idx2]


class ItemBasedCF:
    """
    基于物品的协同过滤推荐模型
    通过计算物品之间的相似度来进行推荐
    """
    
    def __init__(self, n_similar_items: int = 10, min_similarity: float = 0.1):
        """
        初始化基于物品的协同过滤模型
        
        Args:
            n_similar_items: 考虑的相似物品数量
            min_similarity: 最小相似度阈值
        """
        self.n_similar_items = n_similar_items
        self.min_similarity = min_similarity
        self.item_similarity_matrix = None
        self.user_item_matrix = None
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_user = None
        self.idx_to_item = None
        self.trained = False
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', item_col: str = 'product_id', 
            rating_col: str = 'rating') -> 'ItemBasedCF':
        logger.info("开始训练基于物品的协同过滤模型...")
        
        # 创建用户-物品评分矩阵
        users = ratings_data[user_col].unique()
        items = ratings_data[item_col].unique()
        
        # 创建映射字典
        self.user_to_idx = {user: idx for idx, user in enumerate(users)}
        self.item_to_idx = {idx: item for idx, item in enumerate(items)}
        self.idx_to_item = {item: idx for idx, item in enumerate(items)}
        
        # 使用COO矩阵高效构建稀疏矩阵
        row_indices = ratings_data[user_col].map(self.user_to_idx).values
        col_indices = ratings_data[item_col].map(self.idx_to_item).values
        ratings = ratings_data[rating_col].values
        
        # 创建COO矩阵并转换为CSR格式以提高效率
        self.user_item_matrix = coo_matrix((ratings, (row_indices, col_indices)),
                                         shape=(len(users), len(items))).tocsr()
        
        # 计算物品相似度矩阵（使用余弦相似度）
        # 对物品向量进行标准化处理
        item_mean = np.array([self.user_item_matrix[:, i].mean() for i in range(len(items))])
        item_mean = np.nan_to_num(item_mean)
        
        # 创建标准化后的矩阵用于相似度计算
        normalized_data = []
        normalized_row = []
        normalized_col = []
        
        for u, i, r in zip(row_indices, col_indices, ratings):
            normalized_r = r - item_mean[i]
            normalized_data.append(normalized_r)
            normalized_row.append(u)
            normalized_col.append(i)
        
        normalized_matrix = coo_matrix((normalized_data, (normalized_row, normalized_col)),
                                     shape=(len(users), len(items))).tocsr()
        
        # 计算物品相似度（物品在列上，需要转置）
        start_time = time.time()
        logger.info(f"计算物品相似度矩阵，共{len(items)}个物品")
        self.item_similarity_matrix = cosine_similarity(normalized_matrix.T)
        logger.info(f"相似度计算完成，耗时{time.time() - start_time:.2f}秒")
        
        # 将相似度矩阵中的对角线元素设为0
        np.fill_diagonal(self.item_similarity_matrix, 0)
        
        self.trained = True
        logger.info("基于物品的协同过滤模型训练完成")
        return self
    
    def recommend(self, user_id: Any, n_recommendations: int = 10) -> List[Tuple[Any, float]]:
        """
        为指定用户生成推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐物品数量
            
        Returns:
            推荐物品列表，每个元素为(物品ID, 推荐分数)元组
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if user_id not in self.user_to_idx:
            raise ValueError(f"用户{user_id}不存在于训练数据中")
        
        user_idx = self.user_to_idx[user_id]
        
        # 获取用户已评分的物品索引
        rated_item_indices = np.where(self.user_item_matrix[user_idx] > 0)[0]
        
        # 获取用户相似度，过滤出超过最小阈值的相似用户
        user_similarities = self.user_similarity_matrix[user_idx]
        similar_users_indices = np.where(user_similarities > self.min_similarity)[0]
        
        # 限制相似用户数量
        if len(similar_users_indices) > self.n_similar_users:
            similar_users_indices = similar_users_indices[np.argsort(user_similarities[similar_users_indices])[::-1][:self.n_similar_users]]
        
        # 计算推荐分数
        recommendations_scores = np.zeros(len(self.item_to_idx))
        
        for item_idx in range(len(self.item_to_idx)):
            # 跳过用户已评分的物品
            if item_idx in rated_item_indices:
                continue
            
            # 计算与用户已评分物品的相似度加权和
            numerator = 0
            denominator = 0
            
            for rated_idx in rated_item_indices:
                sim_score = self.item_similarity_matrix[item_idx, rated_idx]
                rating = self.user_item_matrix[user_idx, rated_idx]
                
                if sim_score > self.min_similarity:
                    numerator += sim_score * rating
                    denominator += abs(sim_score)
            
            if denominator > 0:
                recommendations_scores[item_idx] = numerator / denominator
        
        # 获取推荐分数最高的物品
        top_item_indices = np.argsort(recommendations_scores)[::-1][:n_recommendations]
        
        # 转换回物品ID并返回推荐列表
        recommendations = []
        for item_idx in top_item_indices:
            if recommendations_scores[item_idx] > 0:  # 只返回有正分数的推荐
                item_id = self.idx_to_item[item_idx]
                recommendations.append((item_id, recommendations_scores[item_idx]))
        
        return recommendations
    
    def get_similar_items(self, item_id: Any, n_items: int = 10) -> List[Tuple[Any, float]]:
        """
        获取与指定物品相似的物品
        
        Args:
            item_id: 物品ID
            n_items: 返回的相似物品数量
            
        Returns:
            相似物品列表，每个元素为(物品ID, 相似度)元组
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if item_id not in self.item_to_idx:
            raise ValueError(f"物品{item_id}不存在于训练数据中")
        
        item_idx = self.item_to_idx[item_id]
        
        # 获取与该物品最相似的物品
        similarities = self.item_similarity_matrix[item_idx]
        similar_item_indices = np.argsort(similarities)[::-1][:n_items]
        
        # 转换回物品ID并返回相似物品列表
        similar_items = []
        for idx in similar_item_indices:
            if similarities[idx] > self.min_similarity:  # 只返回超过最小相似度阈值的物品
                similar_item_id = self.idx_to_item[idx]
                similar_items.append((similar_item_id, similarities[idx]))
        
        return similar_items


class MatrixFactorization:
    """
    矩阵分解推荐模型
    使用SVD（奇异值分解）进行矩阵分解
    """
    
    def __init__(self, n_components: int = 50, random_state: int = 42):
        """
        初始化矩阵分解模型
        
        Args:
            n_components: 潜在因子数量
            random_state: 随机种子
        """
        self.n_components = n_components
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.user_item_matrix = None
        self.user_factors = None
        self.item_factors = None
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_user = None
        self.idx_to_item = None
        self.trained = False
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', item_col: str = 'product_id', 
            rating_col: str = 'rating') -> 'MatrixFactorization':
        """
        训练矩阵分解模型
        
        Args:
            ratings_data: 包含用户-物品-评分的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            rating_col: 评分列名
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练矩阵分解模型...")
        
        # 创建用户-物品评分矩阵
        users = ratings_data[user_col].unique()
        items = ratings_data[item_col].unique()
        
        # 创建映射字典
        self.user_to_idx = {user: idx for idx, user in enumerate(users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        # 创建用户-物品矩阵
        self.user_item_matrix = np.zeros((len(users), len(items)))
        
        for _, row in ratings_data.iterrows():
            user_idx = self.user_to_idx[row[user_col]]
            item_idx = self.item_to_idx[row[item_col]]
            self.user_item_matrix[user_idx, item_idx] = row[rating_col]
        
        # 使用SVD进行矩阵分解
        # 先处理缺失值，用平均值填充
        user_mean = np.mean(self.user_item_matrix, axis=1, keepdims=True)
        user_item_matrix_normalized = self.user_item_matrix - user_mean
        user_item_matrix_normalized[np.isnan(user_item_matrix_normalized)] = 0
        
        # 对标准化后的矩阵进行SVD分解
        self.user_factors = self.svd.fit_transform(user_item_matrix_normalized)
        self.item_factors = self.svd.components_.T  # 转置以获得物品因子
        
        self.trained = True
        logger.info(f"矩阵分解模型训练完成，解释方差比: {self.svd.explained_variance_ratio_.sum():.4f}")
        return self
    
    def recommend(self, user_id: Any, n_recommendations: int = 10) -> List[Tuple[Any, float]]:
        """
        为指定用户生成推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐物品数量
            
        Returns:
            推荐物品列表，每个元素为(物品ID, 推荐分数)元组
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if user_id not in self.user_to_idx:
            raise ValueError(f"用户{user_id}不存在于训练数据中")
        
        user_idx = self.user_to_idx[user_id]
        
        # 获取用户已评分的物品索引
        rated_item_indices = np.where(self.user_item_matrix[user_idx] > 0)[0]
        
        # 计算用户因子与所有物品因子的点积作为推荐分数
        user_factor = self.user_factors[user_idx].reshape(1, -1)
        recommendations_scores = np.dot(user_factor, self.item_factors.T).flatten()
        
        # 获取推荐分数最高的物品
        top_item_indices = np.argsort(recommendations_scores)[::-1]
        
        # 过滤掉用户已评分的物品
        filtered_item_indices = [idx for idx in top_item_indices if idx not in rated_item_indices]
        
        # 选择前n_recommendations个物品
        selected_item_indices = filtered_item_indices[:n_recommendations]
        
        # 转换回物品ID并返回推荐列表
        recommendations = []
        for item_idx in selected_item_indices:
            item_id = self.idx_to_item[item_idx]
            recommendations.append((item_id, recommendations_scores[item_idx]))
        
        return recommendations
    
    def predict_rating(self, user_id: Any, item_id: Any) -> float:
        """
        预测用户对物品的评分
        
        Args:
            user_id: 用户ID
            item_id: 物品ID
            
        Returns:
            预测评分
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx:
            raise ValueError("用户或物品不存在于训练数据中")
        
        user_idx = self.user_to_idx[user_id]
        item_idx = self.item_to_idx[item_id]
        
        # 计算用户因子与物品因子的点积作为预测评分
        prediction = np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
        
        return prediction


class CollaborativeFilteringEnsemble:
    """
    协同过滤集成模型
    集成多种协同过滤算法的推荐结果
    """
    
    def __init__(self, models_config: Dict = None):
        """
        初始化协同过滤集成模型
        
        Args:
            models_config: 模型配置字典，格式为{model_class: {weight: float, params: {}}}
        """
        self.models = []
        self.weights = []
        
        # 默认配置
        if models_config is None:
            self.models_config = {
                UserBasedCF: {'weight': 0.2, 'params': {'n_similar_users': 10}},
                ItemBasedCF: {'weight': 0.3, 'params': {'n_similar_items': 10}},
                MatrixFactorization: {'weight': 0.5, 'params': {'n_components': 50}}
            }
        else:
            self.models_config = models_config
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', item_col: str = 'product_id', 
            rating_col: str = 'rating') -> 'CollaborativeFilteringEnsemble':
        """
        训练协同过滤集成模型
        
        Args:
            ratings_data: 包含用户-物品-评分的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            rating_col: 评分列名
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练协同过滤集成模型...")
        
        self.models = []
        self.weights = []
        
        for model_class, config in self.models_config.items():
            logger.info(f"训练模型: {model_class.__name__}")
            model = model_class(**config['params'])
            model.fit(ratings_data, user_col, item_col, rating_col)
            self.models.append(model)
            self.weights.append(config['weight'])
        
        # 归一化权重
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        logger.info("协同过滤集成模型训练完成")
        return self
    
    def recommend(self, user_id: Any, n_recommendations: int = 10, 
                  n_candidates_per_model: int = 20) -> List[Tuple[Any, float]]:
        """
        为指定用户生成集成推荐
        
        Args:
            user_id: 用户ID
            n_recommendations: 推荐物品数量
            n_candidates_per_model: 每个模型生成的候选物品数量
            
        Returns:
            推荐物品列表，每个元素为(物品ID, 推荐分数)元组
        """
        if not self.trained:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        # 从各个模型获取候选推荐
        user_based_recs = self.user_based_cf.recommend(user_id, n_candidates_per_model)
        item_based_recs = self.item_based_cf.recommend(user_id, n_candidates_per_model)
        mf_recs = self.matrix_factorization.recommend(user_id, n_candidates_per_model)
        
        # 合并推荐结果，加权计算最终分数
        combined_scores = {}
        
        # 添加基于用户的协同过滤推荐
        for item_id, score in user_based_recs:
            combined_scores[item_id] = combined_scores.get(item_id, 0) + score * self.user_based_weight
        
        # 添加基于物品的协同过滤推荐
        for item_id, score in item_based_recs:
            combined_scores[item_id] = combined_scores.get(item_id, 0) + score * self.item_based_weight
        
        # 添加矩阵分解推荐
        for item_id, score in mf_recs:
            combined_scores[item_id] = combined_scores.get(item_id, 0) + score * self.matrix_factorization_weight
        
        # 排序并返回前n_recommendations个推荐
        sorted_recommendations = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:n_recommendations]


# 示例用法
def demo_cf_models():
    """
    演示协同过滤模型的使用
    """
    # 创建示例数据
    n_users = 100
    n_items = 50
    n_ratings = 500
    
    np.random.seed(42)
    user_ids = np.random.randint(1, n_users + 1, n_ratings)
    item_ids = np.random.randint(1, n_items + 1, n_ratings)
    ratings = np.random.randint(1, 6, n_ratings)  # 1-5分
    
    # 确保每个用户和物品都有足够的评分
    for i in range(1, min(11, n_users + 1)):
        for j in range(1, min(6, n_items + 1)):
            user_ids = np.append(user_ids, i)
            item_ids = np.append(item_ids, j)
            ratings = np.append(ratings, np.random.randint(1, 6))
    
    # 创建DataFrame
    ratings_data = pd.DataFrame({
        'user_id': user_ids,
        'product_id': item_ids,
        'rating': ratings
    })
    
    # 移除重复的用户-物品对，保留最后一个评分
    ratings_data = ratings_data.drop_duplicates(subset=['user_id', 'product_id'], keep='last')
    
    print(f"生成示例数据: {len(ratings_data)}条评分记录")
    
    # 训练并测试基于用户的协同过滤
    user_based_cf = UserBasedCF()
    user_based_cf.fit(ratings_data)
    
    # 训练并测试基于物品的协同过滤
    item_based_cf = ItemBasedCF()
    item_based_cf.fit(ratings_data)
    
    # 训练并测试矩阵分解
    mf = MatrixFactorization()
    mf.fit(ratings_data)
    
    # 训练并测试集成模型
    ensemble = CollaborativeFilteringEnsemble()
    ensemble.fit(ratings_data)
    
    # 为用户1生成推荐
    test_user_id = 1
    print(f"\n为用户{test_user_id}生成推荐:")
    
    user_based_recs = user_based_cf.recommend(test_user_id, 5)
    print("\n基于用户的协同过滤推荐:")
    for item_id, score in user_based_recs:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    item_based_recs = item_based_cf.recommend(test_user_id, 5)
    print("\n基于物品的协同过滤推荐:")
    for item_id, score in item_based_recs:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    mf_recs = mf.recommend(test_user_id, 5)
    print("\n矩阵分解推荐:")
    for item_id, score in mf_recs:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    ensemble_recs = ensemble.recommend(test_user_id, 5)
    print("\n集成模型推荐:")
    for item_id, score in ensemble_recs:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    # 测试基于物品的协同过滤的相似物品功能
    test_item_id = 1
    similar_items = item_based_cf.get_similar_items(test_item_id, 5)
    print(f"\n与物品{test_item_id}相似的物品:")
    for item_id, similarity in similar_items:
        print(f"  物品{item_id}: 相似度={similarity:.4f}")
    
    # 测试矩阵分解的评分预测功能
    print(f"\n矩阵分解预测用户{test_user_id}对物品{test_item_id}的评分: {mf.predict_rating(test_user_id, test_item_id):.2f}")


if __name__ == "__main__":
    demo_cf_models()


def demo_advanced_cf_models():
    """
    演示高级协同过滤模型的使用
    """
    # 创建示例数据
    n_users = 100
    n_items = 50
    n_interactions = 500
    
    np.random.seed(42)
    
    # 生成用户-物品交互数据
    user_ids = np.random.randint(0, n_users, n_interactions)
    item_ids = np.random.randint(0, n_items, n_interactions)
    
    # 确保每个用户至少有一个交互
    for i in range(min(20, n_users)):
        user_ids[i] = i
        item_ids[i] = i % n_items
    
    # 生成评分（1-5分）
    ratings = np.random.randint(1, 6, n_interactions)
    
    # 创建DataFrame
    data = pd.DataFrame({
        'user_id': user_ids,
        'product_id': item_ids,
        'rating': ratings
    })
    
    # 去重
    data = data.drop_duplicates(subset=['user_id', 'product_id'])
    
    print(f"生成示例数据: {len(data)}条交互记录")
    print(f"用户数量: {data['user_id'].nunique()}, 物品数量: {data['product_id'].nunique()}")
    
    # 测试ALS模型
    print("\n=== ALS推荐模型 ===")
    als_model = ALSRecommender(
        n_components=32,
        iterations=5,
        regularization=0.01
    )
    als_model.fit(data)
    
    # 为用户生成推荐
    test_user_id = 0
    exclude_items = data[data['user_id'] == test_user_id]['product_id'].tolist()
    
    recommendations = als_model.recommend(
        user_id=test_user_id,
        n_recommendations=5
    )
    
    print(f"为用户{test_user_id}生成的推荐:")
    for item_id, score in recommendations:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    # 测试BPR模型
    print("\n=== BPR矩阵分解模型 ===")
    bpr_model = BPRMatrixFactorization(
        n_components=32,
        iterations=10,
        batch_size=128
    )
    bpr_model.fit(data, neg_samples=2)
    
    recommendations = bpr_model.recommend(
        user_id=test_user_id,
        n_recommendations=5
    )
    
    print(f"为用户{test_user_id}生成的推荐:")
    for item_id, score in recommendations:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    # 测试深度矩阵分解模型
    print("\n=== 深度矩阵分解模型 ===")
    dmf_model = DeepMatrixFactorization(
        n_components=32,
        hidden_layers=[64, 32],
        epochs=5
    )
    dmf_model.fit(data)
    
    recommendations = dmf_model.recommend(
        user_id=test_user_id,
        n_recommendations=5
    )
    
    print(f"为用户{test_user_id}生成的推荐:")
    for item_id, score in recommendations:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    # 测试集成模型
    print("\n=== 协同过滤集成模型 ===")
    ensemble = CollaborativeFilteringEnsemble({
        ItemBasedCF: {'weight': 0.3, 'params': {'n_similar_items': 10}},
        ALSRecommender: {'weight': 0.4, 'params': {'n_components': 32, 'iterations': 5}},
        BPRMatrixFactorization: {'weight': 0.3, 'params': {'n_components': 32, 'iterations': 10}}
    })
    ensemble.fit(data)
    
    recommendations = ensemble.recommend(
        user_id=test_user_id,
        n_recommendations=5
    )
    
    print(f"为用户{test_user_id}生成的集成推荐:")
    for item_id, score in recommendations:
        print(f"  物品{item_id}: 分数={score:.4f}")
    
    print("\n高级协同过滤模型演示完成")


if __name__ == "__main__":
    # 运行基础协同过滤演示
    demo_cf_models()
    # 运行高级协同过滤演示
    demo_advanced_cf_models()


class ALSRecommender(MatrixFactorization):
    """
    基于交替最小二乘法(ALS)的推荐算法
    特别适合处理隐式反馈数据和大规模数据集
    """
    
    def __init__(self, n_components: int = 50, iterations: int = 10, 
                 regularization: float = 0.01, alpha: float = 1.0, random_state: int = 42):
        """
        初始化ALS推荐模型
        
        Args:
            n_components: 潜在因子数量
            iterations: 迭代次数
            regularization: 正则化参数
            alpha: 置信度参数（用于隐式反馈）
            random_state: 随机种子
        """
        super().__init__(n_components, random_state)
        self.iterations = iterations
        self.regularization = regularization
        self.alpha = alpha  # 隐式反馈的置信度参数
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', 
            item_col: str = 'product_id', rating_col: str = 'rating') -> 'ALSRecommender':
        """
        训练ALS推荐模型
        
        Args:
            ratings_data: 包含用户-物品-评分的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            rating_col: 评分列名
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练ALS推荐模型...")
        np.random.seed(self.random_state)
        
        # 创建用户和物品的映射
        unique_users = sorted(ratings_data[user_col].unique())
        unique_items = sorted(ratings_data[item_col].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # 构建用户-物品交互矩阵（使用稀疏矩阵）
        row_indices = ratings_data[user_col].map(self.user_to_idx).values
        col_indices = ratings_data[item_col].map(self.item_to_idx).values
        
        # 对于隐式反馈，使用置信度矩阵
        # c_ui = 1 + alpha * r_ui
        ratings = ratings_data[rating_col].values
        confidences = 1.0 + self.alpha * ratings
        
        # 创建交互矩阵和置信度矩阵
        self.R = coo_matrix((ratings, (row_indices, col_indices)),
                           shape=(n_users, n_items)).tocsr()
        self.C = coo_matrix((confidences, (row_indices, col_indices)),
                          shape=(n_users, n_items)).tocsr()
        
        # 初始化用户和物品因子矩阵
        self.user_factors = np.random.normal(scale=1.0/self.n_components, 
                                           size=(n_users, self.n_components))
        self.item_factors = np.random.normal(scale=1.0/self.n_components, 
                                           size=(n_items, self.n_components))
        
        # ALS迭代优化
        logger.info(f"开始ALS迭代优化，共{self.iterations}次迭代")
        
        for iteration in range(self.iterations):
            iter_start = time.time()
            
            # 固定物品因子，更新用户因子
            self._update_user_factors()
            
            # 固定用户因子，更新物品因子
            self._update_item_factors()
            
            # 计算损失
            loss = self._compute_loss()
            logger.info(f"迭代 {iteration+1}/{self.iterations}, 损失: {loss:.4f}, 耗时: {time.time() - iter_start:.2f}秒")
        
        self.trained = True
        logger.info("ALS推荐模型训练完成")
        return self
    
    def _update_user_factors(self):
        """更新用户因子矩阵"""
        n_users = self.user_factors.shape[0]
        
        for u in range(n_users):
            # 获取用户u的交互物品
            items = self.R[u].indices
            if len(items) == 0:
                continue
            
            # 构建C_u矩阵和Y矩阵
            C_u = np.diag(self.C[u, items].toarray().flatten())
            Y = self.item_factors[items]
            
            # 计算 (Y^T * C_u * Y + λI)^{-1} * Y^T * C_u * p_u
            YTCuY = Y.T.dot(C_u).dot(Y)
            lambda_I = self.regularization * np.eye(self.n_components)
            A = YTCuY + lambda_I
            
            YTCu1 = Y.T.dot(C_u).dot(np.ones(len(items)))
            
            # 求解线性方程组
            self.user_factors[u] = np.linalg.solve(A, YTCu1)
    
    def _update_item_factors(self):
        """更新物品因子矩阵"""
        n_items = self.item_factors.shape[0]
        
        for i in range(n_items):
            # 获取与物品i交互的用户
            users = self.R[:, i].indices
            if len(users) == 0:
                continue
            
            # 构建C_i矩阵和X矩阵
            C_i = np.diag(self.C[users, i].toarray().flatten())
            X = self.user_factors[users]
            
            # 计算 (X^T * C_i * X + λI)^{-1} * X^T * C_i * p_i
            XTCiX = X.T.dot(C_i).dot(X)
            lambda_I = self.regularization * np.eye(self.n_components)
            A = XTCiX + lambda_I
            
            XTCi1 = X.T.dot(C_i).dot(np.ones(len(users)))
            
            # 求解线性方程组
            self.item_factors[i] = np.linalg.solve(A, XTCi1)
    
    def _compute_loss(self) -> float:
        """计算ALS的损失函数"""
        loss = 0.0
        
        # 遍历所有非零元素
        for u, i, c_ui in zip(self.C.row, self.C.col, self.C.data):
            r_ui = self.R[u, i]
            x_u = self.user_factors[u]
            y_i = self.item_factors[i]
            
            # 误差项
            e_ui = r_ui - x_u.dot(y_i)
            loss += c_ui * e_ui**2
        
        # 添加正则化项
        loss += self.regularization * (np.sum(np.square(self.user_factors)) + 
                                      np.sum(np.square(self.item_factors)))
        
        return loss


class BPRMatrixFactorization(MatrixFactorization):
    """
    基于贝叶斯个性化排序(BPR)的矩阵分解模型
    直接优化排序指标而非评分预测
    """
    
    def __init__(self, n_components: int = 50, learning_rate: float = 0.001,
                 regularization: float = 0.01, iterations: int = 100, 
                 batch_size: int = 512, random_state: int = 42):
        """
        初始化BPR矩阵分解模型
        
        Args:
            n_components: 潜在因子数量
            learning_rate: 学习率
            regularization: 正则化参数
            iterations: 迭代次数
            batch_size: 批次大小
            random_state: 随机种子
        """
        super().__init__(n_components, random_state)
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.batch_size = batch_size
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', 
            item_col: str = 'product_id', neg_samples: int = 1) -> 'BPRMatrixFactorization':
        """
        训练BPR矩阵分解模型
        
        Args:
            ratings_data: 包含用户-物品交互的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            neg_samples: 每个正样本的负样本数量
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练BPR矩阵分解模型...")
        np.random.seed(self.random_state)
        
        # 创建用户和物品的映射
        unique_users = sorted(ratings_data[user_col].unique())
        unique_items = sorted(ratings_data[item_col].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # 为每个用户构建交互物品集合
        user_items = defaultdict(set)
        for _, row in ratings_data.iterrows():
            user_id = row[user_col]
            item_id = row[item_col]
            user_idx = self.user_to_idx[user_id]
            item_idx = self.item_to_idx[item_id]
            user_items[user_idx].add(item_idx)
        
        # 初始化因子矩阵
        self.user_factors = np.random.normal(scale=0.01, 
                                           size=(n_users, self.n_components))
        self.item_factors = np.random.normal(scale=0.01, 
                                           size=(n_items, self.n_components))
        
        # 训练循环
        logger.info(f"开始BPR训练，共{self.iterations}次迭代")
        
        for iteration in range(self.iterations):
            iter_start = time.time()
            
            # 生成训练样本
            train_samples = []
            
            for user_idx in range(n_users):
                if user_idx not in user_items:
                    continue
                
                # 获取用户交互的物品
                pos_items = list(user_items[user_idx])
                if not pos_items:
                    continue
                
                # 为每个正样本生成负样本
                for _ in range(len(pos_items) * neg_samples):
                    # 随机选择一个正样本
                    pos_item_idx = np.random.choice(pos_items)
                    
                    # 随机选择一个未交互的物品作为负样本
                    while True:
                        neg_item_idx = np.random.randint(0, n_items)
                        if neg_item_idx not in user_items[user_idx]:
                            break
                    
                    train_samples.append((user_idx, pos_item_idx, neg_item_idx))
            
            # 打乱样本
            np.random.shuffle(train_samples)
            
            # 批量训练
            total_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(train_samples), self.batch_size):
                batch = train_samples[i:i+self.batch_size]
                batch_loss = self._update_batch(batch)
                total_loss += batch_loss
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            logger.info(f"迭代 {iteration+1}/{self.iterations}, 平均损失: {avg_loss:.4f}, 耗时: {time.time() - iter_start:.2f}秒")
        
        self.trained = True
        logger.info("BPR矩阵分解模型训练完成")
        return self
    
    def _update_batch(self, batch: List[Tuple[int, int, int]]) -> float:
        """
        更新批次样本
        
        Args:
            batch: 批次样本，每个样本为(user_idx, pos_item_idx, neg_item_idx)元组
            
        Returns:
            批次损失
        """
        batch_loss = 0.0
        
        # 对批次中的每个样本进行更新
        for user_idx, pos_item_idx, neg_item_idx in batch:
            # 获取嵌入
            user_emb = self.user_factors[user_idx]
            pos_item_emb = self.item_factors[pos_item_idx]
            neg_item_emb = self.item_factors[neg_item_idx]
            
            # 计算预测分数
            pos_score = np.dot(user_emb, pos_item_emb)
            neg_score = np.dot(user_emb, neg_item_emb)
            
            # 计算BPR损失
            x = pos_score - neg_score
            sigmoid_x = 1.0 / (1.0 + np.exp(-x))
            loss = -np.log(sigmoid_x + 1e-10)
            batch_loss += loss
            
            # 计算梯度
            grad = (sigmoid_x - 1.0)
            
            # 更新用户嵌入
            user_grad = grad * (pos_item_emb - neg_item_emb) + self.regularization * user_emb
            self.user_factors[user_idx] -= self.learning_rate * user_grad
            
            # 更新正样本物品嵌入
            pos_item_grad = grad * user_emb + self.regularization * pos_item_emb
            self.item_factors[pos_item_idx] -= self.learning_rate * pos_item_grad
            
            # 更新负样本物品嵌入
            neg_item_grad = -grad * user_emb + self.regularization * neg_item_emb
            self.item_factors[neg_item_idx] -= self.learning_rate * neg_item_grad
        
        return batch_loss / len(batch)


class DeepMatrixFactorization(MatrixFactorization):
    """
    深度矩阵分解模型
    结合深度学习的非线性能力和矩阵分解的结构
    """
    
    def __init__(self, n_components: int = 50, hidden_layers: List[int] = None,
                 learning_rate: float = 0.001, batch_size: int = 256,
                 epochs: int = 10, random_state: int = 42):
        """
        初始化深度矩阵分解模型
        
        Args:
            n_components: 嵌入维度
            hidden_layers: 隐藏层维度列表
            learning_rate: 学习率
            batch_size: 批次大小
            epochs: 训练轮数
            random_state: 随机种子
        """
        super().__init__(n_components, random_state)
        self.hidden_layers = hidden_layers or [128, 64, 32]
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.model = None
    
    def fit(self, ratings_data: pd.DataFrame, user_col: str = 'user_id', 
            item_col: str = 'product_id', rating_col: str = 'rating') -> 'DeepMatrixFactorization':
        """
        训练深度矩阵分解模型
        
        Args:
            ratings_data: 包含用户-物品-评分的DataFrame
            user_col: 用户ID列名
            item_col: 物品ID列名
            rating_col: 评分列名
            
        Returns:
            训练好的模型实例
        """
        logger.info("开始训练深度矩阵分解模型...")
        tf.random.set_seed(self.random_state)
        
        # 创建用户和物品的映射
        unique_users = sorted(ratings_data[user_col].unique())
        unique_items = sorted(ratings_data[item_col].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # 准备训练数据
        user_indices = ratings_data[user_col].map(self.user_to_idx).values
        item_indices = ratings_data[item_col].map(self.item_to_idx).values
        ratings = ratings_data[rating_col].values
        
        # 构建深度矩阵分解模型
        self.model = self._build_model(n_users, n_items)
        
        # 训练模型
        history = self.model.fit(
            [user_indices, item_indices],
            ratings,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=0.1,
            shuffle=True
        )
        
        # 提取嵌入向量
        user_embedding_layer = self.model.get_layer('user_embedding')
        item_embedding_layer = self.model.get_layer('item_embedding')
        
        self.user_factors = user_embedding_layer.get_weights()[0]
        self.item_factors = item_embedding_layer.get_weights()[0]
        
        self.trained = True
        logger.info("深度矩阵分解模型训练完成")
        return self
    
    def _build_model(self, n_users: int, n_items: int) -> tf.keras.Model:
        """
        构建深度矩阵分解模型架构
        
        Args:
            n_users: 用户数量
            n_items: 物品数量
            
        Returns:
            构建好的模型
        """
        # 输入层
        user_input = layers.Input(shape=(1,), name='user_input')
        item_input = layers.Input(shape=(1,), name='item_input')
        
        # 嵌入层
        user_embedding = layers.Embedding(
            input_dim=n_users,
            output_dim=self.n_components,
            embeddings_initializer='he_normal',
            embeddings_regularizer=regularizers.l2(1e-6),
            name='user_embedding'
        )(user_input)
        
        item_embedding = layers.Embedding(
            input_dim=n_items,
            output_dim=self.n_components,
            embeddings_initializer='he_normal',
            embeddings_regularizer=regularizers.l2(1e-6),
            name='item_embedding'
        )(item_input)
        
        # 展平嵌入向量
        user_vec = layers.Flatten()(user_embedding)
        item_vec = layers.Flatten()(item_embedding)
        
        # 合并特征
        concat = layers.Concatenate()([user_vec, item_vec])
        
        # 深层网络
        x = concat
        for units in self.hidden_layers:
            x = layers.Dense(
                units=units,
                activation='relu',
                kernel_initializer='he_normal',
                kernel_regularizer=regularizers.l2(1e-6)
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
        
        # 输出层
        output = layers.Dense(1, kernel_initializer='he_normal')(x)
        
        # 构建模型
        model = models.Model(inputs=[user_input, item_input], outputs=output)
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return model