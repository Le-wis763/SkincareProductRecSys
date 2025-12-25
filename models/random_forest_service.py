#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
化妆品推荐系统 - RandomForest模型服务

提供基于RandomForest模型的推荐API服务，兼容现有前端调用格式。
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import json
import os  # 确保os模块在全局作用域导入
import pickle
import logging
from datetime import datetime
import threading
import uuid
from functools import wraps

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'random_forest_service.log')),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('random_forest_recommendation_service')

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局变量
model = None
scaler = None
preprocessed_df = None
feature_columns = None
category_mapping = None
brand_mapping = None
model_lock = threading.RLock()

# 配置
CONFIG = {
    'MODEL_PATH': os.environ.get('MODEL_PATH', os.path.join(os.path.dirname(__file__), 'random_forest_model.pkl')),
    'DATA_PATH': os.environ.get('DATA_PATH', os.path.join(os.path.dirname(__file__), '..', 'data', 'cosmatics dataset.csv')),
    'MAX_RECOMMENDATIONS': int(os.environ.get('MAX_RECOMMENDATIONS', '20')),
    'CACHE_SIZE': int(os.environ.get('CACHE_SIZE', '10000')),
    'API_TIMEOUT': int(os.environ.get('API_TIMEOUT', '60')),  # 秒
    'HOST': os.environ.get('HOST', '0.0.0.0'),
    'PORT': int(os.environ.get('PORT', '5001')),
}

# 预测缓存
_prediction_cache = {}
_cache_size = CONFIG['CACHE_SIZE']

# 缓存装饰器
def cached_prediction(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        data = request.get_json() or {}
        cache_key = json.dumps(data, sort_keys=True)
        
        # 检查缓存
        if cache_key in _prediction_cache:
            logger.debug(f"缓存命中: {cache_key}")
            return jsonify(_prediction_cache[cache_key])
        
        # 执行函数
        result = func(*args, **kwargs)
        
        # 如果是成功的响应，存入缓存
        if isinstance(result, tuple) and result[1] == 200:
            response_data = result[0].json
            if len(_prediction_cache) >= _cache_size:
                # 删除最旧的缓存项
                oldest_key = next(iter(_prediction_cache))
                del _prediction_cache[oldest_key]
            _prediction_cache[cache_key] = response_data
            logger.debug(f"缓存设置: {cache_key}")
        
        return result
    return wrapper

# 数据预处理函数
def preprocess_data(file_path):
    try:
        # 加载数据
        df = pd.read_csv(file_path)
        logger.info(f"成功加载数据集，路径: {file_path}，共包含 {len(df)} 个产品")
        
        # 重命名列名（如果需要）
        if 'Label' in df.columns:
            df = df.rename(columns={
                'Label': 'Category',
                'Rank': 'Rating'
            })
        
        # 创建成分计数特征
        df['Ingredient_Count'] = df['Ingredients'].apply(lambda x: len(str(x).split(',')))
        
        # 创建成分特征
        df['Has_Water'] = df['Ingredients'].apply(lambda x: 1 if 'water' in str(x).lower() else 0)
        df['Has_Glycerin'] = df['Ingredients'].apply(lambda x: 1 if 'glycerin' in str(x).lower() else 0)
        df['Has_Sodium'] = df['Ingredients'].apply(lambda x: 1 if 'sodium' in str(x).lower() else 0)
        df['Has_Acid'] = df['Ingredients'].apply(lambda x: 1 if 'acid' in str(x).lower() else 0)
        df['Has_Oil'] = df['Ingredients'].apply(lambda x: 1 if 'oil' in str(x).lower() else 0)
        
        # 确保必要的列存在
        required_columns = ['Category', 'Brand', 'Price', 'Rating', 'Ingredients']
        for col in required_columns:
            if col not in df.columns:
                logger.warning(f"警告: 数据集缺少必要列 '{col}'")
        
        return df
    except Exception as e:
        logger.error(f"数据预处理失败: {str(e)}")
        raise

# 准备预测特征函数
def prepare_prediction_features(product_data):
    try:
        features = {}
        
        # 类别特征映射
        features['Category'] = category_mapping.get(product_data.get('Category', ''), 0)
        features['Brand'] = brand_mapping.get(product_data.get('Brand', ''), 0)
        
        # 数值特征
        features['Price'] = float(product_data.get('Price', 0))
        features['Rating'] = float(product_data.get('Rating', 0))
        features['Ingredient_Count'] = float(product_data.get('Ingredient_Count', 0))
        features['Has_Water'] = float(product_data.get('Has_Water', 0))
        features['Has_Glycerin'] = float(product_data.get('Has_Glycerin', 0))
        features['Has_Sodium'] = float(product_data.get('Has_Sodium', 0))
        features['Has_Acid'] = float(product_data.get('Has_Acid', 0))
        features['Has_Oil'] = float(product_data.get('Has_Oil', 0))
        
        # 添加皮肤类型特征（如果存在）
        for skin_type in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
            if skin_type in product_data:
                features[skin_type] = float(product_data[skin_type])
            else:
                features[skin_type] = 0.0
        
        return features
    except Exception as e:
        logger.error(f"准备特征失败: {str(e)}")
        raise

# 训练或加载RandomForest模型
def load_or_train_model():
    global model, scaler, feature_columns, category_mapping, brand_mapping
    
    try:
        # 首先尝试加载已训练的模型
        if os.path.exists(CONFIG['MODEL_PATH']):
            logger.info(f"尝试加载现有模型: {CONFIG['MODEL_PATH']}")
            with open(CONFIG['MODEL_PATH'], 'rb') as f:
                model_data = pickle.load(f)
                model = model_data['model']
                scaler = model_data['scaler']
                feature_columns = model_data['feature_columns']
                category_mapping = model_data['category_mapping']
                brand_mapping = model_data['brand_mapping']
            logger.info("模型加载成功")
        else:
            # 如果没有现有模型，则训练一个新模型
            logger.info("未找到现有模型，开始训练新模型...")
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            
            # 加载数据
            df = preprocessed_df.copy()
            
            # 准备特征
            category_mapping = {cat: i for i, cat in enumerate(df['Category'].unique())}
            brand_mapping = {brand: i for i, brand in enumerate(df['Brand'].unique())}
            
            # 创建特征矩阵
            feature_list = []
            for _, product in df.iterrows():
                features = prepare_prediction_features(product.to_dict())
                feature_list.append(features)
            
            features_df = pd.DataFrame(feature_list)
            
            # 定义X和y（这里使用Rating作为目标，大于4的为正例）
            feature_columns = features_df.columns.tolist()
            X = features_df[feature_columns].values
            y = (df['Rating'] >= 4).astype(int).values
            
            # 数据分割
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # 特征缩放
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 训练RandomForest模型
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            # 评估模型
            train_score = model.score(X_train_scaled, y_train)
            test_score = model.score(X_test_scaled, y_test)
            logger.info(f"模型训练完成 - 训练集准确率: {train_score:.4f}, 测试集准确率: {test_score:.4f}")
            
            # 保存模型
            model_dir = os.path.dirname(CONFIG['MODEL_PATH'])
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)
            
            model_data = {
                'model': model,
                'scaler': scaler,
                'feature_columns': feature_columns,
                'category_mapping': category_mapping,
                'brand_mapping': brand_mapping
            }
            
            with open(CONFIG['MODEL_PATH'], 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"模型已保存到: {CONFIG['MODEL_PATH']}")
        
        return True
    except Exception as e:
        logger.error(f"加载或训练模型失败: {str(e)}")
        return False

# 初始化服务
def initialize_service():
    global preprocessed_df, category_mapping, brand_mapping
    
    try:
        # 加载和预处理数据
        preprocessed_df = preprocess_data(CONFIG['DATA_PATH'])
        
        # 创建映射（即使还没加载模型）
        category_mapping = {cat: i for i, cat in enumerate(preprocessed_df['Category'].unique())}
        brand_mapping = {brand: i for i, brand in enumerate(preprocessed_df['Brand'].unique())}
        
        # 加载或训练模型
        success = load_or_train_model()
        
        if success:
            logger.info("服务初始化成功!")
            logger.info(f"类别数量: {len(category_mapping)}")
            logger.info(f"品牌数量: {len(brand_mapping)}")
            return True
        else:
            logger.error("服务初始化失败")
            return False
    except Exception as e:
        logger.error(f"初始化服务时出错: {str(e)}")
        return False

# 健康检查端点
@app.route('/api/health', methods=['GET'])
def health_check():
    global model, preprocessed_df
    
    status = {
        'status': 'healthy' if (model is not None and preprocessed_df is not None) else 'unhealthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'data_loaded': preprocessed_df is not None,
        'data_count': len(preprocessed_df) if preprocessed_df is not None else 0,
        'version': '1.0.0'
    }
    
    return jsonify(status), 200

# 预测单个用户的推荐（兼容原有API格式）
@app.route('/api/v1/predict', methods=['POST'])
@cached_prediction
def predict_single():
    try:
        if model is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        # 获取请求数据
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': '请求体不能为空'
            }), 400
        
        # 这里我们需要基于用户特征和产品数据进行推荐
        # 为了简化，我们假设用户的皮肤类型会影响产品推荐
        user_features = data
        
        # 获取推荐产品
        recommendations = get_recommendations_for_user(user_features, limit=10)
        
        # 选择第一个产品的推荐分数作为预测结果
        if recommendations:
            prediction_score = recommendations[0]['score']
        else:
            prediction_score = 0.0
        
        response = {
            'status': 'success',
            'data': {
                'prediction': [prediction_score],
                'confidence': float(prediction_score),
                'user_features': user_features,
                'timestamp': datetime.now().isoformat()
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"预测API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}'
        }), 500

# 批量预测端点
@app.route('/api/v1/batch_predict', methods=['POST'])
def predict_batch():
    try:
        if model is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        # 获取请求数据
        data = request.get_json()
        if not data or 'instances' not in data:
            return jsonify({
                'status': 'error',
                'message': '请求体必须包含instances字段'
            }), 400
        
        instances = data['instances']
        if not isinstance(instances, list):
            return jsonify({
                'status': 'error',
                'message': 'instances必须是列表格式'
            }), 400
        
        # 限制批量大小
        if len(instances) > 1000:
            return jsonify({
                'status': 'error',
                'message': '批量大小不能超过1000'
            }), 400
        
        # 处理每个实例
        predictions = []
        for idx, instance in enumerate(instances):
            try:
                # 获取推荐
                recommendations = get_recommendations_for_user(instance, limit=1)
                prediction_score = recommendations[0]['score'] if recommendations else 0.0
                
                predictions.append({
                    'index': idx,
                    'prediction': [prediction_score],
                    'confidence': float(prediction_score),
                    'user_features': instance
                })
            except Exception as e:
                logger.error(f"处理实例 {idx} 失败: {str(e)}")
                predictions.append({
                    'index': idx,
                    'prediction': [0.0],
                    'confidence': 0.0,
                    'user_features': instance
                })
        
        response = {
            'status': 'success',
            'data': {
                'predictions': predictions,
                'total_predictions': len(predictions),
                'timestamp': datetime.now().isoformat()
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"批量预测API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}'
        }), 500

# 产品推荐端点（兼容原有API格式）
@app.route('/api/v1/product_recommendations', methods=['POST'])
@cached_prediction
def get_product_recommendations():
    try:
        if model is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        # 获取请求数据
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': '请求体不能为空'
            }), 400
        
        # 获取用户特征和推荐数量
        user_features = data.get('user_features', {})
        product_id = data.get('product_id')  # 可以用于基于产品的推荐
        num_recommendations = data.get('num_recommendations', 10)
        num_recommendations = min(num_recommendations, CONFIG['MAX_RECOMMENDATIONS'])
        
        if not user_features:
            return jsonify({
                'status': 'error',
                'message': '缺少user_features字段'
            }), 400
        
        # 获取推荐
        recommendations = get_recommendations_for_user(user_features, limit=num_recommendations)
        
        # 修改返回格式以匹配前端期望
        response = {
            'recommendations': recommendations,
            'status': 'success',
            'total_recommendations': len(recommendations)
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"产品推荐API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}'
        }), 500

# 简单推荐API端点（兼容前端直接调用）
@app.route('/api/recommend', methods=['POST'])
@cached_prediction
def recommend_products():
    try:
        if model is None:
            return jsonify({'error': '模型未加载'}), 503
        
        data = request.json
        user_skin_types = data.get('skinTypes', [])
        category = data.get('category', None)
        limit = data.get('limit', 10)
        
        # 构建用户特征
        user_features = {
            'skinTypes': user_skin_types,
            'category': category
        }
        
        # 获取推荐
        recommendations = get_recommendations_for_user(user_features, limit=limit)
        
        return jsonify({
            'recommendations': recommendations,
            'total': len(recommendations)
        })
        
    except Exception as e:
        logger.error(f"推荐失败: {str(e)}")
        return jsonify({'error': str(e)}), 500

# 为用户生成推荐的核心函数
def get_recommendations_for_user(user_features, limit=10):
    try:
        filtered_products = preprocessed_df.copy()
        
        # 如果指定了类别，进行筛选
        if 'category' in user_features and user_features['category']:
            filtered_products = filtered_products[filtered_products['Category'] == user_features['category']]
        
        # 获取用户皮肤类型
        user_skin_types = user_features.get('skinTypes', [])
        
        scores = []
        for idx, product in filtered_products.iterrows():
            try:
                # 准备特征
                product_features = prepare_prediction_features(product.to_dict())
                
                # 转换为特征向量
                feature_vector = [product_features[col] for col in feature_columns]
                feature_vector = np.array(feature_vector).reshape(1, -1)
                
                # 应用特征缩放
                if scaler:
                    feature_vector = scaler.transform(feature_vector)
                
                # 使用RandomForest预测
                if model:
                    prediction = model.predict_proba(feature_vector)[0]
                    base_score = prediction[1]  # 获取正类概率
                else:
                    base_score = 0.0
                
                # 根据皮肤类型调整分数
                skin_type_bonus = 0
                for skin_type in user_skin_types:
                    if skin_type in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
                        # 检查产品是否适用于该皮肤类型
                        # 这里使用简单的启发式方法，实际应用中应该有更精确的匹配
                        product_text = f"{product.get('Ingredients', '')} {product.get('Category', '')}".lower()
                        if skin_type.lower() in product_text:
                            skin_type_bonus += 0.15  # 增加15%的分数
                
                # 考虑用户年龄和收入因素（如果提供）
                age_factor = 1.0
                if 'age' in user_features:
                    age = user_features['age']
                    # 简单的年龄偏好调整
                    if age < 25:
                        age_factor = 1.2  # 年轻人可能更喜欢某些产品
                    elif age > 50:
                        age_factor = 1.1  # 年龄较大的用户可能有不同偏好
                
                # 最终分数
                final_score = min(base_score + skin_type_bonus, 1.0) * age_factor
                
                # 添加到分数列表
                scores.append((idx, final_score, product))
                
            except Exception as e:
                logger.error(f"计算产品 {product.get('Name', 'Unknown')} 分数失败: {str(e)}")
                scores.append((idx, 0, product))
        
        # 排序并返回前N个推荐
        scores.sort(key=lambda x: x[1], reverse=True)
        top_products = scores[:limit]
        
        # 格式化结果
        recommendations = []
        for idx, score, product in top_products:
            # 提取适用的皮肤类型
            applicable_skin_types = []
            product_text = f"{product.get('Ingredients', '')} {product.get('Category', '')}".lower()
            
            for skin_type in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
                if skin_type.lower() in product_text:
                    applicable_skin_types.append(skin_type)
            
            recommendations.append({
                'id': str(product.get('Name', idx)),
                'name': product.get('Name', 'Unknown'),
                'brand': product.get('Brand', 'Unknown'),
                'price': float(product.get('Price', 0)),
                'rating': float(product.get('Rating', 0)),
                'category': product.get('Category', 'Unknown'),
                'ingredients': product.get('Ingredients', ''),
                'skinTypes': applicable_skin_types,
                'score': float(score)
            })
        
        return recommendations
        
    except Exception as e:
        logger.error(f"生成推荐失败: {str(e)}")
        return []

# 清除缓存端点
@app.route('/api/v1/model/clear_cache', methods=['POST'])
def clear_cache():
    global _prediction_cache
    _prediction_cache.clear()
    return jsonify({
        'status': 'success',
        'message': '缓存已清除',
        'timestamp': datetime.now().isoformat()
    }), 200

# 主函数
if __name__ == "__main__":
    print("启动RandomForest推荐服务...")
    success = initialize_service()
    
    if success:
        host = CONFIG['HOST']
        port = CONFIG['PORT']
        print(f"服务启动在 http://{host}:{port}")
        # 禁用调试模式以提高稳定性
        app.run(host=host, port=port, debug=False, threaded=True)
    else:
        print("服务启动失败")