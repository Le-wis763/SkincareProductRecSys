#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
化妆品推荐系统API服务

提供RESTful API接口，用于获取化妆品推荐结果。
适配微服务架构，支持容器化部署。
"""

from flask import Flask, request, jsonify
import numpy as np
import os
import sys
import logging
import json
from datetime import datetime
import threading
import time
import redis
from pymongo import MongoClient
import socket
import uuid
from functools import wraps
import traceback

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入我们的模型和数据处理模块
try:
    from models.embedding_mlp_model import EmbeddingMLPModel
    from models.cosmetics_data_processor import preprocess_cosmetics_data, load_cosmetics_data
    from models.product_detail_and_recommendations import ProductDetailAndRecommendations
    from models.model_optimization import optimize_embedding_mlp_model
    from models.ab_testing import ModelVariantSelector, ABTestManager
    module_imported = True
except ImportError as e:
    print(f"警告: 无法导入某些模块: {e}")
    module_imported = False

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'api_service.log')),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('cosmetics_recommendation_api')

# 创建Flask应用
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False  # 支持中文输出

# 服务标识
SERVICE_ID = str(uuid.uuid4())[:8]
HOSTNAME = socket.gethostname()

# 从环境变量读取配置
CONFIG = {
    'DEFAULT_MODEL_PATH': os.environ.get('MODEL_PATH', os.path.join(os.path.dirname(__file__), 'models', 'best_cosmetics_model.keras')),
    'DEFAULT_BATCH_SIZE': int(os.environ.get('BATCH_SIZE', '64')),
    'CACHE_SIZE': int(os.environ.get('CACHE_SIZE', '10000')),
    'API_TIMEOUT': int(os.environ.get('API_TIMEOUT', '60')),  # 秒
    'MAX_RECOMMENDATIONS': int(os.environ.get('MAX_RECOMMENDATIONS', '20')),
    'MODEL_WARMUP_SAMPLES': int(os.environ.get('MODEL_WARMUP_SAMPLES', '5')),
    'REDIS_HOST': os.environ.get('REDIS_HOST', 'redis'),
    'REDIS_PORT': int(os.environ.get('REDIS_PORT', '6379')),
    'MONGO_HOST': os.environ.get('MONGO_HOST', 'mongodb'),
    'MONGO_PORT': int(os.environ.get('MONGO_PORT', '27017')),
    'MONGO_DB': os.environ.get('MONGO_DB', 'cosmetics_recommender'),
    'ENVIRONMENT': os.environ.get('FLASK_ENV', 'development'),
    'DATA_PATH': os.environ.get('DATA_PATH', os.path.join(os.path.dirname(__file__), 'data')),
    'AB_EXPERIMENTS_DIR': os.environ.get('EXPERIMENTS_DIR', './ab_experiments')
}

# 全局变量
model_instance = None
product_detail_recommender = None
model_loaded = False
model_lock = threading.RLock()

# Redis连接
redis_client = None

# MongoDB连接
mongo_client = None
mongo_db = None

# A/B测试组件
ab_test_manager = None
model_variant_selector = None

# 服务状态
SERVICE_STATUS = {
    'initialized': False,
    'redis_connected': False,
    'mongodb_connected': False,
    'model_loaded': False,
    'ab_test_ready': False,
    'start_time': datetime.now().isoformat(),
    'request_count': 0,
    'error_count': 0
}


def connect_redis():
    """
    连接Redis缓存服务
    """
    global redis_client, SERVICE_STATUS
    
    try:
        logger.info(f"尝试连接Redis: {CONFIG['REDIS_HOST']}:{CONFIG['REDIS_PORT']}")
        redis_client = redis.Redis(
            host=CONFIG['REDIS_HOST'],
            port=CONFIG['REDIS_PORT'],
            decode_responses=True,
            socket_connect_timeout=5
        )
        # 测试连接
        redis_client.ping()
        SERVICE_STATUS['redis_connected'] = True
        logger.info("Redis连接成功")
        return True
    except Exception as e:
        logger.error(f"Redis连接失败: {e}")
        SERVICE_STATUS['redis_connected'] = False
        return False


def connect_mongodb():
    """
    连接MongoDB数据库服务
    """
    global mongo_client, mongo_db, SERVICE_STATUS
    
    try:
        logger.info(f"尝试连接MongoDB: {CONFIG['MONGO_HOST']}:{CONFIG['MONGO_PORT']}")
        mongo_client = MongoClient(
            host=CONFIG['MONGO_HOST'],
            port=CONFIG['MONGO_PORT'],
            serverSelectionTimeoutMS=5000
        )
        # 测试连接
        mongo_client.server_info()
        mongo_db = mongo_client[CONFIG['MONGO_DB']]
        SERVICE_STATUS['mongodb_connected'] = True
        logger.info("MongoDB连接成功")
        return True
    except Exception as e:
        logger.error(f"MongoDB连接失败: {e}")
        SERVICE_STATUS['mongodb_connected'] = False
        return False


def init_ab_testing():
    """
    初始化A/B测试组件
    """
    global ab_test_manager, model_variant_selector, SERVICE_STATUS
    
    try:
        logger.info(f"初始化A/B测试组件，实验目录: {CONFIG['AB_EXPERIMENTS_DIR']}")
        ab_test_manager = ABTestManager(CONFIG['AB_EXPERIMENTS_DIR'])
        model_variant_selector = ModelVariantSelector(ab_test_manager)
        SERVICE_STATUS['ab_test_ready'] = True
        logger.info("A/B测试组件初始化成功")
        return True
    except Exception as e:
        logger.error(f"A/B测试组件初始化失败: {e}")
        SERVICE_STATUS['ab_test_ready'] = False
        return False


def redis_cache_key(prefix, data):
    """
    生成Redis缓存键
    """
    # 将数据转换为有序的JSON字符串，确保相同内容生成相同的键
    sorted_data = json.dumps(data, sort_keys=True)
    return f"{prefix}:{hash(sorted_data)}"


def cached_prediction(func):
    """
    预测结果缓存装饰器
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not SERVICE_STATUS['redis_connected'] or not redis_client:
            return func(*args, **kwargs)
        
        # 获取请求数据
        data = request.get_json() or {}
        cache_key = redis_cache_key("prediction", data)
        
        try:
            # 尝试从缓存获取结果
            cached_result = redis_client.get(cache_key)
            if cached_result:
                logger.debug(f"缓存命中: {cache_key}")
                return json.loads(cached_result)
        except Exception as e:
            logger.warning(f"缓存读取失败: {e}")
        
        # 执行原始函数
        result = func(*args, **kwargs)
        
        # 将结果存入缓存（只缓存成功的响应）
        if isinstance(result, tuple) and len(result) == 2:
            response_data, status_code = result
            if status_code == 200:
                try:
                    redis_client.setex(
                        cache_key,
                        3600,  # 缓存1小时
                        json.dumps(response_data, ensure_ascii=False)
                    )
                    logger.debug(f"缓存设置: {cache_key}")
                except Exception as e:
                    logger.warning(f"缓存设置失败: {e}")
        
        return result
    return wrapper


def log_request_middleware():
    """
    请求日志中间件
    """
    @app.before_request
    def before_request():
        SERVICE_STATUS['request_count'] += 1
        app.logger.info(f"请求: {request.method} {request.path}")
        
    @app.after_request
    def after_request(response):
        app.logger.info(f"响应: {request.path} - 状态码: {response.status_code}")
        return response


log_request_middleware()


def load_model(model_path=None):
    """
    加载推荐模型
    
    Args:
        model_path: 模型路径
        
    Returns:
        加载成功返回True，否则返回False
    """
    global model_instance, model_loaded, product_detail_recommender, SERVICE_STATUS
    
    with model_lock:
        try:
            # 如果模型已加载，直接返回
            if model_loaded and model_instance is not None:
                logger.info("模型已经加载，无需重复加载")
                return True
            
            # 使用默认路径或提供的路径
            if model_path is None:
                model_path = CONFIG['DEFAULT_MODEL_PATH']
            
            logger.info(f"开始加载模型，路径: {model_path}")
            
            # 创建并加载模型
            model = EmbeddingMLPModel()
            model.load_model(model_path)
            
            # 设置缓存大小
            model.set_cache_size(CONFIG['CACHE_SIZE'])
            
            # 初始化产品详情和推荐器
            try:
                product_detail_recommender = ProductDetailAndRecommendations(
                    model=model,
                    max_recommendations=CONFIG['MAX_RECOMMENDATIONS']
                )
                logger.info("产品详情和推荐器初始化成功")
            except Exception as e:
                logger.error(f"产品详情和推荐器初始化失败: {e}")
                # 即使推荐器初始化失败，模型仍然可用
            
            # 模型预热
            try:
                warmup_model(model)
                logger.info("模型预热完成")
            except Exception as e:
                logger.warning(f"模型预热失败，但不影响模型使用: {e}")
            
            # 更新全局变量
            model_instance = model
            model_loaded = True
            SERVICE_STATUS['model_loaded'] = True
            
            # 如果A/B测试组件已初始化，注册默认模型
            if SERVICE_STATUS['ab_test_ready'] and model_variant_selector:
                try:
                    model_variant_selector.register_model(
                        "default_experiment", 
                        "control", 
                        model
                    )
                    logger.info("默认模型已注册到A/B测试框架")
                except Exception as e:
                    logger.warning(f"注册模型到A/B测试框架失败: {e}")
            
            logger.info("模型加载成功")
            return True
            
        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            logger.error(traceback.format_exc())
            model_loaded = False
            SERVICE_STATUS['model_loaded'] = False
            return False


def warmup_model(model):
    """
    模型预热，避免冷启动延迟
    
    Args:
        model: 模型实例
    """
    # 创建一些随机的预热数据
    for i in range(CONFIG['MODEL_WARMUP_SAMPLES']):
        warmup_data = {
            'gender': np.random.choice(['Male', 'Female']),
            'age_group': np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+']),
            'location': np.random.choice(['North', 'South', 'East', 'West']),
            'age': np.random.randint(18, 70),
            'income': int(np.random.normal(50000, 20000)),
            'spending_score': np.random.randint(1, 100)
        }
        # 执行预测
        try:
            model.predict_with_loaded_model(warmup_data, use_cache=False)
        except Exception as e:
            logger.warning(f"预热预测失败: {e}")


@app.route('/api/v1/health', methods=['GET'])
def health_check():
    """
    健康检查端点
    提供详细的服务状态信息
    """
    # 检查各组件连接状态
    if redis_client:
        try:
            redis_client.ping()
            SERVICE_STATUS['redis_connected'] = True
        except:
            SERVICE_STATUS['redis_connected'] = False
    
    if mongo_client:
        try:
            mongo_client.server_info()
            SERVICE_STATUS['mongodb_connected'] = True
        except:
            SERVICE_STATUS['mongodb_connected'] = False
    
    # 构建健康状态响应
    health_status = {
        'status': 'healthy' if (
            SERVICE_STATUS['redis_connected'] and 
            SERVICE_STATUS['model_loaded']
        ) else 'degraded' if SERVICE_STATUS['model_loaded'] else 'unhealthy',
        'service_id': SERVICE_ID,
        'hostname': HOSTNAME,
        'environment': CONFIG['ENVIRONMENT'],
        'timestamp': datetime.now().isoformat(),
        'version': '2.0.0',
        'uptime_seconds': int((datetime.now() - datetime.fromisoformat(SERVICE_STATUS['start_time'])).total_seconds()),
        'components': {
            'model': {
                'status': 'online' if SERVICE_STATUS['model_loaded'] else 'offline',
                'model_path': CONFIG['DEFAULT_MODEL_PATH']
            },
            'redis': {
                'status': 'connected' if SERVICE_STATUS['redis_connected'] else 'disconnected',
                'host': CONFIG['REDIS_HOST'],
                'port': CONFIG['REDIS_PORT']
            },
            'mongodb': {
                'status': 'connected' if SERVICE_STATUS['mongodb_connected'] else 'disconnected',
                'host': CONFIG['MONGO_HOST'],
                'port': CONFIG['MONGO_PORT'],
                'database': CONFIG['MONGO_DB']
            },
            'ab_testing': {
                'status': 'ready' if SERVICE_STATUS['ab_test_ready'] else 'not_ready'
            }
        },
        'metrics': {
            'request_count': SERVICE_STATUS['request_count'],
            'error_count': SERVICE_STATUS['error_count']
        },
        'config': {
            'cache_size': CONFIG['CACHE_SIZE'],
            'max_recommendations': CONFIG['MAX_RECOMMENDATIONS'],
            'batch_size': CONFIG['DEFAULT_BATCH_SIZE']
        }
    }
    
    # 根据服务状态设置HTTP状态码
    if health_status['status'] == 'healthy':
        status_code = 200
    elif health_status['status'] == 'degraded':
        status_code = 206
    else:
        status_code = 503
    
    return jsonify(health_status), status_code


@app.route('/api/v1/metrics', methods=['GET'])
def get_metrics():
    """
    获取服务指标
    """
    metrics = {
        'service_id': SERVICE_ID,
        'timestamp': datetime.now().isoformat(),
        'request_count': SERVICE_STATUS['request_count'],
        'error_count': SERVICE_STATUS['error_count'],
        'uptime_seconds': int((datetime.now() - datetime.fromisoformat(SERVICE_STATUS['start_time'])).total_seconds())
    }
    
    # 如果Redis可用，获取缓存统计
    if SERVICE_STATUS['redis_connected'] and redis_client:
        try:
            metrics['cache_stats'] = {
                'keys': redis_client.dbsize(),
                'memory_used': redis_client.info('memory')['used_memory_human']
            }
        except Exception as e:
            logger.warning(f"获取Redis指标失败: {e}")
    
    return jsonify(metrics), 200


@app.route('/api/v1/load_model', methods=['POST'])
def api_load_model():
    """
    加载模型API
    """
    try:
        data = request.get_json() or {}
        model_path = data.get('model_path')
        
        success = load_model(model_path)
        
        if success:
            # 记录到MongoDB
            if SERVICE_STATUS['mongodb_connected'] and mongo_db:
                try:
                    mongo_db.model_loads.insert_one({
                        'timestamp': datetime.now().isoformat(),
                        'model_path': model_path or CONFIG['DEFAULT_MODEL_PATH'],
                        'success': True,
                        'service_id': SERVICE_ID
                    })
                except Exception as e:
                    logger.warning(f"记录模型加载到MongoDB失败: {e}")
            
            return jsonify({
                'status': 'success',
                'message': '模型加载成功',
                'model_path': model_path or CONFIG['DEFAULT_MODEL_PATH'],
                'service_id': SERVICE_ID
            }), 200
        else:
            SERVICE_STATUS['error_count'] += 1
            return jsonify({
                'status': 'error',
                'message': '模型加载失败，请检查日志获取详细信息',
                'service_id': SERVICE_ID
            }), 500
            
    except Exception as e:
        logger.error(f"加载模型API错误: {str(e)}")
        logger.error(traceback.format_exc())
        SERVICE_STATUS['error_count'] += 1
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}',
            'service_id': SERVICE_ID
        }), 500


@app.route('/api/v1/predict', methods=['POST'])
@cached_prediction
@ab_test_model_selection
def predict_single():
    """
    单个推荐预测API
    """
    start_time = time.time()
    
    try:
        # 检查模型是否已加载
        if not model_loaded or model_instance is None:
            logger.warning("模型未加载，尝试自动加载默认模型")
            success = load_model()
            if not success:
                return jsonify({
                    'status': 'error',
                    'message': '模型未加载且自动加载失败'
                }), 503
        
        # 获取请求数据
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': '请求体不能为空'
            }), 400
        
        # 参数验证
        required_fields = ['gender', 'age', 'location', 'spending_score']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'status': 'error',
                'message': f'缺少必要字段: {missing_fields}'
            }), 400
        
        # 自动生成年龄组
        if 'age_group' not in data:
            age = int(data['age'])
            if age < 18:
                data['age_group'] = 'Under 18'
            elif age <= 24:
                data['age_group'] = '18-24'
            elif age <= 34:
                data['age_group'] = '25-34'
            elif age <= 44:
                data['age_group'] = '35-44'
            elif age <= 54:
                data['age_group'] = '45-54'
            else:
                data['age_group'] = '55+'
        
        # 确保收入字段存在
        if 'income' not in data:
            data['income'] = 50000  # 默认值
        
        # 执行预测
        with model_lock:
            prediction_result = model_instance.predict_with_loaded_model(data, use_cache=True)
        
        # 格式化结果
        if isinstance(prediction_result, np.ndarray):
            prediction_result = prediction_result.tolist()
        
        response = {
            'status': 'success',
            'data': {
                'prediction': prediction_result,
                'confidence': float(prediction_result[0]) if isinstance(prediction_result, list) else float(prediction_result),
                'user_features': data,
                'timestamp': datetime.now().isoformat()
            },
            'processing_time': f"{time.time() - start_time:.4f}s",
            'cache_used': True
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"预测API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}',
            'processing_time': f"{time.time() - start_time:.4f}s"
        }), 500


@app.route('/api/v1/batch_predict', methods=['POST'])
def predict_batch():
    """
    批量推荐预测API
    """
    start_time = time.time()
    
    try:
        # 检查模型是否已加载
        if not model_loaded or model_instance is None:
            logger.warning("模型未加载，尝试自动加载默认模型")
            success = load_model()
            if not success:
                return jsonify({
                    'status': 'error',
                    'message': '模型未加载且自动加载失败'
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
        
        # 限制批量大小，防止资源滥用
        if len(instances) > 1000:
            return jsonify({
                'status': 'error',
                'message': '批量大小不能超过1000'
            }), 400
        
        # 参数验证和预处理
        processed_instances = []
        for idx, instance in enumerate(instances):
            # 验证必要字段
            required_fields = ['gender', 'age', 'location', 'spending_score']
            missing_fields = [field for field in required_fields if field not in instance]
            if missing_fields:
                return jsonify({
                    'status': 'error',
                    'message': f'实例 {idx} 缺少必要字段: {missing_fields}'
                }), 400
            
            # 自动生成年龄组
            if 'age_group' not in instance:
                age = int(instance['age'])
                if age < 18:
                    instance['age_group'] = 'Under 18'
                elif age <= 24:
                    instance['age_group'] = '18-24'
                elif age <= 34:
                    instance['age_group'] = '25-34'
                elif age <= 44:
                    instance['age_group'] = '35-44'
                elif age <= 54:
                    instance['age_group'] = '45-54'
                else:
                    instance['age_group'] = '55+'
            
            # 确保收入字段存在
            if 'income' not in instance:
                instance['income'] = 50000  # 默认值
            
            processed_instances.append(instance)
        
        # 获取批处理大小参数
        batch_size = data.get('batch_size', CONFIG['DEFAULT_BATCH_SIZE'])
        use_cache = data.get('use_cache', True)
        
        # 执行批量预测
        with model_lock:
            predictions = model_instance.batch_predict_with_loaded_model(
                processed_instances, 
                batch_size=batch_size,
                use_cache=use_cache
            )
        
        # 格式化结果
        formatted_predictions = []
        for idx, pred in enumerate(predictions):
            if isinstance(pred, np.ndarray):
                pred = pred.tolist()
            formatted_predictions.append({
                'index': idx,
                'prediction': pred,
                'confidence': float(pred[0]) if isinstance(pred, list) else float(pred),
                'user_features': processed_instances[idx]
            })
        
        response = {
            'status': 'success',
            'data': {
                'predictions': formatted_predictions,
                'total_predictions': len(formatted_predictions),
                'timestamp': datetime.now().isoformat()
            },
            'processing_time': f"{time.time() - start_time:.4f}s",
            'batch_size': batch_size,
            'use_cache': use_cache
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"批量预测API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}',
            'processing_time': f"{time.time() - start_time:.4f}s"
        }), 500


@app.route('/api/v1/product_recommendations', methods=['POST'])
@ab_test_model_selection
def get_product_recommendations():
    """
    获取产品推荐API
    """
    start_time = time.time()
    
    try:
        # 检查模型和推荐器是否已加载
        if not model_loaded or model_instance is None:
            logger.warning("模型未加载，尝试自动加载默认模型")
            success = load_model()
            if not success:
                return jsonify({
                    'status': 'error',
                    'message': '模型未加载且自动加载失败'
                }), 503
        
        # 检查产品推荐器
        if product_detail_recommender is None:
            logger.warning("产品推荐器未初始化，使用简化版推荐")
            # 如果推荐器未初始化，使用基本预测
            return predict_single()
        
        # 获取请求数据
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': '请求体不能为空'
            }), 400
        
        # 获取用户特征和可选的产品ID
        user_features = data.get('user_features')
        product_id = data.get('product_id')
        
        # 验证用户特征
        if not user_features:
            return jsonify({
                'status': 'error',
                'message': '缺少user_features字段'
            }), 400
        
        # 自动生成年龄组
        if 'age_group' not in user_features and 'age' in user_features:
            age = int(user_features['age'])
            if age < 18:
                user_features['age_group'] = 'Under 18'
            elif age <= 24:
                user_features['age_group'] = '18-24'
            elif age <= 34:
                user_features['age_group'] = '25-34'
            elif age <= 44:
                user_features['age_group'] = '35-44'
            elif age <= 54:
                user_features['age_group'] = '45-54'
            else:
                user_features['age_group'] = '55+'
        
        # 获取推荐数量参数
        num_recommendations = data.get('num_recommendations', 10)
        num_recommendations = min(num_recommendations, CONFIG['MAX_RECOMMENDATIONS'])  # 限制最大值
        
        # 执行推荐
        with model_lock:
            recommendations = product_detail_recommender.get_recommendations(
                user_features=user_features,
                product_id=product_id,
                num_recommendations=num_recommendations
            )
        
        response = {
            'status': 'success',
            'data': {
                'recommendations': recommendations,
                'total_recommendations': len(recommendations),
                'user_features': user_features,
                'timestamp': datetime.now().isoformat()
            },
            'processing_time': f"{time.time() - start_time:.4f}s"
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"产品推荐API错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}',
            'processing_time': f"{time.time() - start_time:.4f}s"
        }), 500


@app.route('/api/v1/model/stats', methods=['GET'])
def get_model_stats():
    """
    获取模型状态和统计信息API
    """
    try:
        if not model_loaded or model_instance is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        # 收集模型统计信息
        stats = {
            'model_loaded': model_loaded,
            'cache_size': len(model_instance._prediction_cache) if hasattr(model_instance, '_prediction_cache') else 0,
            'max_cache_size': model_instance._cache_size if hasattr(model_instance, '_cache_size') else 0,
            'categorical_features': model_instance.categorical_features,
            'numeric_features': model_instance.numeric_features,
            'num_classes': model_instance.num_classes
        }
        
        return jsonify({
            'status': 'success',
            'data': stats,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"获取模型统计信息错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}'
        }), 500


@app.route('/api/v1/model/clear_cache', methods=['POST'])
def clear_model_cache():
    """
    清除模型缓存API
    """
    try:
        if not model_loaded or model_instance is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        with model_lock:
            if hasattr(model_instance, 'clear_prediction_cache'):
                model_instance.clear_prediction_cache()
                return jsonify({
                    'status': 'success',
                    'message': '缓存已清除',
                    'timestamp': datetime.now().isoformat()
                }), 200
            else:
                return jsonify({
                    'status': 'error',
                    'message': '模型不支持缓存功能'
                }), 400
                
    except Exception as e:
        logger.error(f"清除缓存错误: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'API错误: {str(e)}'
        }), 500


# A/B测试模型选择装饰器
def ab_test_model_selection(func):
    """
    A/B测试模型选择装饰器
    根据用户ID或会话ID选择合适的模型变体
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not SERVICE_STATUS['ab_test_ready'] or not model_variant_selector:
            return func(*args, **kwargs)
        
        # 获取请求数据
        data = request.get_json() or {}
        user_id = data.get('user_id') or data.get('session_id') or str(uuid.uuid4())
        
        try:
            # 为用户选择模型变体
            selected_model = model_variant_selector.select_model_for_user(
                "default_experiment", 
                user_id,
                fallback_model=model_instance
            )
            
            # 如果选择了不同的模型，使用它替代默认模型
            if selected_model and selected_model != model_instance:
                logger.debug(f"为用户 {user_id} 选择了A/B测试模型变体")
                # 保存原始模型
                original_model = model_instance
                try:
                    # 临时替换模型实例
                    global model_instance
                    model_instance = selected_model
                    # 调用原始函数
                    return func(*args, **kwargs)
                finally:
                    # 恢复原始模型
                    model_instance = original_model
        except Exception as e:
            logger.warning(f"A/B测试模型选择失败: {e}")
        
        # 如果A/B测试出现问题，使用默认模型
        return func(*args, **kwargs)
    return wrapper


@app.route('/api/v1/model/set_cache_size', methods=['POST'])
def set_model_cache_size():
    """
    设置模型缓存大小端点
    """
    try:
        # 检查模型是否已加载
        if not model_loaded or model_instance is None:
            return jsonify({
                'status': 'error',
                'message': '模型未加载'
            }), 503
        
        data = request.get_json()
        if not data or 'size' not in data:
            return jsonify({
                'status': 'error',
                'message': "请求体必须包含 'size' 字段"
            }), 400
        
        # 使用model_instance而不是model_manager
        with model_lock:
            if hasattr(model_instance, 'set_cache_size'):
                new_size = model_instance.set_cache_size(data['size'])
                return jsonify({
                    'status': 'success',
                    'data': {
                        'new_cache_size': new_size
                    },
                    'message': f"缓存大小已设置为 {new_size}",
                    'timestamp': datetime.now().isoformat()
                }), 200
            else:
                return jsonify({
                    'status': 'error',
                    'message': '模型不支持设置缓存大小功能'
                }), 400
                
    except ValueError as e:
        return jsonify({
            'status': 'error',
            'message': f"参数错误: {str(e)}"
        }), 400
    except Exception as e:
        logger.error(f"设置模型缓存大小失败: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f"设置模型缓存大小失败: {str(e)}"
        }), 500

# 404错误处理
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'status': 'error',
        'message': 'API端点不存在',
        'timestamp': datetime.now().isoformat()
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """
    405错误处理
    """
    return jsonify({
        'status': 'error',
        'message': '方法不允许',
        'method': request.method,
        'path': request.path
    }), 405


@app.before_request
def before_request():
    """
    请求前处理
    """
    # 记录请求日志
    logger.info(f"收到请求: {request.method} {request.path}")
    
    # 检查内容类型
    if request.method in ['POST', 'PUT', 'PATCH'] and request.is_json is False and request.data:
        logger.warning(f"请求不是有效的JSON: {request.method} {request.path}")


def start_api_server(host='0.0.0.0', port=5000, debug=False):
    """
    启动API服务器
    
    Args:
        host: 主机地址
        port: 端口号
        debug: 是否启用调试模式
    """
    global SERVICE_STATUS
    
    logger.info(f"准备启动API服务器，地址: {host}:{port}")
    
    # 初始化服务状态
    SERVICE_STATUS['initialized'] = True
    
    # 连接Redis缓存服务
    connect_redis()
    
    # 连接MongoDB数据库服务
    connect_mongodb()
    
    # 初始化A/B测试组件
    init_ab_testing()
    
    # 尝试预加载模型
    try:
        load_model()
    except Exception as e:
        logger.warning(f"启动时预加载模型失败，但服务器仍将启动: {e}")
    
    logger.info(f"服务初始化完成，状态: 模型={model_loaded}, Redis={SERVICE_STATUS['redis_connected']}, MongoDB={SERVICE_STATUS['mongodb_connected']}")
    
    # 启动Flask应用
    try:
        app.run(host=host, port=port, debug=debug, threaded=True)
    except Exception as e:
        logger.critical(f"启动API服务器失败: {e}")
        raise


if __name__ == '__main__':
    # 从命令行参数获取配置
    import argparse
    
    parser = argparse.ArgumentParser(description='化妆品推荐系统API服务')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='主机地址')
    parser.add_argument('--port', type=int, default=5000, help='端口号')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--model-path', type=str, help='模型路径')
    
    args = parser.parse_args()
    
    # 如果指定了模型路径，更新配置
    if args.model_path:
        CONFIG['DEFAULT_MODEL_PATH'] = args.model_path
    
    # 启动服务器
    start_api_server(host=args.host, port=args.port, debug=args.debug)