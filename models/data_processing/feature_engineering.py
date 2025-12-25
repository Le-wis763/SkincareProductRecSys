#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
特征工程模块

实现用户行为序列、时序信息和上下文特征的提取与处理功能
支持多种高级特征工程技术，包括序列建模、时间衰减权重、上下文感知特征等
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import math
from collections import defaultdict, deque
import time
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import itertools
from typing import List, Dict, Any, Tuple, Optional, Union

# 日志配置
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('feature_engineering')


class TemporalFeatureExtractor:
    """
    时序特征提取器
    负责从时间戳数据中提取有意义的时序特征
    """
    
    def __init__(self):
        # 定义时间单位到秒的转换
        self.time_unit_seconds = {
            'minute': 60,
            'hour': 3600,
            'day': 86400,
            'week': 604800,
            'month': 2592000  # 约30天
        }
        
        # 预计算的时间特征配置
        self.predefined_temporal_features = {
            'hour_of_day': True,
            'day_of_week': True,
            'is_weekend': True,
            'is_holiday': False,  # 可配置为True，但需要节假日数据集
            'month_of_year': True,
            'quarter_of_year': True
        }
    
    def extract_time_features(self, timestamp: Union[str, datetime]) -> Dict[str, Any]:
        """
        从时间戳中提取时序特征
        
        Args:
            timestamp: 时间戳（字符串或datetime对象）
            
        Returns:
            包含提取的时序特征的字典
        """
        # 将字符串转换为datetime对象
        if isinstance(timestamp, str):
            try:
                # 尝试多种常见时间格式
                formats = [
                    '%Y-%m-%d %H:%M:%S',
                    '%Y-%m-%dT%H:%M:%S',
                    '%Y-%m-%d %H:%M:%S.%f',
                    '%Y-%m-%d',
                    '%Y/%m/%d %H:%M:%S',
                    '%Y/%m/%d'
                ]
                
                dt = None
                for fmt in formats:
                    try:
                        dt = datetime.strptime(timestamp, fmt)
                        break
                    except ValueError:
                        continue
                
                if dt is None:
                    raise ValueError(f"无法解析时间戳格式: {timestamp}")
            except Exception as e:
                logger.error(f"解析时间戳失败: {timestamp}, 错误: {e}")
                # 返回默认值
                return {
                    'hour_of_day': 12,  # 中午
                    'day_of_week': 3,   # 周三
                    'is_weekend': 0,
                    'month_of_year': 6,
                    'quarter_of_year': 2
                }
        else:
            dt = timestamp
        
        # 提取基本时间特征
        features = {}
        
        if self.predefined_temporal_features['hour_of_day']:
            features['hour_of_day'] = dt.hour
            # 添加小时的正弦和余弦表示，捕获周期性
            features['hour_sin'] = math.sin(2 * math.pi * dt.hour / 24)
            features['hour_cos'] = math.cos(2 * math.pi * dt.hour / 24)
        
        if self.predefined_temporal_features['day_of_week']:
            features['day_of_week'] = dt.weekday()
            # 添加星期的正弦和余弦表示
            features['weekday_sin'] = math.sin(2 * math.pi * dt.weekday() / 7)
            features['weekday_cos'] = math.cos(2 * math.pi * dt.weekday() / 7)
        
        if self.predefined_temporal_features['is_weekend']:
            features['is_weekend'] = 1 if dt.weekday() >= 5 else 0
        
        if self.predefined_temporal_features['month_of_year']:
            features['month_of_year'] = dt.month
            # 添加月份的正弦和余弦表示
            features['month_sin'] = math.sin(2 * math.pi * dt.month / 12)
            features['month_cos'] = math.cos(2 * math.pi * dt.month / 12)
        
        if self.predefined_temporal_features['quarter_of_year']:
            features['quarter_of_year'] = (dt.month - 1) // 3 + 1
        
        # 自定义季节特征
        if dt.month in [12, 1, 2]:
            features['season'] = 'winter'
        elif dt.month in [3, 4, 5]:
            features['season'] = 'spring'
        elif dt.month in [6, 7, 8]:
            features['season'] = 'summer'
        else:  # 9, 10, 11
            features['season'] = 'autumn'
        
        return features
    
    def calculate_time_difference(self, timestamp1: Union[str, datetime], 
                                timestamp2: Union[str, datetime], 
                                unit: str = 'day') -> float:
        """
        计算两个时间戳之间的差异
        
        Args:
            timestamp1: 第一个时间戳
            timestamp2: 第二个时间戳
            unit: 时间单位（minute, hour, day, week, month）
            
        Returns:
            两个时间戳之间的差异，以指定的时间单位表示
        """
        # 确保unit是有效的
        if unit not in self.time_unit_seconds:
            raise ValueError(f"无效的时间单位: {unit}. 支持的单位: {list(self.time_unit_seconds.keys())}")
        
        # 将字符串转换为datetime对象
        def to_datetime(ts):
            if isinstance(ts, str):
                try:
                    return datetime.fromisoformat(ts.replace('Z', '+00:00'))
                except ValueError:
                    return datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
            return ts
        
        dt1 = to_datetime(timestamp1)
        dt2 = to_datetime(timestamp2)
        
        # 计算差值（秒）
        delta_seconds = abs((dt2 - dt1).total_seconds())
        
        # 转换为指定单位
        return delta_seconds / self.time_unit_seconds[unit]
    
    def apply_time_decay(self, value: float, timestamp: Union[str, datetime], 
                        reference_time: Union[str, datetime] = None, 
                        half_life_days: float = 30.0) -> float:
        """
        应用时间衰减权重
        随着时间的推移，历史事件的重要性会降低
        
        Args:
            value: 原始值
            timestamp: 事件发生的时间戳
            reference_time: 参考时间（默认为当前时间）
            half_life_days: 半衰期（天），表示值衰减到一半所需的时间
            
        Returns:
            经过时间衰减的值
        """
        if reference_time is None:
            reference_time = datetime.now()
        
        # 计算时间差（天）
        days_diff = self.calculate_time_difference(timestamp, reference_time, 'day')
        
        # 应用指数衰减: value * (1/2)^(days_diff/half_life_days)
        decay_factor = math.pow(0.5, days_diff / half_life_days)
        
        return value * decay_factor


class UserBehaviorSequenceEncoder:
    """
    用户行为序列编码器
    负责处理用户的历史行为序列，提取序列特征
    """
    
    def __init__(self, max_sequence_length: int = 20):
        """
        初始化用户行为序列编码器
        
        Args:
            max_sequence_length: 最大序列长度
        """
        self.max_sequence_length = max_sequence_length
        self.temporal_extractor = TemporalFeatureExtractor()
        
        # 行为权重配置
        self.action_weights = {
            'view': 1.0,
            'click': 2.0,
            'add_to_cart': 3.0,
            'purchase': 5.0,
            'review': 4.0,
            'favorite': 3.5
        }
        
    def create_behavior_sequence(self, user_behaviors: List[Dict[str, Any]], 
                               sort_by_time: bool = True) -> List[Dict[str, Any]]:
        """
        创建用户行为序列
        
        Args:
            user_behaviors: 用户行为列表
            sort_by_time: 是否按时间排序
            
        Returns:
            处理后的用户行为序列
        """
        if not user_behaviors:
            return []
        
        # 按时间排序（如果需要）
        if sort_by_time and all('timestamp' in behavior for behavior in user_behaviors):
            sorted_behaviors = sorted(user_behaviors, 
                                    key=lambda x: x['timestamp'],
                                    reverse=False)  # 按时间正序排列
        else:
            sorted_behaviors = user_behaviors.copy()
        
        # 限制序列长度
        if len(sorted_behaviors) > self.max_sequence_length:
            # 只保留最近的行为
            sorted_behaviors = sorted_behaviors[-self.max_sequence_length:]
        
        # 为每个行为添加额外特征
        for i, behavior in enumerate(sorted_behaviors):
            # 计算行为权重
            action_type = behavior.get('action_type', 'view')
            behavior['weight'] = self.action_weights.get(action_type, 1.0)
            
            # 如果有时间戳，应用时间衰减
            if 'timestamp' in behavior:
                try:
                    # 计算时间衰减权重
                    decayed_weight = self.temporal_extractor.apply_time_decay(
                        behavior['weight'],
                        behavior['timestamp'],
                        half_life_days=7.0  # 7天半衰期
                    )
                    behavior['decayed_weight'] = decayed_weight
                    
                    # 添加时间特征
                    time_features = self.temporal_extractor.extract_time_features(behavior['timestamp'])
                    behavior.update(time_features)
                    
                except Exception as e:
                    logger.warning(f"处理行为时间戳失败: {e}")
                    behavior['decayed_weight'] = behavior['weight']
            
            # 添加位置特征
            behavior['position'] = i  # 序列中的位置
            behavior['position_normalized'] = i / max(1, len(sorted_behaviors) - 1)  # 归一化位置
            
            # 反向位置（近期行为的位置更重要）
            behavior['reverse_position'] = len(sorted_behaviors) - 1 - i
            behavior['recency_score'] = (i + 1) / len(sorted_behaviors)  # 越新的行为，值越大
        
        return sorted_behaviors
    
    def extract_sequence_features(self, behavior_sequence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        从行为序列中提取特征
        
        Args:
            behavior_sequence: 处理过的用户行为序列
            
        Returns:
            提取的序列特征
        """
        if not behavior_sequence:
            return self._get_default_sequence_features()
        
        features = {
            'sequence_length': len(behavior_sequence),
            'time_span_hours': 0.0,
            'first_action_timestamp': None,
            'last_action_timestamp': None,
            'total_weight': 0.0,
            'avg_weight': 0.0,
            'weight_variance': 0.0,
            'action_type_counts': defaultdict(int),
            'item_ids': set(),
            'category_ids': set(),
            'brand_ids': set(),
            'price_stats': {'min': float('inf'), 'max': 0.0, 'sum': 0.0},
            'recency_scores': [],
            'hour_distribution': defaultdict(int),
            'day_distribution': defaultdict(int)
        }
        
        # 提取所有权重，用于计算统计量
        weights = []
        
        # 处理每个行为
        for behavior in behavior_sequence:
            # 时间特征
            if 'timestamp' in behavior:
                if features['first_action_timestamp'] is None:
                    features['first_action_timestamp'] = behavior['timestamp']
                features['last_action_timestamp'] = behavior['timestamp']
            
            # 行为权重
            weight = behavior.get('decayed_weight', behavior.get('weight', 1.0))
            features['total_weight'] += weight
            weights.append(weight)
            
            # 行为类型计数
            action_type = behavior.get('action_type', 'view')
            features['action_type_counts'][action_type] += 1
            
            # 物品信息
            if 'item_id' in behavior:
                features['item_ids'].add(behavior['item_id'])
            if 'category_id' in behavior:
                features['category_ids'].add(behavior['category_id'])
            if 'brand_id' in behavior:
                features['brand_ids'].add(behavior['brand_id'])
            if 'price' in behavior:
                price = behavior['price']
                features['price_stats']['min'] = min(features['price_stats']['min'], price)
                features['price_stats']['max'] = max(features['price_stats']['max'], price)
                features['price_stats']['sum'] += price
            
            # 时间分布
            if 'hour_of_day' in behavior:
                features['hour_distribution'][behavior['hour_of_day']] += 1
            if 'day_of_week' in behavior:
                features['day_distribution'][behavior['day_of_week']] += 1
            
            # 近期性分数
            features['recency_scores'].append(behavior.get('recency_score', 0))
        
        # 计算平均权重和方差
        if weights:
            features['avg_weight'] = sum(weights) / len(weights)
            features['weight_variance'] = np.var(weights) if len(weights) > 1 else 0
        
        # 计算时间跨度
        if features['first_action_timestamp'] and features['last_action_timestamp']:
            features['time_span_hours'] = self.temporal_extractor.calculate_time_difference(
                features['first_action_timestamp'],
                features['last_action_timestamp'],
                'hour'
            )
        
        # 计算价格统计
        if features['price_stats']['min'] != float('inf'):
            count = len([b for b in behavior_sequence if 'price' in b])
            features['price_stats']['avg'] = features['price_stats']['sum'] / max(1, count)
        else:
            features['price_stats'] = {'min': 0, 'max': 0, 'avg': 0, 'sum': 0}
        
        # 转换集合为计数
        features['unique_item_count'] = len(features['item_ids'])
        features['unique_category_count'] = len(features['category_ids'])
        features['unique_brand_count'] = len(features['brand_ids'])
        
        # 移除中间数据
        del features['item_ids']
        del features['category_ids']
        del features['brand_ids']
        
        # 计算行为类型的分布百分比
        total_actions = sum(features['action_type_counts'].values())
        if total_actions > 0:
            features['action_type_percentages'] = {
                action: count / total_actions 
                for action, count in features['action_type_counts'].items()
            }
        
        # 计算行为多样性指标
        features['behavior_diversity'] = features['unique_item_count'] / max(1, features['sequence_length'])
        
        # 计算最活跃的时间段
        if features['hour_distribution']:
            features['most_active_hour'] = max(features['hour_distribution'].items(), key=lambda x: x[1])[0]
        if features['day_distribution']:
            features['most_active_day'] = max(features['day_distribution'].items(), key=lambda x: x[1])[0]
        
        # 近期行为偏好
        if behavior_sequence:
            # 最近的行为类型
            features['last_action_type'] = behavior_sequence[-1].get('action_type', 'unknown')
            
            # 最近查看的品类
            features['last_category_id'] = behavior_sequence[-1].get('category_id')
            
            # 最近查看的品牌
            features['last_brand_id'] = behavior_sequence[-1].get('brand_id')
        
        return features
    
    def _get_default_sequence_features(self) -> Dict[str, Any]:
        """
        获取默认的序列特征（当没有行为数据时）
        """
        return {
            'sequence_length': 0,
            'time_span_hours': 0.0,
            'total_weight': 0.0,
            'avg_weight': 0.0,
            'weight_variance': 0.0,
            'unique_item_count': 0,
            'unique_category_count': 0,
            'unique_brand_count': 0,
            'behavior_diversity': 0.0,
            'action_type_counts': {},
            'price_stats': {'min': 0, 'max': 0, 'avg': 0, 'sum': 0},
        }
    
    def create_embedding_sequence(self, behavior_sequence: List[Dict[str, Any]], 
                                feature_name: str) -> List[Any]:
        """
        从行为序列中提取特定特征，创建用于嵌入的序列
        
        Args:
            behavior_sequence: 处理过的用户行为序列
            feature_name: 要提取的特征名称
            
        Returns:
            特征序列
        """
        if not behavior_sequence:
            return []
        
        # 提取指定特征
        sequence = []
        for behavior in behavior_sequence:
            if feature_name in behavior:
                sequence.append(behavior[feature_name])
        
        # 确保序列长度不超过最大值
        if len(sequence) > self.max_sequence_length:
            sequence = sequence[-self.max_sequence_length:]
        
        return sequence


class ContextFeatureExtractor:
    """
    上下文特征提取器
    负责从用户和环境上下文中提取特征
    """
    
    def __init__(self):
        self.temporal_extractor = TemporalFeatureExtractor()
        
        # 设备类型映射
        self.device_mapping = {
            'mobile': 1,
            'desktop': 2,
            'tablet': 3,
            'app': 4,
            'other': 0
        }
        
        # 网络类型映射
        self.network_mapping = {
            'wifi': 1,
            '4g': 2,
            '3g': 3,
            '2g': 4,
            'mobile_data': 5,
            'unknown': 0
        }
    
    def extract_device_features(self, device_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取设备相关特征
        
        Args:
            device_info: 设备信息字典
            
        Returns:
            设备特征
        """
        if not device_info:
            return {
                'device_type_id': 0,
                'is_mobile': 0,
                'is_desktop': 0
            }
        
        features = {}
        
        # 设备类型
        device_type = device_info.get('device_type', 'other').lower()
        features['device_type'] = device_type
        features['device_type_id'] = self.device_mapping.get(device_type, 0)
        
        # 移动设备标识
        features['is_mobile'] = 1 if device_type in ['mobile', 'app'] else 0
        features['is_desktop'] = 1 if device_type == 'desktop' else 0
        
        # 操作系统
        os_name = device_info.get('os', 'unknown').lower()
        features['os'] = os_name
        features['is_ios'] = 1 if 'ios' in os_name else 0
        features['is_android'] = 1 if 'android' in os_name else 0
        features['is_windows'] = 1 if 'windows' in os_name else 0
        
        # 浏览器
        browser = device_info.get('browser', 'unknown').lower()
        features['browser'] = browser
        
        # 屏幕尺寸
        if 'screen_width' in device_info and 'screen_height' in device_info:
            features['screen_width'] = device_info['screen_width']
            features['screen_height'] = device_info['screen_height']
            features['screen_area'] = device_info['screen_width'] * device_info['screen_height']
        
        return features
    
    def extract_location_features(self, location_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取位置相关特征
        
        Args:
            location_info: 位置信息字典
            
        Returns:
            位置特征
        """
        if not location_info:
            return {
                'country': 'unknown',
                'region': 'unknown',
                'city': 'unknown'
            }
        
        features = {
            'country': location_info.get('country', 'unknown'),
            'region': location_info.get('region', 'unknown'),
            'city': location_info.get('city', 'unknown')
        }
        
        # 坐标信息
        if 'latitude' in location_info and 'longitude' in location_info:
            features['latitude'] = location_info['latitude']
            features['longitude'] = location_info['longitude']
            
            # 可以添加时区、是否在大城市等特征
            # 这里可以根据实际需求扩展
        
        return features
    
    def extract_network_features(self, network_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        提取网络相关特征
        
        Args:
            network_info: 网络信息字典
            
        Returns:
            网络特征
        """
        if not network_info:
            return {
                'network_type_id': 0
            }
        
        features = {}
        
        # 网络类型
        network_type = network_info.get('network_type', 'unknown').lower()
        features['network_type'] = network_type
        features['network_type_id'] = self.network_mapping.get(network_type, 0)
        
        # 连接质量（如果有）
        if 'signal_strength' in network_info:
            features['signal_strength'] = network_info['signal_strength']
        
        return features
    
    def extract_session_features(self, session_info: Dict[str, Any], 
                               current_time: Union[str, datetime] = None) -> Dict[str, Any]:
        """
        提取会话相关特征
        
        Args:
            session_info: 会话信息字典
            current_time: 当前时间（用于计算会话持续时间）
            
        Returns:
            会话特征
        """
        if not session_info:
            return {
                'session_duration_seconds': 0,
                'page_views': 0,
                'is_new_session': 1
            }
        
        features = {
            'session_id': session_info.get('session_id', 'unknown'),
            'page_views': session_info.get('page_views', 0),
            'is_new_session': session_info.get('is_new_session', 0),
            'referrer': session_info.get('referrer', 'direct'),
            'traffic_source': session_info.get('traffic_source', 'organic')
        }
        
        # 计算会话持续时间
        if 'start_time' in session_info:
            if current_time is None:
                current_time = datetime.now()
            
            try:
                features['session_duration_seconds'] = self.temporal_extractor.calculate_time_difference(
                    session_info['start_time'],
                    current_time,
                    'hour'  # 使用小时作为单位
                ) * 3600  # 转换为秒
            except Exception as e:
                logger.warning(f"计算会话持续时间失败: {e}")
                features['session_duration_seconds'] = 0
        
        # 会话深度
        features['session_depth'] = min(10, features['page_views'])  # 限制最大值为10
        
        # 流量来源类别
        referrer = features['referrer'].lower()
        features['is_direct_traffic'] = 1 if referrer in ['direct', '(direct)', ''] else 0
        features['is_social_traffic'] = 1 if any(platform in referrer for platform in 
                                              ['facebook', 'twitter', 'instagram', 'linkedin', 
                                               'pinterest', 'weibo', 'wechat', 'qq']) else 0
        features['is_search_traffic'] = 1 if any(engine in referrer for engine in 
                                              ['google', 'bing', 'baidu', 'yahoo', 
                                               'yandex', 'sogou', 'duckduckgo']) else 0
        
        return features
    
    def extract_complete_context_features(self, context: Dict[str, Any], 
                                       current_time: Union[str, datetime] = None) -> Dict[str, Any]:
        """
        提取完整的上下文特征
        
        Args:
            context: 包含各种上下文信息的字典
            current_time: 当前时间
            
        Returns:
            完整的上下文特征
        """
        features = {}
        
        # 提取时间特征
        timestamp = context.get('timestamp', current_time)
        if timestamp:
            time_features = self.temporal_extractor.extract_time_features(timestamp)
            features.update(time_features)
        
        # 提取设备特征
        device_features = self.extract_device_features(context.get('device', {}))
        features.update(device_features)
        
        # 提取位置特征
        location_features = self.extract_location_features(context.get('location', {}))
        features.update(location_features)
        
        # 提取网络特征
        network_features = self.extract_network_features(context.get('network', {}))
        features.update(network_features)
        
        # 提取会话特征
        session_features = self.extract_session_features(context.get('session', {}), current_time)
        features.update(session_features)
        
        return features


class FeatureEngineeringPipeline:
    """
    特征工程流水线
    整合所有特征提取器，提供端到端的特征工程处理
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化特征工程流水线
        
        Args:
            config: 配置参数
        """
        # 默认配置
        default_config = {
            'max_sequence_length': 20,
            'time_decay_half_life_days': 7.0,
            'normalize_features': True,
            'extract_context_features': True,
            'extract_sequence_features': True,
            'use_time_decay': True
        }
        
        # 使用提供的配置更新默认配置
        self.config = default_config
        if config:
            self.config.update(config)
        
        # 初始化各个特征提取器
        self.temporal_extractor = TemporalFeatureExtractor()
        self.sequence_encoder = UserBehaviorSequenceEncoder(
            max_sequence_length=self.config['max_sequence_length']
        )
        self.context_extractor = ContextFeatureExtractor()
        
        # 初始化特征缩放器
        if self.config['normalize_features']:
            self.scalers = {
                'numeric': StandardScaler(),
                'minmax': MinMaxScaler(feature_range=(0, 1))
            }
            self._fitted = False
        
        # 记录需要归一化的特征
        self.numeric_features_to_normalize = [
            'age', 'income', 'spending_score', 'time_span_hours',
            'total_weight', 'avg_weight', 'weight_variance', 
            'session_duration_seconds', 'page_views', 'session_depth'
        ]
        
        logger.info(f"特征工程流水线初始化完成，配置: {self.config}")
    
    def process_user_features(self, user_data: Dict[str, Any], 
                            behavior_sequence: List[Dict[str, Any]] = None, 
                            context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        处理用户特征，整合用户基本信息、行为序列特征和上下文特征
        
        Args:
            user_data: 用户基本信息
            behavior_sequence: 用户行为序列
            context: 上下文信息
            
        Returns:
            整合后的特征字典
        """
        processed_features = {}
        
        # 1. 复制用户基本信息
        if user_data:
            processed_features.update(user_data.copy())
        
        # 2. 处理行为序列特征
        if behavior_sequence and self.config['extract_sequence_features']:
            # 创建行为序列
            processed_sequence = self.sequence_encoder.create_behavior_sequence(
                behavior_sequence,
                sort_by_time=True
            )
            
            # 提取序列特征
            sequence_features = self.sequence_encoder.extract_sequence_features(processed_sequence)
            
            # 添加序列特征（以'seq_'前缀区分）
            for key, value in sequence_features.items():
                # 跳过可能与用户基本信息冲突的键
                if key not in processed_features:
                    processed_features[f'seq_{key}'] = value
            
            # 创建用于嵌入的序列
            if len(processed_sequence) > 0:
                # 提取物品ID序列
                processed_features['item_id_sequence'] = self.sequence_encoder.create_embedding_sequence(
                    processed_sequence, 'item_id'
                )
                
                # 提取类别ID序列
                processed_features['category_id_sequence'] = self.sequence_encoder.create_embedding_sequence(
                    processed_sequence, 'category_id'
                )
                
                # 提取品牌ID序列
                processed_features['brand_id_sequence'] = self.sequence_encoder.create_embedding_sequence(
                    processed_sequence, 'brand_id'
                )
                
                # 提取行为类型序列
                processed_features['action_type_sequence'] = self.sequence_encoder.create_embedding_sequence(
                    processed_sequence, 'action_type'
                )
        
        # 3. 提取上下文特征
        if context and self.config['extract_context_features']:
            context_features = self.context_extractor.extract_complete_context_features(context)
            
            # 添加上下文特征（以'ctx_'前缀区分）
            for key, value in context_features.items():
                # 跳过可能与用户基本信息或序列特征冲突的键
                if key not in processed_features:
                    processed_features[f'ctx_{key}'] = value
        
        # 4. 应用特征变换和工程化
        processed_features = self._apply_feature_transformations(processed_features)
        
        return processed_features
    
    def _apply_feature_transformations(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用特征变换
        
        Args:
            features: 原始特征
            
        Returns:
            变换后的特征
        """
        # 1. 特征交叉 - 示例
        if 'age' in features and 'income' in features:
            features['age_income_ratio'] = features['income'] / max(1, features['age'])
        
        # 2. 类别特征二值化 - 示例
        if 'gender' in features:
            features['is_male'] = 1 if features['gender'].lower() == 'male' else 0
            features['is_female'] = 1 if features['gender'].lower() == 'female' else 0
        
        # 3. 特征归一化
        if self.config['normalize_features'] and self._fitted:
            features = self._normalize_features(features)
        
        # 4. 其他特征工程...
        # 可以根据具体需求添加更多的特征变换
        
        return features
    
    def _normalize_features(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        归一化数值特征
        
        Args:
            features: 原始特征
            
        Returns:
            归一化后的特征
        """
        normalized = features.copy()
        
        for feature_name in self.numeric_features_to_normalize:
            if feature_name in features:
                try:
                    # 确保值是数值型
                    value = float(features[feature_name])
                    # 归一化（需要注意的是，这里简化了实现，实际应用中应该使用适当的归一化方法）
                    # 这里假设scaler已经拟合过
                    normalized_value = (value - self.scalers['numeric'].mean_[0]) / self.scalers['numeric'].scale_[0]
                    normalized[f'{feature_name}_normalized'] = normalized_value
                except Exception as e:
                    logger.warning(f"归一化特征 {feature_name} 失败: {e}")
        
        return normalized
    
    def fit_scalers(self, features_list: List[Dict[str, Any]]):
        """
        拟合特征缩放器
        
        Args:
            features_list: 特征字典列表
        """
        if not self.config['normalize_features']:
            return
        
        try:
            # 提取需要归一化的特征
            X = []
            for features in features_list:
                row = []
                for feature_name in self.numeric_features_to_normalize:
                    if feature_name in features:
                        try:
                            row.append(float(features[feature_name]))
                        except:
                            row.append(0.0)  # 处理非数值情况
                    else:
                        row.append(0.0)  # 缺失值处理
                X.append(row)
            
            # 转换为numpy数组
            X = np.array(X)
            
            # 拟合缩放器
            self.scalers['numeric'].fit(X)
            self.scalers['minmax'].fit(X)
            self._fitted = True
            
            logger.info("特征缩放器拟合完成")
            
        except Exception as e:
            logger.error(f"拟合特征缩放器失败: {e}")
    
    def generate_feature_metadata(self, features: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        生成特征元数据
        
        Args:
            features: 特征字典
            
        Returns:
            特征元数据字典
        """
        metadata = {}
        
        for key, value in features.items():
            # 推断特征类型
            feature_type = 'unknown'
            if isinstance(value, (int, float)):
                feature_type = 'numeric'
            elif isinstance(value, str):
                feature_type = 'categorical'
            elif isinstance(value, bool):
                feature_type = 'binary'
            elif isinstance(value, list):
                feature_type = 'sequence'
            elif isinstance(value, dict):
                feature_type = 'struct'
            
            # 生成元数据
            metadata[key] = {
                'type': feature_type,
                'source': self._infer_feature_source(key),
                'is_sequence': isinstance(value, list),
                'is_derived': '_' in key or key in ['is_male', 'is_female']
            }
        
        return metadata
    
    def _infer_feature_source(self, feature_name: str) -> str:
        """
        推断特征来源
        
        Args:
            feature_name: 特征名称
            
        Returns:
            特征来源
        """
        if feature_name.startswith('seq_'):
            return 'behavior_sequence'
        elif feature_name.startswith('ctx_'):
            return 'context'
        elif feature_name.endswith('_sequence'):
            return 'behavior_sequence'
        else:
            return 'user_profile'


# 演示函数
def demo_feature_engineering():
    """
    演示特征工程功能
    """
    print("\n=== 特征工程模块演示 ===")
    
    # 创建示例用户数据
    user_data = {
        'user_id': 'user_123',
        'gender': 'Female',
        'age': 30,
        'location': 'Shanghai',
        'income': 80000,
        'spending_score': 85
    }
    
    # 创建示例行为序列
    now = datetime.now()
    behavior_sequence = [
        {
            'timestamp': (now - timedelta(days=2, hours=3)).isoformat(),
            'item_id': 'item_001',
            'category_id': 'cat_01',
            'brand_id': 'brand_01',
            'action_type': 'view',
            'price': 129.99
        },
        {
            'timestamp': (now - timedelta(days=1, hours=12)).isoformat(),
            'item_id': 'item_002',
            'category_id': 'cat_01',
            'brand_id': 'brand_02',
            'action_type': 'click',
            'price': 99.99
        },
        {
            'timestamp': (now - timedelta(hours=5)).isoformat(),
            'item_id': 'item_003',
            'category_id': 'cat_02',
            'brand_id': 'brand_01',
            'action_type': 'add_to_cart',
            'price': 199.99
        },
        {
            'timestamp': (now - timedelta(hours=2)).isoformat(),
            'item_id': 'item_002',
            'category_id': 'cat_01',
            'brand_id': 'brand_02',
            'action_type': 'purchase',
            'price': 99.99
        }
    ]
    
    # 创建示例上下文信息
    context = {
        'timestamp': now.isoformat(),
        'device': {
            'device_type': 'mobile',
            'os': 'iOS',
            'browser': 'Safari'
        },
        'location': {
            'country': 'CN',
            'region': 'Shanghai',
            'city': 'Shanghai'
        },
        'network': {
            'network_type': '4g'
        },
        'session': {
            'session_id': 'session_456',
            'start_time': (now - timedelta(minutes=15)).isoformat(),
            'page_views': 5,
            'is_new_session': 0,
            'referrer': 'https://search.google.com',
            'traffic_source': 'organic'
        }
    }
    
    # 初始化特征工程流水线
    pipeline = FeatureEngineeringPipeline()
    
    # 处理特征
    processed_features = pipeline.process_user_features(
        user_data=user_data,
        behavior_sequence=behavior_sequence,
        context=context
    )
    
    # 显示结果
    print("\n处理后的特征:")
    for key, value in processed_features.items():
        # 跳过长序列，避免输出过长
        if isinstance(value, list) and len(value) > 3:
            print(f"  {key}: [列表，长度={len(value)}]")
        else:
            print(f"  {key}: {value}")
    
    # 生成特征元数据
    metadata = pipeline.generate_feature_metadata(processed_features)
    
    print("\n特征元数据:")
    for key, meta in metadata.items():
        print(f"  {key}: {meta}")
    
    print("\n特征工程模块演示完成")


if __name__ == "__main__":
    # 运行演示
    demo_feature_engineering()
