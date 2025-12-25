#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
化妆品数据预处理和模型应用（简化版）

该模块用于处理化妆品数据集，并应用简化版模型进行分类任务。
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import tensorflow as tf
import re

# 简化的模型类
class SimpleMLPModel:
    def __init__(self, input_dim, output_dim):
        self.model = self._build_model(input_dim, output_dim)
    
    def _build_model(self, input_dim, output_dim):
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(output_dim, activation='softmax')
        ])
        
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model
    
    def fit(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        return history
    
    def evaluate(self, X_test, y_test):
        return self.model.evaluate(X_test, y_test, verbose=1)
    
    def save(self, path):
        self.model.save(path)
    
    @classmethod
    def load(cls, path):
        instance = cls.__new__(cls)
        instance.model = tf.keras.models.load_model(path)
        return instance
    
    def predict(self, X):
        return self.model.predict(X)


def load_cosmetics_data(file_path):
    """
    加载化妆品数据集
    
    Args:
        file_path: 数据集文件路径
        
    Returns:
        DataFrame: 加载的数据集
    """
    print(f"正在加载数据集: {file_path}")
    
    try:
        # 尝试自动检测分隔符
        df = pd.read_csv(file_path, encoding='utf-8')
        
        # 如果列数异常少，可能是分隔符问题，尝试用分号分隔
        if df.shape[1] < 5:
            df = pd.read_csv(file_path, sep=';', encoding='utf-8')
            
        print(f"数据集加载成功! 形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        print(f"产品总数: {len(df)}个")
        print("前5行数据:")
        print(df.head())
        
        return df
    except Exception as e:
        print(f"加载数据集时出错: {e}")
        # 尝试手动解析文件
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 假设逗号分隔，尝试解析第一行找到列数
            first_line = lines[0].strip()
            columns = first_line.split(',')
            print(f"检测到的列数: {len(columns)}")
            print(f"第一行前几个元素: {columns[:5]}")
            
            # 创建一个简单的DataFrame
            data = []
            for line in lines:
                parts = line.strip().split(',')
                # 处理可能的逗号在引号中的情况（简化处理）
                if len(parts) > len(columns):
                    # 尝试合并某些列
                    merged_parts = parts[:2]  # 保留前两列
                    # 中间的列合并
                    middle_part = ','.join(parts[2:-4])  # 假设最后4列是数值
                    merged_parts.append(middle_part)
                    merged_parts.extend(parts[-4:])  # 添加最后4列
                    parts = merged_parts
                data.append(parts[:len(columns)])
            
            df = pd.DataFrame(data[1:], columns=data[0])
            print(f"手动解析成功! 形状: {df.shape}")
            return df
        except Exception as e2:
            print(f"手动解析也失败: {e2}")
            return None


def extract_simple_ingredient_features(text):
    """
    从成分文本中提取简化特征，不使用NLTK
    """
    if pd.isna(text) or not isinstance(text, str):
        return {
            'ingredient_count': 0,
            'has_hydrating': 0,
            'has_antioxidant': 0,
            'has_anti_aging': 0,
            'has_sensitivity': 0
        }
    
    # 转换为小写
    text = str(text).lower()
    
    # 简单的成分计数（通过逗号和分号分割）
    ingredients = re.split(r'[,;]', text)
    ingredient_count = len([ing for ing in ingredients if ing.strip()])
    
    # 简化的成分检测
    hydrating_keywords = ['hyaluronic', 'glycerin', 'ceramide', 'aloe', 'niacinamide', 'panthenol']
    antioxidant_keywords = ['vitamin c', 'ascorbic', 'vitamin e', 'tocopherol', 'green tea', 'resveratrol']
    anti_aging_keywords = ['retinol', 'peptide', 'collagen', 'elastin', 'alpha hydroxy', 'aha']
    sensitivity_keywords = ['fragrance', 'paraben', 'sulfate', 'alcohol', 'silicone']
    
    has_hydrating = 1 if any(keyword in text for keyword in hydrating_keywords) else 0
    has_antioxidant = 1 if any(keyword in text for keyword in antioxidant_keywords) else 0
    has_anti_aging = 1 if any(keyword in text for keyword in anti_aging_keywords) else 0
    has_sensitivity = 1 if any(keyword in text for keyword in sensitivity_keywords) else 0
    
    return {
        'ingredient_count': ingredient_count,
        'has_hydrating': has_hydrating,
        'has_antioxidant': has_antioxidant,
        'has_anti_aging': has_anti_aging,
        'has_sensitivity': has_sensitivity
    }


def preprocess_cosmetics_data(df):
    """
    预处理化妆品数据集
    """
    if df is None or df.empty:
        print("数据集为空，无法预处理")
        return None
    
    print("开始预处理数据...")
    
    # 创建副本避免修改原始数据
    df_copy = df.copy()
    
    # 重命名列以确保一致性（处理大小写和空格问题）
    df_copy.columns = [col.strip().lower() for col in df_copy.columns]
    print(f"重命名后的列: {list(df_copy.columns)}")
    
    # 确保必要的列存在
    required_columns = ['brand', 'name', 'price', 'rank', 'ingredients']
    for col in required_columns:
        if col not in df_copy.columns:
            # 尝试查找类似的列名
            found = False
            for actual_col in df_copy.columns:
                if col in actual_col or actual_col in col:
                    print(f"警告: 找不到列 '{col}'，使用 '{actual_col}' 代替")
                    df_copy = df_copy.rename(columns={actual_col: col})
                    found = True
                    break
            if not found:
                print(f"错误: 找不到必要的列 '{col}'")
                # 创建一个默认列
                df_copy[col] = 0 if col in ['price', 'rank'] else ''
    
    # 处理价格列（转换为数值）
    if 'price' in df_copy.columns:
        # 提取数字部分
        df_copy['price'] = df_copy['price'].astype(str).str.extract(r'([\d.]+)')
        df_copy['price'] = pd.to_numeric(df_copy['price'], errors='coerce')
        df_copy['price'] = df_copy['price'].fillna(df_copy['price'].median())
    
    # 处理评分列（转换为数值）
    if 'rank' in df_copy.columns:
        df_copy['rank'] = df_copy['rank'].astype(str).str.extract(r'([\d.]+)')
        df_copy['rank'] = pd.to_numeric(df_copy['rank'], errors='coerce')
        df_copy['rank'] = df_copy['rank'].fillna(df_copy['rank'].median())
    
    # 提取成分特征
    if 'ingredients' in df_copy.columns:
        ingredient_features = df_copy['ingredients'].apply(extract_simple_ingredient_features)
        ingredient_df = pd.DataFrame(ingredient_features.tolist())
        df_copy = pd.concat([df_copy, ingredient_df], axis=1)
    
    # 标签编码分类变量
    for col in ['brand']:
        if col in df_copy.columns and df_copy[col].dtype == 'object':
            le = LabelEncoder()
            # 处理缺失值
            df_copy[col] = df_copy[col].fillna('Unknown')
            # 只编码出现频率较高的类别
            value_counts = df_copy[col].value_counts()
            top_values = value_counts.head(100).index  # 只保留前100个最常见的品牌
            df_copy[col] = df_copy[col].apply(lambda x: x if x in top_values else 'Other')
            df_copy[f'{col}_encoded'] = le.fit_transform(df_copy[col])
    
    # 显示处理后的信息
    print(f"预处理后的数据形状: {df_copy.shape}")
    print("数据类型:")
    print(df_copy.dtypes)
    
    return df_copy


def prepare_model_features(df):
    """
    准备模型特征
    """
    if df is None or df.empty:
        return None
    
    print("准备模型特征...")
    
    # 选择用于模型的特征
    feature_columns = []
    
    # 数值特征
    numeric_cols = ['price', 'rank', 'ingredient_count', 'has_hydrating', 'has_antioxidant', 'has_anti_aging', 'has_sensitivity']
    for col in numeric_cols:
        if col in df.columns:
            feature_columns.append(col)
    
    # 分类特征的编码版本
    encoded_cols = []
    for col in ['brand']:
        encoded_col = f'{col}_encoded'
        if encoded_col in df.columns:
            feature_columns.append(encoded_col)
            encoded_cols.append(encoded_col)
    
    print(f"选择的特征列: {feature_columns}")
    
    # 创建特征矩阵
    X = df[feature_columns].copy()
    
    # 填充缺失值
    X = X.fillna(X.median())
    
    # 标准化数值特征
    scaler = MinMaxScaler()
    numeric_to_scale = [col for col in numeric_cols if col in feature_columns]
    if numeric_to_scale:
        X[numeric_to_scale] = scaler.fit_transform(X[numeric_to_scale])
    
    # 创建目标变量（这里使用品牌作为目标进行演示）
    if 'brand_encoded' in df.columns:
        y = df['brand_encoded'].values
    else:
        # 如果没有品牌编码，创建一个简单的目标（例如价格范围）
        if 'price' in df.columns:
            df['price_range'] = pd.qcut(df['price'], q=3, labels=False)
            y = df['price_range'].values
        else:
            y = np.zeros(len(df))  # 默认目标
    
    # 确保y是整数类型
    y = y.astype(int)
    
    # 分割数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42)
    
    print(f"训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}, 测试集大小: {len(X_test)}")
    print(f"特征维度: {X_train.shape[1]}")
    print(f"目标类别数: {len(np.unique(y))}")
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'feature_columns': feature_columns,
        'original_df': df
    }


def train_cosmetics_model(data_dict, save_path=None):
    """
    训练化妆品推荐模型
    """
    if data_dict is None:
        print("数据字典为空，无法训练模型")
        return None
    
    print("开始训练模型...")
    
    # 获取数据
    X_train = data_dict['X_train']
    X_val = data_dict['X_val']
    y_train = data_dict['y_train']
    y_val = data_dict['y_val']
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']
    
    # 确定输入和输出维度
    input_dim = X_train.shape[1]
    output_dim = len(np.unique(np.concatenate([y_train, y_val, y_test])))  # 所有可能的类别数
    
    print(f"输入维度: {input_dim}, 输出维度: {output_dim}")
    
    # 创建和训练模型
    model = SimpleMLPModel(input_dim, output_dim)
    
    # 训练模型
    history = model.fit(X_train, y_train, X_val, y_val, epochs=30, batch_size=32)
    
    # 评估模型
    print("\n评估模型性能:")
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"测试准确率: {test_accuracy:.4f}")
    
    # 保存模型
    if save_path:
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            model.save(save_path)
            print(f"模型已保存到: {save_path}")
            
            # 保存特征信息
            feature_info_path = save_path + '_features.json'
            import json
            feature_info = {
                'feature_columns': data_dict['feature_columns'],
                'unique_brands': list(data_dict['original_df']['brand'].unique()) if 'brand' in data_dict['original_df'].columns else [],
                'product_count': len(data_dict['original_df'])
            }
            with open(feature_info_path, 'w', encoding='utf-8') as f:
                json.dump(feature_info, f, ensure_ascii=False, indent=2)
            print(f"特征信息已保存到: {feature_info_path}")
            
        except Exception as e:
            print(f"保存模型时出错: {e}")
    
    return model


def main(train_mode=True, model_path='f:\\java\\化妆品推荐系统\\models\\cosmetics_simple_model', data_path='f:\\java\\化妆品推荐系统\\data\\cosmatics dataset.csv'):
    """
    主函数
    
    Args:
        train_mode: 是否训练模式
        model_path: 模型保存路径
        data_path: 数据文件路径
    """
    print("=== 化妆品推荐系统模型训练 ===")
    print(f"数据路径: {data_path}")
    print(f"模型路径: {model_path}")
    
    # 加载数据
    df = load_cosmetics_data(data_path)
    if df is None:
        print("无法加载数据，程序终止")
        return False
    
    print(f"\n数据集包含 {len(df)} 个产品")
    
    # 预处理数据
    processed_df = preprocess_cosmetics_data(df)
    if processed_df is None:
        print("数据预处理失败，程序终止")
        return False
    
    # 准备模型特征
    data_dict = prepare_model_features(processed_df)
    if data_dict is None:
        print("准备模型特征失败，程序终止")
        return False
    
    # 训练或加载模型
    if train_mode:
        model = train_cosmetics_model(data_dict, save_path=model_path)
        if model:
            print("\n模型训练完成!")
            # 保存处理后的数据样本用于前端
            sample_data_path = os.path.join(os.path.dirname(model_path), 'processed_sample_data.csv')
            processed_df[['brand', 'name', 'price', 'rank', 'ingredients']].head(100).to_csv(sample_data_path, index=False, encoding='utf-8')
            print(f"样本数据已保存到: {sample_data_path}")
            return True
        else:
            print("模型训练失败")
            return False
    else:
        # 加载模型模式
        try:
            model = SimpleMLPModel.load(model_path)
            print(f"成功加载模型: {model_path}")
            # 可以在这里添加预测逻辑
            return True
        except Exception as e:
            print(f"加载模型时出错: {e}")
            return False


def parse_args():
    """
    解析命令行参数
    """
    import argparse
    parser = argparse.ArgumentParser(description='化妆品推荐系统模型训练')
    parser.add_argument('--train', action='store_true', default=True, help='训练模型')
    parser.add_argument('--model_path', type=str, default='f:\\java\\化妆品推荐系统\\models\\cosmetics_simple_model', help='模型保存路径')
    parser.add_argument('--data_path', type=str, default='f:\\java\\化妆品推荐系统\\data\\cosmatics dataset.csv', help='数据文件路径')
    args = parser.parse_args()
    return args.train, args.model_path, args.data_path


if __name__ == "__main__":
    # 解析命令行参数
    train_mode, model_path, data_path = parse_args()
    # 运行主函数
    success = main(train_mode=train_mode, model_path=model_path, data_path=data_path)
    exit(0 if success else 1)
