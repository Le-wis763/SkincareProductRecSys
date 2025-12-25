from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import tensorflow as tf
import json
import os
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Dense, Flatten, Concatenate

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局变量
preprocessed_df = None
model = None

# EmbeddingMLPModel 类
class EmbeddingMLPModel:
    def __init__(self, categorical_features_info, numerical_features_info):
        self.categorical_features_info = categorical_features_info
        self.numerical_features_info = numerical_features_info
        self.scalers = {}
        self.model = None
        
    def build_model(self):
        inputs = {}
        embeddings = []
        
        # 处理类别特征
        for feature_name, info in self.categorical_features_info.items():
            input_layer = Input(shape=(1,), name=feature_name)
            inputs[feature_name] = input_layer
            
            embedding_dim = min(50, info['num_classes'] // 2 + 1)
            embedding_layer = Embedding(
                input_dim=info['num_classes'],
                output_dim=embedding_dim,
                name=f"{feature_name}_embedding"
            )(input_layer)
            embedding_layer = Flatten(name=f"{feature_name}_flatten")(embedding_layer)
            embeddings.append(embedding_layer)
        
        # 处理数值特征
        numerical_inputs = []
        for feature_name in self.numerical_features_info:
            input_layer = Input(shape=(1,), name=feature_name)
            inputs[feature_name] = input_layer
            numerical_inputs.append(input_layer)
        
        # 合并所有特征
        all_features = embeddings + numerical_inputs
        x = Concatenate()(all_features) if len(all_features) > 1 else all_features[0]
        
        # MLP 层
        x = Dense(64, activation='relu')(x)
        x = Dense(32, activation='relu')(x)
        x = Dense(16, activation='relu')(x)
        output = Dense(2, activation='softmax')(x)  # 二分类输出
        
        # 构建模型
        self.model = Model(inputs=inputs, outputs=output)
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def predict(self, features):
        # 检查模型是否已构建
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model() 方法")
        
        # 确保输入特征格式正确
        input_dict = {}
        
        # 处理类别特征
        for feature_name in self.categorical_features_info:
            if feature_name in features:
                input_dict[feature_name] = np.array(features[feature_name])
            else:
                input_dict[feature_name] = np.array([0])  # 默认值
        
        # 处理数值特征
        for feature_name in self.numerical_features_info:
            if feature_name in features:
                input_dict[feature_name] = np.array(features[feature_name])
            else:
                input_dict[feature_name] = np.array([0.0])  # 默认值
        
        # 进行预测
        return self.model.predict(input_dict, verbose=0)

# 数据预处理函数
def preprocess_data(file_path):
    try:
        # 加载数据
        df = pd.read_csv(file_path)
        
        # 重命名列名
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
        
        return df
    except Exception as e:
        app.logger.error(f"数据预处理失败: {str(e)}")
        raise

# 准备预测特征函数
def prepare_prediction_features(product_data):
    try:
        features = {}
        
        # 类别特征
        category_mapping = {cat: i for i, cat in enumerate(preprocessed_df['Category'].unique())}
        brand_mapping = {brand: i for i, brand in enumerate(preprocessed_df['Brand'].unique())}
        
        features['Category'] = np.array([category_mapping.get(product_data['Category'], 0)])
        features['Brand'] = np.array([brand_mapping.get(product_data['Brand'], 0)])
        
        # 数值特征
        features['Price'] = np.array([float(product_data['Price'])])
        features['Ingredient_Count'] = np.array([float(product_data['Ingredient_Count'])])
        features['Has_Water'] = np.array([float(product_data['Has_Water'])])
        features['Has_Glycerin'] = np.array([float(product_data['Has_Glycerin'])])
        features['Has_Sodium'] = np.array([float(product_data['Has_Sodium'])])
        features['Has_Acid'] = np.array([float(product_data['Has_Acid'])])
        features['Has_Oil'] = np.array([float(product_data['Has_Oil'])])
        
        return features
    except Exception as e:
        app.logger.error(f"准备特征失败: {str(e)}")
        raise

# 初始化模型
def initialize_model():
    global model, preprocessed_df
    
    # 数据路径 - 更新为正确的绝对路径
    data_path = "../../data/cosmatics dataset.csv"
    
    # 加载和预处理数据
    preprocessed_df = preprocess_data(data_path)
    print(f"成功加载数据集，共包含 {len(preprocessed_df)} 个产品")
    
    # 准备模型信息
    categorical_features_info = {
        'Category': {'num_classes': len(preprocessed_df['Category'].unique())},
        'Brand': {'num_classes': len(preprocessed_df['Brand'].unique())}
    }
    
    numerical_features = ['Price', 'Ingredient_Count', 'Has_Water', 'Has_Glycerin', 
                         'Has_Sodium', 'Has_Acid', 'Has_Oil']
    
    # 构建模型
    model = EmbeddingMLPModel(categorical_features_info, numerical_features)
    model.build_model()
    
    print("模型初始化完成!")
    print(f"类别数量: {len(preprocessed_df['Category'].unique())}")
    print(f"品牌数量: {len(preprocessed_df['Brand'].unique())}")

# 健康检查端点
@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'data_loaded': preprocessed_df is not None,
        'model_loaded': model is not None
    })

# 推荐端点
@app.route('/api/recommend', methods=['POST'])
def recommend_products():
    try:
        data = request.json
        user_skin_types = data.get('skinTypes', [])
        category = data.get('category', None)
        limit = data.get('limit', 10)
        
        # 筛选产品
        filtered_products = preprocessed_df.copy()
        if category:
            filtered_products = filtered_products[filtered_products['Category'] == category]
        
        # 为每个产品生成推荐分数
        scores = []
        for idx, product in filtered_products.iterrows():
            try:
                # 准备特征
                features = prepare_prediction_features(product)
                
                # 预测
                prediction = model.predict(features)
                base_score = prediction[0][1]  # 获取正面推荐的概率
                
                # 根据皮肤类型调整分数
                skin_type_bonus = 0
                for skin_type in user_skin_types:
                    if skin_type in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
                        if skin_type in product and product[skin_type] == 1:
                            skin_type_bonus += 0.1  # 增加10%的分数作为奖励
                
                final_score = base_score + skin_type_bonus
                scores.append((idx, final_score, product))
            except Exception as e:
                app.logger.error(f"预测失败: {str(e)}")
                scores.append((idx, 0, product))
        
        # 排序并返回推荐结果
        scores.sort(key=lambda x: x[1], reverse=True)
        top_products = scores[:limit]
        
        # 格式化返回结果
        recommendations = []
        for idx, score, product in top_products:
            # 提取适用的皮肤类型
            applicable_skin_types = []
            for skin_type in ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']:
                if skin_type in product and product[skin_type] == 1:
                    applicable_skin_types.append(skin_type)
            
            recommendations.append({
                'id': str(product['Name']),
                'name': product['Name'],
                'brand': product['Brand'],
                'price': float(product['Price']),
                'rating': float(product['Rating']),
                'category': product['Category'],
                'ingredients': product['Ingredients'],
                'skinTypes': applicable_skin_types,
                'score': float(score)
            })
        
        return jsonify({
            'recommendations': recommendations,
            'total': len(recommendations)
        })
        
    except Exception as e:
        app.logger.error(f"推荐失败: {str(e)}")
        return jsonify({'error': str(e)}), 500

# 启动服务
if __name__ == '__main__':
    print("启动推荐API服务...")
    initialize_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
