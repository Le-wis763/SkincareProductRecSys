import tensorflow as tf
from tensorflow.keras.layers import (Input, Embedding, Dense, Concatenate, 
                                     BatchNormalization, Dropout, Layer, Reshape)
from tensorflow.keras.models import Model
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import json
import os
import time
import threading

class AttentionLayer(Layer):
    """自定义注意力层，用于捕捉特征之间的交互关系"""
    def __init__(self, units=128, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        self.W = None
        self.b = None
        self.V = None
    
    def build(self, input_shape):
        # 输入形状: (batch_size, features_size)
        self.W = self.add_weight(
            name='attention_W',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_b',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.V = self.add_weight(
            name='attention_V',
            shape=(self.units, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # 输入: (batch_size, features_size)
        # 添加维度用于注意力计算
        x = tf.expand_dims(inputs, axis=1)  # (batch_size, 1, features_size)
        
        # 计算注意力分数
        # (batch_size, 1, features_size) * (features_size, units) = (batch_size, 1, units)
        hidden = tf.tanh(tf.matmul(x, self.W) + self.b)
        
        # 计算注意力权重
        # (batch_size, 1, units) * (units, 1) = (batch_size, 1, 1)
        score = tf.matmul(hidden, self.V)
        attention_weights = tf.nn.softmax(score, axis=1)  # (batch_size, 1, 1)
        
        # 应用注意力权重
        # (batch_size, 1, 1) * (batch_size, 1, features_size) = (batch_size, 1, features_size)
        context_vector = attention_weights * x
        
        # 压缩维度
        # (batch_size, features_size)
        context_vector = tf.reduce_sum(context_vector, axis=1)
        
        # 将原始输入与注意力加权后的特征连接
        output = tf.concat([inputs, context_vector], axis=-1)
        
        return output
    
    def compute_output_shape(self, input_shape):
        # 输出形状: (batch_size, 2 * features_size)
        return (input_shape[0], input_shape[1] * 2)

class MultiHeadAttentionLayer(Layer):
    """多头注意力层，用于从多个角度捕捉特征交互"""
    def __init__(self, num_heads=4, key_dim=64, **kwargs):
        super(MultiHeadAttentionLayer, self).__init__(**kwargs)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim
        )
    
    def call(self, inputs):
        # 输入: (batch_size, features_size)
        # 重塑为 (batch_size, seq_length=1, features_size)
        x = tf.expand_dims(inputs, axis=1)
        
        # 应用多头注意力 (使用相同的query, key, value)
        attention_output = self.attention(query=x, value=x, key=x)
        
        # 压缩维度
        attention_output = tf.squeeze(attention_output, axis=1)
        
        # 连接原始特征和注意力特征
        output = tf.concat([inputs, attention_output], axis=-1)
        
        return output
    
    def compute_output_shape(self, input_shape):
        # 输出形状: (batch_size, 2 * features_size)
        return (input_shape[0], input_shape[1] * 2)

class FeatureInteractionLayer(Layer):
    """特征交互层，用于显式建模特征交叉"""
    def __init__(self, output_dim, **kwargs):
        super(FeatureInteractionLayer, self).__init__(**kwargs)
        self.output_dim = output_dim
        self.interaction_kernel = None
    
    def build(self, input_shape):
        # 输入形状: (batch_size, features_size)
        self.interaction_kernel = self.add_weight(
            name='interaction_kernel',
            shape=(input_shape[-1] * (input_shape[-1] - 1) // 2, self.output_dim),
            initializer='glorot_uniform',
            trainable=True
        )
        super(FeatureInteractionLayer, self).build(input_shape)
    
    def call(self, inputs):
        # 计算特征交叉
        batch_size = tf.shape(inputs)[0]
        feature_size = inputs.shape[1]
        
        # 生成所有特征对的索引
        indices = []
        for i in range(feature_size):
            for j in range(i + 1, feature_size):
                indices.append((i, j))
        
        # 计算特征交叉项
        cross_terms = []
        for i, j in indices:
            cross_term = tf.multiply(inputs[:, i], inputs[:, j])
            cross_terms.append(cross_term)
        
        # 堆叠交叉项
        cross_features = tf.stack(cross_terms, axis=1)
        
        # 应用线性变换
        interaction_output = tf.matmul(cross_features, self.interaction_kernel)
        
        # 连接原始特征和交互特征
        output = tf.concat([inputs, interaction_output], axis=-1)
        
        return output
    
    def compute_output_shape(self, input_shape):
        # 输出形状: (batch_size, features_size + output_dim)
        return (input_shape[0], input_shape[1] + self.output_dim)

class AttentionMLPModel:
    """基于注意力机制的MLP推荐模型"""
    def __init__(self,
                 categorical_columns=None,
                 numeric_columns=None,
                 embedding_dim=32,
                 attention_type='single',  # 'single', 'multi_head', 'feature_interaction'
                 attention_units=128,
                 num_heads=4,
                 key_dim=64,
                 interaction_output_dim=64,
                 hidden_units=(256, 128, 64),
                 dropout_rates=(0.3, 0.3, 0.2),
                 output_dim=5,
                 learning_rate=0.001,
                 optimizer='adam'):
        """
        初始化AttentionMLPModel
        
        参数:
        categorical_columns: 分类特征列名列表
        numeric_columns: 数值特征列名列表
        embedding_dim: 嵌入维度
        attention_type: 注意力类型 ('single', 'multi_head', 'feature_interaction')
        attention_units: 单头注意力的单元数
        num_heads: 多头注意力的头数
        key_dim: 多头注意力的key维度
        interaction_output_dim: 特征交互层的输出维度
        hidden_units: 隐藏层单元数元组
        dropout_rates: Dropout率元组
        output_dim: 输出维度
        learning_rate: 学习率
        optimizer: 优化器名称
        """
        self.categorical_columns = categorical_columns or []
        self.numeric_columns = numeric_columns or []
        self.embedding_dim = embedding_dim
        self.attention_type = attention_type
        self.attention_units = attention_units
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.interaction_output_dim = interaction_output_dim
        self.hidden_units = hidden_units
        self.dropout_rates = dropout_rates
        self.output_dim = output_dim
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        
        # 数据处理组件
        self.label_encoder = None
        self.scaler = None
        self.categorical_encoders = {}
        self.categorical_sizes = {}
        
        # 模型组件
        self.model = None
        
        # 缓存系统
        self._prediction_cache = {}
        self._cache_size = 10000
        self._cache_lock = threading.RLock()
        
    def preprocess_data(self, data, is_training=True):
        """
        预处理数据，包括编码分类特征和标准化数值特征
        
        参数:
        data: 包含所有特征的数据框
        is_training: 是否为训练阶段
        
        返回:
        X: 预处理后的特征
        y: 预处理后的标签（如果存在）
        """
        # 处理特征
        processed_features = []
        
        # 编码分类特征
        for col in self.categorical_columns:
            if col in data.columns:
                if is_training:
                    # 训练阶段：创建编码器
                    encoder = LabelEncoder()
                    encoded = encoder.fit_transform(data[col])
                    self.categorical_encoders[col] = encoder
                    self.categorical_sizes[col] = len(encoder.classes_)
                else:
                    # 预测阶段：使用已有的编码器
                    if col not in self.categorical_encoders:
                        raise ValueError(f"编码器未找到: {col}")
                    
                    # 处理未知类别
                    encoder = self.categorical_encoders[col]
                    # 将未知类别映射到一个新的索引
                    encoded = []
                    for val in data[col]:
                        if val in encoder.classes_:
                            encoded.append(encoder.transform([val])[0])
                        else:
                            # 对于未知类别，使用一个超出范围的索引
                            encoded.append(len(encoder.classes_))
                    encoded = np.array(encoded)
                
                processed_features.append(encoded)
        
        # 标准化数值特征
        numeric_features = []
        for col in self.numeric_columns:
            if col in data.columns:
                feature_data = data[col].fillna(data[col].median()).values.reshape(-1, 1)
                numeric_features.append(feature_data)
        
        if numeric_features:
            numeric_features = np.hstack(numeric_features)
            if is_training:
                # 训练阶段：创建并拟合标准化器
                self.scaler = StandardScaler()
                numeric_features = self.scaler.fit_transform(numeric_features)
            else:
                # 预测阶段：使用已有的标准化器
                if self.scaler is None:
                    raise ValueError("标准化器未找到")
                numeric_features = self.scaler.transform(numeric_features)
            
            # 将数值特征添加到处理后的特征列表
            for i in range(numeric_features.shape[1]):
                processed_features.append(numeric_features[:, i])
        
        # 合并所有特征
        X = np.column_stack(processed_features) if processed_features else None
        
        # 处理标签
        y = None
        if 'category' in data.columns and is_training:
            # 训练阶段：创建并拟合标签编码器
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(data['category'])
        
        return X, y
    
    def build_model(self):
        """
        构建带有注意力机制的MLP模型
        """
        # 创建输入层
        inputs = []
        embedding_layers = []
        
        # 为每个分类特征创建嵌入层
        for i, col in enumerate(self.categorical_columns):
            input_layer = Input(shape=(1,), name=f"input_{col}")
            inputs.append(input_layer)
            
            # 嵌入层，词汇表大小+1用于处理未知类别
            vocab_size = self.categorical_sizes.get(col, 10) + 1
            embedding = Embedding(
                input_dim=vocab_size,
                output_dim=self.embedding_dim,
                input_length=1,
                name=f"embedding_{col}"
            )(input_layer)
            embedding = Reshape((self.embedding_dim,))(embedding)  # 展平嵌入
            embedding_layers.append(embedding)
        
        # 为每个数值特征创建输入层
        numeric_inputs = []
        for col in self.numeric_columns:
            input_layer = Input(shape=(1,), name=f"input_{col}")
            inputs.append(input_layer)
            numeric_inputs.append(input_layer)
        
        # 合并所有特征
        x = Concatenate()(embedding_layers + numeric_inputs)
        
        # 添加注意力层
        if self.attention_type == 'single':
            x = AttentionLayer(units=self.attention_units)(x)
        elif self.attention_type == 'multi_head':
            x = MultiHeadAttentionLayer(num_heads=self.num_heads, key_dim=self.key_dim)(x)
        elif self.attention_type == 'feature_interaction':
            x = FeatureInteractionLayer(output_dim=self.interaction_output_dim)(x)
        
        # 添加批标准化
        x = BatchNormalization()(x)
        
        # 添加隐藏层
        for i, (units, dropout_rate) in enumerate(zip(self.hidden_units, self.dropout_rates)):
            x = Dense(units, activation='relu', name=f"hidden_{i}")(x)
            x = BatchNormalization()(x)
            x = Dropout(dropout_rate)(x)
        
        # 输出层
        outputs = Dense(self.output_dim, activation='softmax', name="output")(x)
        
        # 创建模型
        self.model = Model(inputs=inputs, outputs=outputs)
        
        # 编译模型
        if self.optimizer == 'adam':
            optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        elif self.optimizer == 'rmsprop':
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=self.learning_rate)
        elif self.optimizer == 'sgd':
            optimizer = tf.keras.optimizers.SGD(learning_rate=self.learning_rate)
        else:
            raise ValueError(f"未知的优化器: {self.optimizer}")
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X, y, X_val=None, y_val=None, epochs=50, batch_size=32, callbacks=None):
        """
        训练模型
        
        参数:
        X: 训练特征
        y: 训练标签
        X_val: 验证特征
        y_val: 验证标签
        epochs: 训练轮数
        batch_size: 批处理大小
        callbacks: 回调函数列表
        
        返回:
        history: 训练历史
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用build_model()")
        
        # 准备输入数据
        train_inputs = self._prepare_model_inputs(X)
        
        validation_data = None
        if X_val is not None and y_val is not None:
            val_inputs = self._prepare_model_inputs(X_val)
            validation_data = (val_inputs, y_val)
        
        # 训练模型
        history = self.model.fit(
            train_inputs,
            y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X, y):
        """
        评估模型性能
        
        参数:
        X: 评估特征
        y: 评估标签
        
        返回:
        accuracy: 准确率
        report: 分类报告
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用build_model()")
        
        # 准备输入数据
        eval_inputs = self._prepare_model_inputs(X)
        
        # 评估模型
        loss, accuracy = self.model.evaluate(eval_inputs, y, verbose=0)
        
        # 生成预测
        y_pred = self.model.predict(eval_inputs)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # 生成分类报告
        if self.label_encoder:
            target_names = self.label_encoder.classes_
        else:
            target_names = [f"class_{i}" for i in range(self.output_dim)]
        
        report = classification_report(y, y_pred_classes, target_names=target_names)
        
        return accuracy, report
    
    def predict(self, X):
        """
        预测类别概率
        
        参数:
        X: 预测特征
        
        返回:
        y_pred: 预测概率
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用build_model()")
        
        # 准备输入数据
        pred_inputs = self._prepare_model_inputs(X)
        
        # 生成预测
        y_pred = self.model.predict(pred_inputs)
        
        return y_pred
    
    def plot_history(self, history):
        """
        绘制训练历史
        
        参数:
        history: 训练历史
        """
        # 绘制准确率
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history.history:
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # 绘制损失
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        if 'val_loss' in history.history:
            plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, model_path):
        """
        保存模型和相关配置
        
        参数:
        model_path: 模型保存路径
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用build_model()")
        
        # 创建保存目录
        os.makedirs(model_path, exist_ok=True)
        
        # 保存模型架构和权重
        self.model.save(os.path.join(model_path, 'keras_model'))
        
        # 保存配置信息
        config = {
            'categorical_columns': self.categorical_columns,
            'numeric_columns': self.numeric_columns,
            'embedding_dim': self.embedding_dim,
            'attention_type': self.attention_type,
            'attention_units': self.attention_units,
            'num_heads': self.num_heads,
            'key_dim': self.key_dim,
            'interaction_output_dim': self.interaction_output_dim,
            'hidden_units': list(self.hidden_units),
            'dropout_rates': list(self.dropout_rates),
            'output_dim': self.output_dim,
            'learning_rate': self.learning_rate,
            'optimizer': self.optimizer,
            'categorical_sizes': self.categorical_sizes
        }
        
        with open(os.path.join(model_path, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        # 保存编码器
        encoders_dir = os.path.join(model_path, 'encoders')
        os.makedirs(encoders_dir, exist_ok=True)
        
        # 保存分类特征编码器
        for col, encoder in self.categorical_encoders.items():
            encoder_path = os.path.join(encoders_dir, f'{col}_encoder.json')
            with open(encoder_path, 'w') as f:
                json.dump({
                    'classes': encoder.classes_.tolist()
                }, f)
        
        # 保存标签编码器
        if self.label_encoder:
            label_encoder_path = os.path.join(encoders_dir, 'label_encoder.json')
            with open(label_encoder_path, 'w') as f:
                json.dump({
                    'classes': self.label_encoder.classes_.tolist()
                }, f)
        
        # 保存标准化器
        if self.scaler:
            scaler_path = os.path.join(encoders_dir, 'scaler.json')
            with open(scaler_path, 'w') as f:
                json.dump({
                    'mean': self.scaler.mean_.tolist(),
                    'scale': self.scaler.scale_.tolist()
                }, f)
    
    @classmethod
    def load_model(cls, model_path):
        """
        加载保存的模型
        
        参数:
        model_path: 模型保存路径
        
        返回:
        model: 加载的模型实例
        """
        # 加载配置
        config_path = os.path.join(model_path, 'config.json')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # 创建模型实例
        model = cls(
            categorical_columns=config.get('categorical_columns', []),
            numeric_columns=config.get('numeric_columns', []),
            embedding_dim=config.get('embedding_dim', 32),
            attention_type=config.get('attention_type', 'single'),
            attention_units=config.get('attention_units', 128),
            num_heads=config.get('num_heads', 4),
            key_dim=config.get('key_dim', 64),
            interaction_output_dim=config.get('interaction_output_dim', 64),
            hidden_units=tuple(config.get('hidden_units', [256, 128, 64])),
            dropout_rates=tuple(config.get('dropout_rates', [0.3, 0.3, 0.2])),
            output_dim=config.get('output_dim', 5),
            learning_rate=config.get('learning_rate', 0.001),
            optimizer=config.get('optimizer', 'adam')
        )
        
        # 加载模型权重
        keras_model_path = os.path.join(model_path, 'keras_model')
        if not os.path.exists(keras_model_path):
            raise FileNotFoundError(f"Keras模型不存在: {keras_model_path}")
        
        model.model = tf.keras.models.load_model(keras_model_path, custom_objects={
            'AttentionLayer': AttentionLayer,
            'MultiHeadAttentionLayer': MultiHeadAttentionLayer,
            'FeatureInteractionLayer': FeatureInteractionLayer
        })
        
        # 加载编码器
        encoders_dir = os.path.join(model_path, 'encoders')
        
        # 加载分类特征编码器
        for col in model.categorical_columns:
            encoder_path = os.path.join(encoders_dir, f'{col}_encoder.json')
            if os.path.exists(encoder_path):
                with open(encoder_path, 'r') as f:
                    encoder_data = json.load(f)
                encoder = LabelEncoder()
                encoder.classes_ = np.array(encoder_data['classes'])
                model.categorical_encoders[col] = encoder
        
        # 加载标签编码器
        label_encoder_path = os.path.join(encoders_dir, 'label_encoder.json')
        if os.path.exists(label_encoder_path):
            with open(label_encoder_path, 'r') as f:
                encoder_data = json.load(f)
            model.label_encoder = LabelEncoder()
            model.label_encoder.classes_ = np.array(encoder_data['classes'])
        
        # 加载标准化器
        scaler_path = os.path.join(encoders_dir, 'scaler.json')
        if os.path.exists(scaler_path):
            with open(scaler_path, 'r') as f:
                scaler_data = json.load(f)
            model.scaler = StandardScaler()
            model.scaler.mean_ = np.array(scaler_data['mean'])
            model.scaler.scale_ = np.array(scaler_data['scale'])
        
        # 加载分类特征大小
        model.categorical_sizes = config.get('categorical_sizes', {})
        
        return model
    
    def _prepare_model_inputs(self, X):
        """
        准备模型输入数据
        
        参数:
        X: 预处理后的特征数组
        
        返回:
        inputs_list: 模型输入列表
        """
        inputs_list = []
        current_idx = 0
        
        # 分类特征输入
        for _ in self.categorical_columns:
            # 每个分类特征是单个值
            inputs_list.append(X[:, current_idx:current_idx+1])
            current_idx += 1
        
        # 数值特征输入
        for _ in self.numeric_columns:
            # 每个数值特征是单个值
            inputs_list.append(X[:, current_idx:current_idx+1])
            current_idx += 1
        
        return inputs_list
    
    def _generate_cache_key(self, features):
        """
        为给定的特征生成缓存键
        
        参数:
        features: 用户特征字典
        
        返回:
        cache_key: 缓存键字符串
        """
        # 创建一个有序的键值对字符串作为缓存键
        sorted_features = sorted(features.items())
        cache_key = "_".join([f"{k}:{v}" for k, v in sorted_features])
        return cache_key
    
    def predict_with_loaded_model(self, user_features, use_cache=True):
        """
        使用加载的模型进行单个预测
        
        参数:
        user_features: 用户特征字典
        use_cache: 是否使用缓存
        
        返回:
        result: 预测结果字典
        """
        if use_cache:
            cache_key = self._generate_cache_key(user_features)
            with self._cache_lock:
                if cache_key in self._prediction_cache:
                    return self._prediction_cache[cache_key]
        
        # 创建临时数据框
        temp_df = pd.DataFrame([user_features])
        
        # 预处理数据
        X, _ = self.preprocess_data(temp_df, is_training=False)
        
        # 准备模型输入
        model_inputs = self._prepare_model_inputs(X)
        
        # 进行预测
        pred_probs = self.model.predict(model_inputs, verbose=0)[0]
        
        # 获取预测类别
        predicted_class_idx = np.argmax(pred_probs)
        
        # 构建结果
        result = {
            'category': predicted_class_idx,
            'probabilities': pred_probs.tolist(),
            'confidence': float(pred_probs[predicted_class_idx])
        }
        
        # 转换类别索引为原始标签
        if self.label_encoder:
            result['category'] = self.label_encoder.inverse_transform([predicted_class_idx])[0]
            # 构建带标签的概率字典
            result['probabilities'] = dict(zip(
                self.label_encoder.classes_.tolist(),
                pred_probs.tolist()
            ))
        
        # 存入缓存
        if use_cache:
            with self._cache_lock:
                # 检查缓存大小，如果超过则删除最旧的条目
                if len(self._prediction_cache) >= self._cache_size:
                    # 删除第一个添加的条目
                    oldest_key = next(iter(self._prediction_cache))
                    del self._prediction_cache[oldest_key]
                self._prediction_cache[cache_key] = result
        
        return result
    
    def batch_predict_with_loaded_model(self, users, batch_size=64, use_cache=True):
        """
        批量预测
        
        参数:
        users: 用户特征字典列表
        batch_size: 批处理大小
        use_cache: 是否使用缓存
        
        返回:
        results: 预测结果列表
        """
        results = []
        uncached_users = []
        uncached_indices = []
        
        # 检查缓存
        if use_cache:
            for i, user in enumerate(users):
                cache_key = self._generate_cache_key(user)
                with self._cache_lock:
                    if cache_key in self._prediction_cache:
                        results.append({
                            'prediction': self._prediction_cache[cache_key],
                            'cache_used': True
                        })
                    else:
                        uncached_users.append(user)
                        uncached_indices.append(i)
        else:
            uncached_users = users
            uncached_indices = list(range(len(users)))
            results = [None] * len(users)  # 初始化结果列表
        
        # 对未缓存的用户进行批量预测
        if uncached_users:
            # 将用户特征转换为数据框
            temp_df = pd.DataFrame(uncached_users)
            
            # 预处理数据
            X, _ = self.preprocess_data(temp_df, is_training=False)
            
            # 分批处理
            for start_idx in range(0, len(uncached_users), batch_size):
                end_idx = min(start_idx + batch_size, len(uncached_users))
                batch_X = X[start_idx:end_idx]
                batch_users = uncached_users[start_idx:end_idx]
                batch_indices = uncached_indices[start_idx:end_idx]
                
                # 准备模型输入
                model_inputs = self._prepare_model_inputs(batch_X)
                
                # 进行预测
                batch_pred_probs = self.model.predict(model_inputs, verbose=0)
                
                # 处理每个预测结果
                for i, (pred_probs, user) in enumerate(zip(batch_pred_probs, batch_users)):
                    predicted_class_idx = np.argmax(pred_probs)
                    
                    # 构建结果
                    result = {
                        'category': predicted_class_idx,
                        'probabilities': pred_probs.tolist(),
                        'confidence': float(pred_probs[predicted_class_idx])
                    }
                    
                    # 转换类别索引为原始标签
                    if self.label_encoder:
                        result['category'] = self.label_encoder.inverse_transform([predicted_class_idx])[0]
                        # 构建带标签的概率字典
                        result['probabilities'] = dict(zip(
                            self.label_encoder.classes_.tolist(),
                            pred_probs.tolist()
                        ))
                    
                    # 存入缓存
                    if use_cache:
                        cache_key = self._generate_cache_key(user)
                        with self._cache_lock:
                            # 检查缓存大小
                            if len(self._prediction_cache) >= self._cache_size:
                                oldest_key = next(iter(self._prediction_cache))
                                del self._prediction_cache[oldest_key]
                            self._prediction_cache[cache_key] = result
                    
                    # 存储结果
                    if use_cache:
                        results.append({
                            'prediction': result,
                            'cache_used': False
                        })
                    else:
                        results[batch_indices[i]] = {
                            'prediction': result,
                            'cache_used': False
                        }
        
        return results
    
    def clear_prediction_cache(self):
        """
        清除预测缓存
        """
        with self._cache_lock:
            self._prediction_cache.clear()
        return True
    
    def set_cache_size(self, cache_size):
        """
        设置缓存大小
        
        参数:
        cache_size: 新的缓存大小
        """
        with self._cache_lock:
            self._cache_size = max(0, int(cache_size))
            # 如果当前缓存大小超过新的限制，删除多余的条目
            while len(self._prediction_cache) > self._cache_size:
                oldest_key = next(iter(self._prediction_cache))
                del self._prediction_cache[oldest_key]
        return True
    
    def benchmark_prediction_speed(self, users, num_runs=100, use_cache=True):
        """
        性能基准测试
        
        参数:
        users: 用于测试的用户特征列表
        num_runs: 运行次数
        use_cache: 是否使用缓存
        
        返回:
        stats: 性能统计信息
        """
        # 清除缓存以确保冷启动测试
        self.clear_prediction_cache()
        
        # 准备测试数据
        if len(users) > 100:  # 限制测试用户数量
            users = users[:100]
        
        # 预热模型
        if users:
            self.batch_predict_with_loaded_model(users[:5], use_cache=use_cache)
        
        # 计时开始
        start_time = time.time()
        total_predictions = 0
        
        # 运行多次测试
        for _ in range(num_runs):
            results = self.batch_predict_with_loaded_model(users, use_cache=use_cache)
            total_predictions += len(results)
        
        # 计时结束
        end_time = time.time()
        total_time = end_time - start_time
        
        # 计算统计信息
        stats = {
            'total_runs': num_runs,
            'total_predictions': total_predictions,
            'total_time_ms': total_time * 1000,
            'avg_time_per_run_ms': (total_time * 1000) / num_runs,
            'avg_prediction_time_ms': (total_time * 1000) / total_predictions,
            'predictions_per_second': total_predictions / total_time
        }
        
        # 添加缓存统计
        if use_cache:
            with self._cache_lock:
                stats['cache_size'] = len(self._prediction_cache)
                # 计算缓存命中率（粗略估计）
                total_ops = num_runs * len(users)
                cache_hits = total_ops - len(self._prediction_cache)  # 假设第一次都未命中
                stats['cache_hits'] = cache_hits if cache_hits >= 0 else 0
                stats['cache_hit_rate'] = stats['cache_hits'] / total_ops if total_ops > 0 else 0
        
        return stats
    
    def export_model_info(self):
        """
        导出模型信息
        
        返回:
        model_info: 模型信息字典
        """
        model_info = {
            'model_type': 'AttentionMLPModel',
            'attention_type': self.attention_type,
            'architecture': {
                'embedding_dim': self.embedding_dim,
                'hidden_layers': list(self.hidden_units),
                'dropout_rates': list(self.dropout_rates),
                'output_dim': self.output_dim
            },
            'features': {
                'categorical_columns': self.categorical_columns,
                'numeric_columns': self.numeric_columns,
                'categorical_sizes': self.categorical_sizes
            },
            'training': {
                'learning_rate': self.learning_rate,
                'optimizer': self.optimizer
            },
            'cache': {
                'current_size': len(self._prediction_cache),
                'max_size': self._cache_size
            }
        }
        
        # 如果有标签编码器，添加类别信息
        if self.label_encoder:
            model_info['classes'] = self.label_encoder.classes_.tolist()
        
        return model_info

def create_sample_data(n_samples=1000):
    """
    创建示例数据
    
    参数:
    n_samples: 样本数量
    
    返回:
    data: 示例数据框
    """
    np.random.seed(42)
    
    # 生成示例数据
    genders = np.random.choice(['Male', 'Female'], size=n_samples)
    ages = np.random.randint(18, 65, size=n_samples)
    locations = np.random.choice(['East', 'West', 'North', 'South'], size=n_samples)
    incomes = np.random.randint(20000, 150000, size=n_samples)
    spending_scores = np.random.randint(1, 100, size=n_samples)
    
    # 根据特征生成更真实的类别分布
    # 例如，女性更可能购买化妆品和护肤品
    # 年龄较大的用户更可能购买护肤品
    # 收入较高的用户更可能购买香水
    
    # 基础概率
    base_probs = np.array([0.3, 0.25, 0.2, 0.15, 0.1])  # [Skin Care, Makeup, Hair Care, Fragrance, Tools]
    
    categories = []
    for i in range(n_samples):
        probs = base_probs.copy()
        
        # 性别影响
        if genders[i] == 'Female':
            probs[1] *= 1.5  # 增加化妆品的概率
        else:
            probs[2] *= 1.3  # 增加护发产品的概率
        
        # 年龄影响
        if ages[i] > 40:
            probs[0] *= 1.5  # 增加护肤品的概率
        else:
            probs[1] *= 1.2  # 年轻人更喜欢化妆品
        
        # 收入影响
        if incomes[i] > 80000:
            probs[3] *= 1.5  # 高收入用户更喜欢香水
        
        # 消费评分影响
        if spending_scores[i] > 70:
            probs *= 1.1  # 增加所有类别的概率
        
        # 归一化概率
        probs = probs / probs.sum()
        
        # 选择类别
        category = np.random.choice(['Skin Care', 'Makeup', 'Hair Care', 'Fragrance', 'Tools'], p=probs)
        categories.append(category)
    
    # 创建DataFrame
    data = pd.DataFrame({
        'gender': genders,
        'age': ages,
        'location': locations,
        'income': incomes,
        'spending_score': spending_scores,
        'category': categories
    })
    
    return data

def demo():
    """
    演示AttentionMLPModel的使用
    """
    print("=== 化妆品推荐系统 - 注意力机制模型演示 ===")
    
    # 1. 创建示例数据
    print("\n1. 创建示例数据...")
    data = create_sample_data(n_samples=2000)
    print(f"创建了 {len(data)} 条示例数据")
    print("数据概览:")
    print(data.head())
    
    # 2. 初始化模型
    print("\n2. 初始化注意力机制模型...")
    model = AttentionMLPModel(
        categorical_columns=['gender', 'location'],
        numeric_columns=['age', 'income', 'spending_score'],
        embedding_dim=32,
        attention_type='multi_head',  # 使用多头注意力
        num_heads=4,
        key_dim=64,
        hidden_units=(256, 128, 64),
        dropout_rates=(0.3, 0.3, 0.2),
        output_dim=5,
        learning_rate=0.001
    )
    
    # 3. 预处理数据
    print("\n3. 预处理数据...")
    X, y = model.preprocess_data(data, is_training=True)
    print(f"特征形状: {X.shape}")
    print(f"标签形状: {y.shape}")
    
    # 4. 拆分训练集和测试集
    from sklearn.model_selection import train_test_split
    print("\n4. 拆分数据集...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42
    )
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")
    
    # 5. 构建模型
    print("\n5. 构建模型...")
    model.build_model()
    model.model.summary()
    
    # 6. 训练模型
    print("\n6. 训练模型...")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )
    ]
    
    history = model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=30,
        batch_size=32,
        callbacks=callbacks
    )
    
    # 7. 评估模型
    print("\n7. 评估模型性能...")
    accuracy, report = model.evaluate(X_test, y_test)
    print(f"测试集准确率: {accuracy:.4f}")
    print("分类报告:")
    print(report)
    
    # 8. 绘制训练历史
    print("\n8. 绘制训练历史...")
    model.plot_history(history)
    
    # 9. 保存模型
    print("\n9. 保存模型...")
    model_path = 'models/attention_mlp_model'
    model.save_model(model_path)
    print(f"模型已保存到: {model_path}")
    
    # 10. 加载模型
    print("\n10. 加载模型...")
    loaded_model = AttentionMLPModel.load_model(model_path)
    print("模型加载成功")
    
    # 11. 单条预测
    print("\n11. 单条预测演示...")
    user_features = {
        'gender': 'Female',
        'age': 32,
        'location': 'East',
        'income': 85000,
        'spending_score': 88
    }
    prediction = loaded_model.predict_with_loaded_model(user_features)
    print("用户特征:", user_features)
    print("预测结果:")
    print(f"  推荐类别: {prediction['category']}")
    print(f"  置信度: {prediction['confidence']:.4f}")
    print("  类别概率:", prediction['probabilities'])
    
    # 12. 批量预测
    print("\n12. 批量预测演示...")
    users = [
        {
            'gender': 'Female',
            'age': 28,
            'location': 'North',
            'income': 72000,
            'spending_score': 76
        },
        {
            'gender': 'Male',
            'age': 45,
            'location': 'West',
            'income': 120000,
            'spending_score': 65
        },
        {
            'gender': 'Female',
            'age': 22,
            'location': 'South',
            'income': 45000,
            'spending_score': 92
        }
    ]
    
    batch_predictions = loaded_model.batch_predict_with_loaded_model(users)
    print("批量预测结果:")
    for i, (user, pred_result) in enumerate(zip(users, batch_predictions)):
        print(f"\n用户 {i+1}:")
        print(f"  特征: {user}")
        print(f"  推荐类别: {pred_result['prediction']['category']}")
        print(f"  置信度: {pred_result['prediction']['confidence']:.4f}")
        print(f"  使用缓存: {pred_result['cache_used']}")
    
    # 13. 性能基准测试
    print("\n13. 性能基准测试...")
    # 使用缓存的性能
    cache_stats = loaded_model.benchmark_prediction_speed(users, num_runs=100, use_cache=True)
    print("使用缓存的性能:")
    print(f"  平均预测时间: {cache_stats['avg_prediction_time_ms']:.4f} ms")
    print(f"  每秒预测数: {cache_stats['predictions_per_second']:.2f}")
    print(f"  缓存命中率: {cache_stats['cache_hit_rate']*100:.2f}%")
    
    # 不使用缓存的性能
    no_cache_stats = loaded_model.benchmark_prediction_speed(users, num_runs=100, use_cache=False)
    print("不使用缓存的性能:")
    print(f"  平均预测时间: {no_cache_stats['avg_prediction_time_ms']:.4f} ms")
    print(f"  每秒预测数: {no_cache_stats['predictions_per_second']:.2f}")
    
    # 14. 导出模型信息
    print("\n14. 导出模型信息...")
    model_info = loaded_model.export_model_info()
    print("模型信息:")
    print(f"  模型类型: {model_info['model_type']}")
    print(f"  注意力类型: {model_info['attention_type']}")
    print(f"  嵌入维度: {model_info['architecture']['embedding_dim']}")
    print(f"  隐藏层: {model_info['architecture']['hidden_layers']}")
    print(f"  特征列: {', '.join(model_info['features']['categorical_columns'] + model_info['features']['numeric_columns'])}")
    
    print("\n=== 演示完成 ===")

if __name__ == "__main__":
    demo()
