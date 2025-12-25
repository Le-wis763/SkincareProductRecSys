#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Embedding+MLP模型实现

该模块使用TensorFlow实现了一个结合Embedding层和MLP(多层感知机)的深度学习模型，
适用于处理包含类别特征的分类或回归任务。
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os


class EmbeddingMLPModel:
    """
    Embedding+MLP模型类
    
    该类封装了一个结合Embedding层和MLP的深度学习模型，支持处理混合特征（类别特征和数值特征）。
    """
    
    def __init__(self):
        """
        初始化模型类
        """
        self.model = None
        self.embedding_sizes = None
        self.label_encoders = None
        self.numeric_scaler = None
        self.categorical_features = None
        self.numeric_features = None
        self.num_classes = None
        self._prediction_cache = {}
        self._cache_size = 100
        
    def preprocess_data(self, data, categorical_cols, numeric_cols=None, target_col=None):
        """
        数据预处理函数
        
        Args:
            data: 输入数据集（字典或DataFrame格式）
            categorical_cols: 类别特征列名列表
            numeric_cols: 数值特征列名列表，默认为None
            target_col: 目标变量列名，默认为None
            
        Returns:
            处理后的特征和目标变量（如果提供）
        """
        # 存储特征信息
        self.categorical_features = categorical_cols
        self.numeric_features = numeric_cols if numeric_cols else []
        
        # 初始化编码器和缩放器
        self.label_encoders = {}
        self.numeric_scaler = StandardScaler()
        
        # 首先确定样本数量
        n_samples = None
        for col in list(data.keys()):
            if hasattr(data[col], '__len__'):
                n_samples = len(data[col])
                break
        
        if n_samples is None:
            raise ValueError("无法确定样本数量")
        
        print(f"确定样本数量: {n_samples}")
        
        # 处理类别特征
        features = []
        for col in categorical_cols:
            if col not in data:
                print(f"警告: 类别特征 {col} 不存在，跳过")
                continue
                
            le = LabelEncoder()
            try:
                # 假设data是字典格式
                encoded = le.fit_transform(data[col])
                print(f"编码类别特征 {col}: {len(le.classes_)} 个类别")
            except Exception as e:
                print(f"编码类别特征 {col} 时出错: {e}")
                # 创建默认编码
                encoded = np.zeros(n_samples, dtype=int)
            
            self.label_encoders[col] = le
            # 每个类别特征作为单独的输入
            features.append(encoded.reshape(-1, 1))
        
        # 处理数值特征
        numeric_data_list = []
        if numeric_cols:
            for col in numeric_cols:
                if col not in data:
                    print(f"警告: 数值特征 {col} 不存在，跳过")
                    continue
                    
                try:
                    # 转换为数值
                    numeric_vals = np.array(data[col], dtype=float)
                    numeric_data_list.append(numeric_vals)
                    print(f"添加数值特征 {col}")
                except Exception as e:
                    print(f"处理数值特征 {col} 时出错: {e}")
                    # 添加默认值
                    numeric_data_list.append(np.zeros(n_samples))
            
            if numeric_data_list:
                # 水平堆叠所有数值特征
                numeric_inputs = np.column_stack(numeric_data_list)
                # 缩放数值特征
                try:
                    numeric_inputs = self.numeric_scaler.fit_transform(numeric_inputs)
                    features.append(numeric_inputs)
                except Exception as e:
                    print(f"缩放数值特征时出错: {e}")
                    features.append(numeric_inputs)  # 使用原始值
        
        # 验证所有特征的样本数量是否一致
        for i, feat in enumerate(features):
            if len(feat) != n_samples:
                print(f"警告: 特征 {i} 的样本数量 ({len(feat)}) 与预期 ({n_samples}) 不一致")
        
        # 处理目标变量
        target = None
        if target_col and target_col in data:
            try:
                target = np.array(data[target_col])
                print(f"目标变量形状: {target.shape}")
                
                # 如果目标变量是分类变量，进行编码
                if len(np.unique(target)) < len(target) * 0.05:  # 简单判断是否为分类变量
                    try:
                        target_le = LabelEncoder()
                        target = target_le.fit_transform(target)
                        self.num_classes = len(np.unique(target))
                        print(f"目标变量编码为 {self.num_classes} 个类别")
                    except:
                        print("目标变量编码失败，保持原样")
            except Exception as e:
                print(f"处理目标变量时出错: {e}")
                # 创建默认目标
                target = np.zeros(n_samples)
        
        # 计算embedding大小
        self.embedding_sizes = {}
        for i, col in enumerate(categorical_cols):
            if col in self.label_encoders:
                # 类别数量
                n_categories = len(self.label_encoders[col].classes_)
                # 通常embedding大小为类别数量的平方根或最小值为2
                embedding_size = min(50, max(2, int(n_categories ** 0.5)))
                self.embedding_sizes[col] = embedding_size
                print(f"特征 {col} 的Embedding大小: {embedding_size}")
        
        return features, target
    
    def _attention_layer(self, inputs, units=64):
        """
        注意力机制层
        
        Args:
            inputs: 输入张量
            units: 注意力层的单位数
            
        Returns:
            注意力加权后的特征
        """
        # 注意力权重计算
        attention_scores = tf.keras.layers.Dense(units, activation='tanh')(inputs)
        attention_scores = tf.keras.layers.Dense(1, activation='sigmoid')(attention_scores)
        
        # 加权特征
        attention_weighted = inputs * attention_scores
        
        # 应用全局上下文
        context_vector = tf.keras.layers.GlobalAveragePooling1D()(attention_weighted)
        
        # 残差连接
        output = tf.keras.layers.Add()([tf.keras.layers.Flatten()(inputs), context_vector])
        
        return output
    
    def build_model(self, categorical_dims, embedding_dims=None, hidden_layers=[256, 128, 64], 
                   activation='gelu', output_activation='softmax', learning_rate=0.001,
                   dropout_rate=0.3, l2_reg=0.001, use_attention=True,
                   optimizer_type='adamw'):
        """
        构建Embedding+MLP模型
        
        Args:
            categorical_dims: 每个类别特征的维度（类别数量）
            embedding_dims: 每个类别特征的embedding维度，如果为None则自动计算
            hidden_layers: 隐藏层神经元数量列表
            activation: 隐藏层激活函数
            output_activation: 输出层激活函数
            learning_rate: 学习率
            dropout_rate: Dropout率
            l2_reg: L2正则化系数
            use_attention: 是否使用注意力机制
            optimizer_type: 优化器类型 ('adam', 'adamw', 'nadam')
            
        Returns:
            构建好的TensorFlow模型
        """
        # 输入层
        inputs = []
        embedding_layers = []
        
        # 为每个类别特征创建Embedding层
        for i, dim in enumerate(categorical_dims):
            # 输入层
            input_layer = tf.keras.layers.Input(shape=(1,), name=f'cat_input_{i}')
            inputs.append(input_layer)
            
            # Embedding层
            embedding_dim = embedding_dims[i] if embedding_dims and i < len(embedding_dims) else \
                          min(50, max(2, int(dim ** 0.5)))
            
            # 使用更高级的Embedding初始化方法
            embedding_layer = tf.keras.layers.Embedding(
                input_dim=dim,
                output_dim=embedding_dim,
                input_length=1,
                name=f'embedding_{i}',
                embeddings_initializer=tf.keras.initializers.GlorotUniform()
            )(input_layer)
            
            # 展平Embedding输出
            embedding_layer = tf.keras.layers.Flatten()(embedding_layer)
            embedding_layers.append(embedding_layer)
        
        # 如果有数值特征，添加数值特征输入
        if self.numeric_features:
            numeric_input = tf.keras.layers.Input(shape=(len(self.numeric_features),), name='numeric_input')
            inputs.append(numeric_input)
            embedding_layers.append(numeric_input)
        
        # 连接所有特征
        if len(embedding_layers) > 1:
            x = tf.keras.layers.Concatenate()(embedding_layers)
        else:
            x = embedding_layers[0]
        
        # 添加特征归一化
        x = tf.keras.layers.BatchNormalization()(x)
        
        # 使用注意力机制（如果启用）
        if use_attention and x.shape[1] > 1:  # 确保有足够的特征维度
            # 重塑以适应注意力层
            attention_input = tf.keras.layers.Reshape((x.shape[1], 1))(x)
            x = self._attention_layer(attention_input)
        
        # 添加隐藏层
        for units in hidden_layers:
            # 使用残差连接的密集层
            residual = tf.keras.layers.Dense(
                units,
                kernel_regularizer=tf.keras.regularizers.L2(l2_reg)
            )(x)
            
            x = tf.keras.layers.Dense(
                units, 
                activation=activation,
                kernel_regularizer=tf.keras.regularizers.L2(l2_reg),
                kernel_initializer=tf.keras.initializers.HeNormal()
            )(x)
            
            # 添加批量归一化
            x = tf.keras.layers.BatchNormalization()(x)
            
            # 添加残差连接
            if x.shape[-1] == residual.shape[-1]:
                x = tf.keras.layers.Add()([x, residual])
            
            # 使用Dropout
            x = tf.keras.layers.Dropout(dropout_rate)(x)
        
        # 输出层
        if self.num_classes == 1:
            # 回归任务
            output = tf.keras.layers.Dense(1, name='output')(x)
        elif self.num_classes == 2:
            # 二分类任务
            output = tf.keras.layers.Dense(1, activation=output_activation, name='output')(x)
        else:
            # 多分类任务
            output = tf.keras.layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        # 创建模型
        self.model = tf.keras.Model(inputs=inputs, outputs=output)
        
        # 编译模型
        if self.num_classes == 1:
            # 回归任务
            loss_fn = tf.keras.losses.MeanSquaredError()
            metrics = ['mae']
        elif self.num_classes == 2:
            # 二分类任务
            loss_fn = tf.keras.losses.BinaryCrossentropy()
            metrics = ['accuracy', tf.keras.metrics.AUC()]
        else:
            # 多分类任务
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            metrics = ['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2)]
        
        # 选择优化器
        if optimizer_type == 'adamw':
            optimizer = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=l2_reg)
        elif optimizer_type == 'nadam':
            optimizer = tf.keras.optimizers.Nadam(learning_rate=learning_rate)
        else:
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss_fn,
            metrics=metrics
        )
        
        return self.model
    
    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=None,
              class_weights=None):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            epochs: 训练轮数
            batch_size: 批量大小
            validation_split: 验证集比例
            callbacks: 回调函数列表
            class_weights: 类别权重字典，用于处理类别不平衡
            
        Returns:
            训练历史
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model方法")
        
        # 默认回调
        if callbacks is None:
            callbacks = []
            
            # 添加早停回调
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            )
            callbacks.append(early_stopping)
            
            # 添加学习率调度器
            lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
            callbacks.append(lr_scheduler)
            
            # 添加模型检查点
            checkpoint = tf.keras.callbacks.ModelCheckpoint(
                'best_model.keras',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
            callbacks.append(checkpoint)
        
        # 训练模型
        history = self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
            class_weight=class_weights
        )
        
        return history
    
    def evaluate(self, X_test, y_test, plot_confusion_matrix=False):
        """
        评估模型性能
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            plot_confusion_matrix: 是否绘制混淆矩阵
            
        Returns:
            评估结果
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model方法")
        
        # 预测
        y_pred = self.model.predict(X_test)
        
        # 根据任务类型处理预测结果
        if self.num_classes == 1:
            # 回归任务
            mse = np.mean((y_pred.flatten() - y_test.flatten()) ** 2)
            mae = np.mean(np.abs(y_pred.flatten() - y_test.flatten()))
            results = {
                'mse': mse,
                'mae': mae
            }
            print(f"评估结果: MSE={mse:.4f}, MAE={mae:.4f}")
            
        elif self.num_classes == 2:
            # 二分类任务
            y_pred_class = (y_pred > 0.5).astype(int)
            accuracy = np.mean(y_pred_class.flatten() == y_test.flatten())
            
            # 计算精确率、召回率、F1分数
            from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
            precision = precision_score(y_test, y_pred_class)
            recall = recall_score(y_test, y_pred_class)
            f1 = f1_score(y_test, y_pred_class)
            auc = roc_auc_score(y_test, y_pred)
            
            results = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc
            }
            
            print(f"评估结果: Accuracy={accuracy:.4f}, Precision={precision:.4f}, "
                  f"Recall={recall:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
            
            # 绘制混淆矩阵
            if plot_confusion_matrix:
                try:
                    from sklearn.metrics import confusion_matrix
                    cm = confusion_matrix(y_test, y_pred_class)
                    plt.figure(figsize=(8, 6))
                    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                    plt.title('混淆矩阵')
                    plt.colorbar()
                    classes = ['0', '1']
                    tick_marks = np.arange(len(classes))
                    plt.xticks(tick_marks, classes)
                    plt.yticks(tick_marks, classes)
                    
                    # 在混淆矩阵上显示数值
                    thresh = cm.max() / 2.
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]):
                            plt.text(j, i, format(cm[i, j], 'd'),
                                    horizontalalignment="center",
                                    color="white" if cm[i, j] > thresh else "black")
                    
                    plt.ylabel('真实标签')
                    plt.xlabel('预测标签')
                    plt.tight_layout()
                    plt.show()
                    print("混淆矩阵已绘制")
                except Exception as e:
                    print(f"无法绘制混淆矩阵: {e}")
        else:
            # 多分类任务
            y_pred_class = np.argmax(y_pred, axis=1)
            accuracy = np.mean(y_pred_class == y_test.flatten())
            
            # 计算精确率、召回率、F1分数
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(y_test, y_pred_class, average='weighted')
            recall = recall_score(y_test, y_pred_class, average='weighted')
            f1 = f1_score(y_test, y_pred_class, average='weighted')
            
            results = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            
            print(f"评估结果: Accuracy={accuracy:.4f}, Precision={precision:.4f}, "
                  f"Recall={recall:.4f}, F1={f1:.4f}")
            
            # 绘制混淆矩阵
            if plot_confusion_matrix:
                try:
                    from sklearn.metrics import confusion_matrix
                    cm = confusion_matrix(y_test, y_pred_class)
                    plt.figure(figsize=(10, 8))
                    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                    plt.title('混淆矩阵')
                    plt.colorbar()
                    classes = np.arange(self.num_classes)
                    tick_marks = np.arange(len(classes))
                    plt.xticks(tick_marks, classes)
                    plt.yticks(tick_marks, classes)
                    
                    # 在混淆矩阵上显示数值
                    thresh = cm.max() / 2.
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]):
                            plt.text(j, i, format(cm[i, j], 'd'),
                                    horizontalalignment="center",
                                    color="white" if cm[i, j] > thresh else "black")
                    
                    plt.ylabel('真实标签')
                    plt.xlabel('预测标签')
                    plt.tight_layout()
                    plt.show()
                    print("混淆矩阵已绘制")
                except Exception as e:
                    print(f"无法绘制混淆矩阵: {e}")
        
        return results
    
    def predict(self, X):
        """
        使用模型进行预测
        
        Args:
            X: 输入特征
            
        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model方法")
        
        return self.model.predict(X)
    
    def plot_history(self, history):
        """
        绘制训练历史
        
        Args:
            history: 训练历史对象
        """
        # 绘制损失曲线
        plt.figure(figsize=(12, 5))
        
        # 损失
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='训练损失')
        plt.plot(history.history['val_loss'], label='验证损失')
        plt.title('模型损失')
        plt.xlabel('轮数')
        plt.ylabel('损失')
        plt.legend()
        
        # 准确率或其他指标
        if 'accuracy' in history.history:
            plt.subplot(1, 2, 2)
            plt.plot(history.history['accuracy'], label='训练准确率')
            plt.plot(history.history['val_accuracy'], label='验证准确率')
            plt.title('模型准确率')
            plt.xlabel('轮数')
            plt.ylabel('准确率')
            plt.legend()
        elif 'mae' in history.history:
            plt.subplot(1, 2, 2)
            plt.plot(history.history['mae'], label='训练MAE')
            plt.plot(history.history['val_mae'], label='验证MAE')
            plt.title('模型MAE')
            plt.xlabel('轮数')
            plt.ylabel('MAE')
            plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, path):
        """
        保存完整模型，包括模型结构、权重、编码器和特征信息
        
        Args:
            path: 保存路径（目录）
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model方法")
        
        # 确保目录存在
        os.makedirs(path, exist_ok=True)
        
        # 保存TensorFlow模型
        model_path = os.path.join(path, 'model.keras')
        self.model.save(model_path)
        print(f"模型结构和权重已保存至 {model_path}")
        
        # 保存其他必要组件
        import pickle
        
        # 保存编码器和缩放器
        encoders_path = os.path.join(path, 'encoders.pkl')
        with open(encoders_path, 'wb') as f:
            pickle.dump({
                'label_encoders': self.label_encoders,
                'numeric_scaler': self.numeric_scaler,
                'embedding_sizes': self.embedding_sizes,
                'categorical_features': self.categorical_features,
                'numeric_features': self.numeric_features,
                'num_classes': self.num_classes
            }, f)
        print(f"编码器和特征信息已保存至 {encoders_path}")
        
        # 保存配置文件
        config_path = os.path.join(path, 'config.json')
        import json
        with open(config_path, 'w', encoding='utf-8') as f:
            # 只能保存可JSON序列化的内容
            config = {
                'categorical_features': self.categorical_features,
                'numeric_features': self.numeric_features,
                'num_classes': self.num_classes,
                'embedding_sizes': {k: v for k, v in self.embedding_sizes.items()} if self.embedding_sizes else None
            }
            json.dump(config, f, ensure_ascii=False, indent=2)
        print(f"配置信息已保存至 {config_path}")
        
        return path
    
    def load_model(self, path):
        """
        加载完整模型，包括模型结构、权重、编码器和特征信息
        
        Args:
            path: 模型目录路径
            
        Returns:
            加载的模型实例
        """
        # 加载TensorFlow模型
        model_path = os.path.join(path, 'model.keras')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件: {model_path}")
        
        self.model = tf.keras.models.load_model(model_path)
        print(f"模型结构和权重已从 {model_path} 加载")
        
        # 加载编码器和缩放器
        encoders_path = os.path.join(path, 'encoders.pkl')
        if not os.path.exists(encoders_path):
            raise FileNotFoundError(f"找不到编码器文件: {encoders_path}")
        
        import pickle
        with open(encoders_path, 'rb') as f:
            components = pickle.load(f)
            
        # 恢复所有组件
        self.label_encoders = components.get('label_encoders', {})
        self.numeric_scaler = components.get('numeric_scaler', None)
        self.embedding_sizes = components.get('embedding_sizes', {})
        self.categorical_features = components.get('categorical_features', [])
        self.numeric_features = components.get('numeric_features', [])
        self.num_classes = components.get('num_classes', None)
        
        print(f"已加载 {len(self.label_encoders)} 个类别编码器")
        print(f"已加载数值特征缩放器: {self.numeric_scaler is not None}")
        print(f"类别特征数量: {len(self.categorical_features)}, 数值特征数量: {len(self.numeric_features)}")
        
        # 检查配置文件
        config_path = os.path.join(path, 'config.json')
        if os.path.exists(config_path):
            print(f"配置文件存在: {config_path}")
        
        return self
    
    def _generate_cache_key(self, data):
        """
        为预测数据生成缓存键
        
        Args:
            data: 输入数据
            
        Returns:
            缓存键
        """
        key_parts = []
        
        # 处理类别特征
        for col in sorted(self.categorical_features):
            if col in data:
                key_parts.append(f"{col}:{str(data[col])}")
            else:
                key_parts.append(f"{col}:None")
        
        # 处理数值特征
        for col in sorted(self.numeric_features):
            if col in data:
                val = data[col]
                # 对数值进行离散化，提高缓存命中率
                if isinstance(val, (int, float)):
                    key_parts.append(f"{col}:{round(val, 2)}")
                else:
                    key_parts.append(f"{col}:{str(val)}")
            else:
                key_parts.append(f"{col}:None")
        
        return "|".join(key_parts)
    
    def predict_with_loaded_model(self, data, use_cache=True):
        """
        使用加载的模型进行预测，自动处理输入数据，并支持预测缓存
        
        Args:
            data: 输入数据（字典格式）
            use_cache: 是否使用缓存
            
        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未加载，请先调用load_model方法")
        
        # 检查缓存
        if use_cache:
            cache_key = self._generate_cache_key(data)
            if cache_key in self._prediction_cache:
                return self._prediction_cache[cache_key]
        
        # 处理输入数据
        processed_features = []
        
        # 处理类别特征
        for col in self.categorical_features:
            if col in data and col in self.label_encoders:
                try:
                    # 编码单个样本
                    if isinstance(data[col], (str, int)):
                        # 处理单个值
                        encoded = self.label_encoders[col].transform([data[col]])[0]
                    else:
                        # 处理列表或数组
                        encoded = self.label_encoders[col].transform(data[col])
                    processed_features.append(encoded.reshape(-1, 1))
                except Exception as e:
                    print(f"编码类别特征 {col} 时出错: {e}")
                    # 如果编码失败，使用默认值0
                    if isinstance(data[col], (str, int)):
                        processed_features.append(np.array([[0]]))
                    else:
                        processed_features.append(np.zeros((len(data[col]), 1), dtype=int))
            else:
                # 特征不存在，使用默认值
                print(f"警告: 类别特征 {col} 不存在或无对应的编码器")
                processed_features.append(np.zeros((1, 1), dtype=int))
        
        # 处理数值特征
        numeric_data_list = []
        for col in self.numeric_features:
            if col in data and self.numeric_scaler is not None:
                try:
                    if isinstance(data[col], (int, float)):
                        numeric_val = np.array([[data[col]]])
                    else:
                        numeric_val = np.array(data[col]).reshape(-1, 1)
                    numeric_data_list.append(numeric_val)
                except Exception as e:
                    print(f"处理数值特征 {col} 时出错: {e}")
                    numeric_data_list.append(np.zeros((1, 1)))
            else:
                numeric_data_list.append(np.zeros((1, 1)))
        
        # 处理数值特征缩放
        if numeric_data_list and self.numeric_scaler is not None:
            try:
                numeric_inputs = np.column_stack(numeric_data_list)
                numeric_inputs = self.numeric_scaler.transform(numeric_inputs)
                processed_features.append(numeric_inputs)
            except Exception as e:
                print(f"缩放数值特征时出错: {e}")
                processed_features.append(np.column_stack(numeric_data_list))
        
        # 确保所有特征的样本数量一致
        n_samples = 1
        for feat in processed_features:
            if len(feat) > n_samples:
                n_samples = len(feat)
        
        # 调整所有特征到相同的样本数量
        for i in range(len(processed_features)):
            if len(processed_features[i]) < n_samples:
                processed_features[i] = np.tile(processed_features[i], (n_samples, 1))
        
        # 进行预测
        predictions = self.model.predict(processed_features)
        
        # 对于二分类问题，返回概率
        if self.num_classes == 2:
            # 返回正类的概率
            result = predictions.flatten()
        elif self.num_classes > 2:
            # 返回类别索引
            result = np.argmax(predictions, axis=1)
        else:
            # 回归问题
            result = predictions.flatten()
        
        # 更新缓存
        if use_cache and len(self._prediction_cache) < self._cache_size:
            cache_key = self._generate_cache_key(data)
            self._prediction_cache[cache_key] = result
        
        # 如果缓存已满，清理最旧的缓存项
        elif use_cache and len(self._prediction_cache) >= self._cache_size:
            # 移除最早添加的项（简单FIFO策略）
            oldest_key = next(iter(self._prediction_cache))
            del self._prediction_cache[oldest_key]
            
            # 添加新项
            cache_key = self._generate_cache_key(data)
            self._prediction_cache[cache_key] = result
        
        return result
    
    def batch_predict_with_loaded_model(self, data_list, batch_size=64, use_cache=True):
        """
        批量预测，提高推理效率
        
        Args:
            data_list: 输入数据列表（每个元素是一个字典）
            batch_size: 批量大小
            use_cache: 是否使用缓存
            
        Returns:
            预测结果列表
        """
        if not data_list:
            return []
        
        results = []
        uncached_data = []
        uncached_indices = []
        
        # 首先检查缓存中的数据
        for i, data in enumerate(data_list):
            if use_cache:
                cache_key = self._generate_cache_key(data)
                if cache_key in self._prediction_cache:
                    results.append(self._prediction_cache[cache_key])
                    continue
            
            # 未命中缓存的数据
            uncached_data.append(data)
            uncached_indices.append(i)
        
        # 对未命中缓存的数据进行批量预测
        if uncached_data:
            # 将数据列表组织成特征矩阵
            batch_features = []
            
            # 初始化特征列表
            for _ in range(len(self.categorical_features) + (1 if self.numeric_features else 0)):
                batch_features.append([])
            
            # 处理每个数据样本
            for data in uncached_data:
                sample_features = []
                
                # 处理类别特征
                for col in self.categorical_features:
                    if col in data and col in self.label_encoders:
                        try:
                            encoded = self.label_encoders[col].transform([data[col]])[0]
                            sample_features.append(encoded)
                        except Exception as e:
                            print(f"编码类别特征 {col} 时出错: {e}")
                            sample_features.append(0)
                    else:
                        sample_features.append(0)
                
                # 处理数值特征
                if self.numeric_features:
                    numeric_vals = []
                    for col in self.numeric_features:
                        if col in data:
                            try:
                                numeric_vals.append(float(data[col]))
                            except Exception:
                                numeric_vals.append(0.0)
                        else:
                            numeric_vals.append(0.0)
                    sample_features.append(numeric_vals)
                
                # 将样本特征添加到批量特征中
                for i, feat in enumerate(sample_features):
                    batch_features[i].append(feat)
            
            # 转换为numpy数组并进行必要的缩放
            processed_batch = []
            
            # 处理类别特征
            for i in range(len(self.categorical_features)):
                processed_batch.append(np.array(batch_features[i]).reshape(-1, 1))
            
            # 处理数值特征
            if self.numeric_features:
                numeric_batch = np.array(batch_features[len(self.categorical_features)])
                if self.numeric_scaler is not None:
                    numeric_batch = self.numeric_scaler.transform(numeric_batch)
                processed_batch.append(numeric_batch)
            
            # 分批预测
            batch_results = []
            for i in range(0, len(uncached_data), batch_size):
                batch_end = min(i + batch_size, len(uncached_data))
                batch_parts = [pb[i:batch_end] for pb in processed_batch]
                
                # 进行预测
                batch_pred = self.model.predict(batch_parts)
                
                # 处理预测结果
                if self.num_classes == 2:
                    batch_results.extend(batch_pred.flatten())
                elif self.num_classes > 2:
                    batch_results.extend(np.argmax(batch_pred, axis=1))
                else:
                    batch_results.extend(batch_pred.flatten())
            
            # 更新结果和缓存
            for i, pred in enumerate(batch_results):
                data_index = uncached_indices[i]
                data = uncached_data[i]
                
                # 扩展结果列表到适当长度
                while len(results) <= data_index:
                    results.append(None)
                
                results[data_index] = pred
                
                # 更新缓存
                if use_cache:
                    cache_key = self._generate_cache_key(data)
                    self._prediction_cache[cache_key] = pred
        
        # 如果缓存已满，清理部分缓存
        if use_cache and len(self._prediction_cache) >= self._cache_size:
            # 只保留最新的90%缓存项
            keep_keys = list(self._prediction_cache.keys())[-int(self._cache_size * 0.9):]
            self._prediction_cache = {k: v for k, v in self._prediction_cache.items() if k in keep_keys}
        
        return results
    
    def export_model_info(self, output_path):
        """
        导出模型信息，包括架构和特征描述
        
        Args:
            output_path: 输出文件路径
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用build_model方法")
        
        # 创建信息字典
        model_info = {
            'model_summary': [],
            'features_info': {},
            'embedding_info': {},
            'training_params': {}
        }
        
        # 获取模型摘要
        self.model.summary(print_fn=lambda x: model_info['model_summary'].append(x))
        model_info['model_summary'] = '\n'.join(model_info['model_summary'])
        
        # 特征信息
        model_info['features_info'] = {
            'categorical_features': self.categorical_features,
            'numeric_features': self.numeric_features,
            'num_classes': self.num_classes
        }
        
        # Embedding信息
        if self.embedding_sizes:
            for col, size in self.embedding_sizes.items():
                if col in self.label_encoders:
                    model_info['embedding_info'][col] = {
                        'embedding_size': size,
                        'num_categories': len(self.label_encoders[col].classes_),
                        'categories': list(self.label_encoders[col].classes_)
                    }
        
        # 保存到JSON文件
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            # 需要处理可能无法JSON序列化的对象
            def default_serializer(obj):
                if hasattr(obj, '__dict__'):
                    return str(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                else:
                    return str(obj)
            
            json.dump(model_info, f, ensure_ascii=False, indent=2, default=default_serializer)
        
        print(f"模型信息已导出至 {output_path}")
        return model_info
    
    def clear_prediction_cache(self):
        """
        清除预测缓存
        """
        self._prediction_cache.clear()
        print("预测缓存已清除")
    
    def set_cache_size(self, size):
        """
        设置缓存大小
        
        Args:
            size: 缓存大小
        """
        if size <= 0:
            raise ValueError("缓存大小必须大于0")
        
        self._cache_size = size
        
        # 如果当前缓存大于新大小，清理部分缓存
        if len(self._prediction_cache) > size:
            keep_keys = list(self._prediction_cache.keys())[-size:]
            self._prediction_cache = {k: v for k, v in self._prediction_cache.items() if k in keep_keys}
        
        print(f"缓存大小已设置为 {size}")
    
    def benchmark_prediction_speed(self, test_data_list, runs=5, use_cache=True):
        """
        基准测试预测速度
        
        Args:
            test_data_list: 测试数据列表
            runs: 运行次数
            use_cache: 是否使用缓存
            
        Returns:
            性能指标字典
        """
        if not test_data_list:
            raise ValueError("测试数据列表不能为空")
        
        # 预热
        _ = self.predict_with_loaded_model(test_data_list[0], use_cache=False)
        
        # 清除缓存
        if use_cache:
            self.clear_prediction_cache()
        
        # 单次预测时间
        single_times = []
        for _ in range(runs):
            start_time = time.time()
            for data in test_data_list:
                _ = self.predict_with_loaded_model(data, use_cache=use_cache)
            end_time = time.time()
            single_times.append(end_time - start_time)
        
        avg_single_time = np.mean(single_times)
        
        # 批量预测时间
        batch_times = []
        for _ in range(runs):
            start_time = time.time()
            _ = self.batch_predict_with_loaded_model(test_data_list, use_cache=use_cache)
            end_time = time.time()
            batch_times.append(end_time - start_time)
        
        avg_batch_time = np.mean(batch_times)
        
        # 计算性能指标
        n_samples = len(test_data_list)
        single_throughput = n_samples / avg_single_time
        batch_throughput = n_samples / avg_batch_time
        
        results = {
            'n_samples': n_samples,
            'avg_single_prediction_time': avg_single_time,
            'avg_batch_prediction_time': avg_batch_time,
            'single_prediction_throughput': single_throughput,
            'batch_prediction_throughput': batch_throughput,
            'speedup': avg_single_time / avg_batch_time if avg_batch_time > 0 else 0,
            'cache_used': use_cache,
            'current_cache_size': len(self._prediction_cache) if use_cache else 0
        }
        
        print("性能基准测试结果:")
        print(f"样本数量: {n_samples}")
        print(f"平均单次预测时间: {avg_single_time:.4f} 秒")
        print(f"平均批量预测时间: {avg_batch_time:.4f} 秒")
        print(f"单次预测吞吐量: {single_throughput:.2f} 样本/秒")
        print(f"批量预测吞吐量: {batch_throughput:.2f} 样本/秒")
        print(f"加速比: {results['speedup']:.2f}x")
        print(f"使用缓存: {use_cache}")
        if use_cache:
            print(f"当前缓存大小: {results['current_cache_size']}")
        
        return results

def create_sample_data(n_samples=1000):
    """
    创建示例数据集
    
    Args:
        n_samples: 样本数量
        
    Returns:
        示例数据集（字典格式）
    """
    # 设置随机种子
    np.random.seed(42)
    
    # 创建类别特征
    gender = np.random.choice(['Male', 'Female'], size=n_samples)
    age_group = np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+'], size=n_samples)
    location = np.random.choice(['North', 'South', 'East', 'West'], size=n_samples)
    
    # 创建数值特征
    age = np.random.randint(18, 70, size=n_samples)
    income = np.random.normal(50000, 20000, size=n_samples).astype(int)
    spending_score = np.random.randint(1, 100, size=n_samples)
    
    # 创建目标变量（购买意向，0或1）
    # 模拟一些简单的规则来生成目标变量
    purchase_intent = np.zeros(n_samples)
    for i in range(n_samples):
        score = 0
        # 年龄影响
        if age[i] >= 25 and age[i] <= 45:
            score += 0.3
        # 收入影响
        if income[i] > 40000:
            score += 0.2
        # 消费评分影响
        score += spending_score[i] / 100 * 0.5
        # 随机因素
        score += np.random.random() * 0.2
        
        # 根据分数决定购买意向
        if score > 0.5:
            purchase_intent[i] = 1
    
    # 构建数据集字典
    data = {
        'gender': gender,
        'age_group': age_group,
        'location': location,
        'age': age,
        'income': income,
        'spending_score': spending_score,
        'purchase_intent': purchase_intent
    }
    
    return data


def demo():
    """
    演示EmbeddingMLPModel的使用，包括性能优化功能
    """
    print("创建示例数据集...")
    data = create_sample_data(n_samples=1000)
    
    # 定义特征
    categorical_cols = ['gender', 'age_group', 'location']
    numeric_cols = ['age', 'income', 'spending_score']
    target_col = 'purchase_intent'
    
    # 创建模型实例
    model = EmbeddingMLPModel()
    
    print("预处理数据...")
    features, target = model.preprocess_data(data, categorical_cols, numeric_cols, target_col)
    
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    # 计算每个类别特征的维度（类别数量）
    categorical_dims = [len(model.label_encoders[col].classes_) for col in categorical_cols]
    
    print("构建模型...")
    model.build_model(
        categorical_dims=categorical_dims,
        hidden_layers=[128, 64, 32],
        activation='relu',
        output_activation='sigmoid',
        learning_rate=0.001,
        dropout_rate=0.3,
        l2_reg=0.001
    )
    
    # 打印模型摘要
    model.model.summary()
    
    print("训练模型...")
    history = model.train(X_train, y_train, epochs=20, batch_size=32)
    
    print("评估模型...")
    model.evaluate(X_test, y_test, plot_confusion_matrix=True)
    
    # 绘制训练历史
    try:
        model.plot_history(history)
        print("训练历史已绘制")
    except Exception as e:
        print(f"无法绘制图表: {e}")
    
    # 保存模型
    try:
        model_path = os.path.join('models', 'improved_embedding_mlp_model')
        model.save_model(model_path)
    except Exception as e:
        print(f"保存模型时出错: {e}")
    
    # 创建测试数据用于性能测试
    print("创建测试数据用于性能测试...")
    test_data_list = []
    for _ in range(100):
        test_data = {
            'gender': np.random.choice(['Male', 'Female']),
            'age_group': np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+']),
            'location': np.random.choice(['North', 'South', 'East', 'West']),
            'age': np.random.randint(18, 70),
            'income': int(np.random.normal(50000, 20000)),
            'spending_score': np.random.randint(1, 100)
        }
        test_data_list.append(test_data)
    
    # 运行性能基准测试
    print("\n运行性能基准测试（无缓存）...")
    perf_no_cache = model.benchmark_prediction_speed(test_data_list, runs=3, use_cache=False)
    
    print("\n运行性能基准测试（有缓存）...")
    perf_with_cache = model.benchmark_prediction_speed(test_data_list, runs=3, use_cache=True)
    
    print("\n性能优化结果:")
    print(f"缓存带来的加速比: {perf_no_cache['avg_single_prediction_time'] / perf_with_cache['avg_single_prediction_time']:.2f}x")
    print(f"批处理带来的加速比: {perf_no_cache['avg_single_prediction_time'] / perf_no_cache['avg_batch_prediction_time']:.2f}x")
    print(f"缓存+批处理带来的加速比: {perf_no_cache['avg_single_prediction_time'] / perf_with_cache['avg_batch_prediction_time']:.2f}x")
    
    print("演示完成！")


if __name__ == "__main__":
    # 运行演示
    demo()



