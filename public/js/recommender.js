class Recommender {
  constructor(dataProcessor) {
    // 保存dataProcessor实例
    this.dataProcessor = dataProcessor;
    // 设置API基础URL为本地推荐API服务
    this.apiBaseUrl = 'http://localhost:5000/api';
    // 是否使用机器学习模型进行推荐
    this.useMLModel = true;
    this.recommendationCache = new Map();
    this.currentModelType = "RandomForest";
    this.lastResponseTime = 0;
  }

  // 显示加载状态
  showLoading(elementId) {
    const element = document.getElementById(elementId);
    if (element) {
      element.innerHTML = '<div class="loading">正在获取推荐 <i class="fas fa-spinner fa-spin ml-2"></i></div>';
      element.style.display = 'block';
    }
  }

  // 显示错误信息
  showError(elementId, message) {
    const element = document.getElementById(elementId);
    if (element) {
      element.innerHTML = `
        <div class="alert alert-danger">
          <i class="fas fa-exclamation-circle mr-2"></i>
          ${message}
        </div>
      `;
      element.style.display = 'block';
    }
  }

  // 更新系统状态
  updateSystemStatus() {
    fetch(`${this.apiBaseUrl}/health`) 
      .then(response => response.json())
      .then(data => {
        if (data.status === "healthy") {
          document.getElementById("health-status").textContent = "正常";
          document.getElementById("health-status").style.color = "#28a745";
          
          // 显示模型类型
          document.getElementById("model-status").textContent = this.currentModelType;
          document.getElementById("model-status").style.color = "#007bff";
        } else {
          document.getElementById("health-status").textContent = "异常";
          document.getElementById("health-status").style.color = "#dc3545";
        }
      })
      .catch(error => {
        document.getElementById("health-status").textContent = "离线";
        document.getElementById("health-status").style.color = "#6c757d";
      });
  }

  // 获取个人推荐
  async getPersonalRecommendations(userFeatures) {
    const startTime = Date.now();
    
    // 创建超时Promise
    const timeoutPromise = new Promise((_, reject) => {
      setTimeout(() => reject(new Error('API请求超时')), 5000); // 5秒超时
    });
    
    // 先尝试使用机器学习模型推荐
    if (this.useMLModel) {
      try {
        // 生成缓存键
        const cacheKey = JSON.stringify(userFeatures);
        
        // 检查缓存
        if (this.recommendationCache.has(cacheKey)) {
          this.lastResponseTime = Date.now() - startTime;
          this.updateResponseTime();
          console.log('从缓存获取推荐结果');
          return this.formatRecommendationResponse(this.recommendationCache.get(cacheKey));
        }

        // 使用Promise.race处理超时
        const response = await Promise.race([
          fetch(`${this.apiBaseUrl}/recommend`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify({
              skinTypes: userFeatures.skinTypes || [],
              category: userFeatures.category || '',
              limit: userFeatures.limit || 10
            })
          }),
          timeoutPromise
        ]);

        if (!response.ok) {
          const errorMessage = `API请求失败: ${response.status} ${response.statusText}`;
          console.error(errorMessage);
          throw new Error(errorMessage);
        }
        
        const result = await response.json();
        this.lastResponseTime = Date.now() - startTime;
        this.updateResponseTime();
        
        // 更新缓存
        this.recommendationCache.set(cacheKey, result);
        
        console.log('机器学习推荐成功');
        return this.formatRecommendationResponse(result);
      } catch (error) {
        console.error("机器学习推荐失败，尝试回退到规则推荐:", error);
        
        try {
          // 回退到规则推荐
          const ruleBasedResults = this.getRuleBasedRecommendations(userFeatures);
          console.log('成功回退到规则推荐');
          return this.formatRecommendationResponse({
            recommendations: ruleBasedResults,
            source: 'rule_based'
          });
        } catch (ruleError) {
          console.error("规则推荐也失败，使用模拟数据:", ruleError);
          // 最终回退到模拟数据
          return this.getMockRecommendations(userFeatures);
        }
      }
    } else {
      // 直接使用规则推荐
      try {
        return this.formatRecommendationResponse({
          recommendations: this.getRuleBasedRecommendations(userFeatures),
          source: 'rule_based'
        });
      } catch (error) {
        console.error("规则推荐失败，使用模拟数据:", error);
        return this.getMockRecommendations(userFeatures);
      }
    }
  }
  
  // 格式化推荐响应，确保一致的返回格式
  formatRecommendationResponse(data) {
    if (!data || !data.recommendations) {
      return { recommendations: [] };
    }
    return data;
  }
  
  // 获取模拟推荐数据作为最后的备用方案
  getMockRecommendations(userFeatures) {
    console.log('使用模拟推荐数据');
    
    // 根据用户特征生成模拟推荐
    const { skinTypes = [], category = 'all', limit = 10 } = userFeatures;
    
    // 模拟产品数据库
    const mockProducts = [
      {
        id: 1,
        name: "深层保湿精华液",
        brand: "L'Oreal",
        category: "精华液",
        price: 189,
        rating: 4.8,
        confidence: 0.92,
        Combination: 1,
        Dry: 1,
        Normal: 1,
        Oily: 0,
        Sensitive: 1
      },
      {
        id: 2,
        name: "控油平衡洁面乳",
        brand: "Neutrogena",
        category: "洁面",
        price: 79,
        rating: 4.7,
        confidence: 0.89,
        Combination: 1,
        Dry: 0,
        Normal: 1,
        Oily: 1,
        Sensitive: 0
      },
      {
        id: 3,
        name: "抗氧化日霜SPF50",
        brand: "La Roche-Posay",
        category: "面霜",
        price: 229,
        rating: 4.9,
        confidence: 0.94,
        Combination: 1,
        Dry: 1,
        Normal: 1,
        Oily: 0,
        Sensitive: 1
      },
      {
        id: 4,
        name: "舒缓修复面膜",
        brand: "The Ordinary",
        category: "面膜",
        price: 119,
        rating: 4.6,
        confidence: 0.85,
        Combination: 1,
        Dry: 1,
        Normal: 1,
        Oily: 0,
        Sensitive: 1
      },
      {
        id: 5,
        name: "眼部精华",
        brand: "Estée Lauder",
        category: "眼部护理",
        price: 450,
        rating: 4.8,
        confidence: 0.90,
        Combination: 1,
        Dry: 1,
        Normal: 1,
        Oily: 0,
        Sensitive: 0
      },
      {
        id: 6,
        name: "玻尿酸补水喷雾",
        brand: "Vichy",
        category: "喷雾",
        price: 99,
        rating: 4.5,
        confidence: 0.87,
        Combination: 1,
        Dry: 1,
        Normal: 1,
        Oily: 1,
        Sensitive: 1
      },
      {
        id: 7,
        name: "祛痘凝胶",
        brand: "Clean & Clear",
        category: "特殊护理",
        price: 59,
        rating: 4.7,
        confidence: 0.88,
        Combination: 1,
        Dry: 0,
        Normal: 0,
        Oily: 1,
        Sensitive: 0
      },
      {
        id: 8,
        name: "保湿护手霜",
        brand: "Nivea",
        category: "身体护理",
        price: 29,
        rating: 4.8,
        confidence: 0.91,
        Combination: 0,
        Dry: 1,
        Normal: 1,
        Oily: 0,
        Sensitive: 1
      }
    ];
    
    // 过滤模拟数据
    let filteredProducts = mockProducts;
    
    // 根据类别过滤
    if (category && category !== 'all') {
      filteredProducts = filteredProducts.filter(p => p.category === category);
    }
    
    // 根据肤质过滤
    if (skinTypes && skinTypes.length > 0) {
      filteredProducts = filteredProducts.filter(product => {
        for (const skinType of skinTypes) {
          if (product[skinType] === 1) return true;
        }
        return false;
      });
    }
    
    // 限制结果数量
    const limitedProducts = filteredProducts.slice(0, limit);
    
    return {
      recommendations: limitedProducts,
      source: 'mock_data',
      message: '由于服务器暂时不可用，展示的是推荐示例'
    };
  }
  
  // 添加getRecommendations方法，兼容调用
  async getRecommendations(userFeatures) {
    // 调用getPersonalRecommendations作为别名
    return this.getPersonalRecommendations(userFeatures);
  }
  
  // 更新响应时间显示
  updateResponseTime() {
    const timeElement = document.getElementById("response-time");
    if (timeElement) {
      timeElement.textContent = this.lastResponseTime;
      
      // 根据响应时间显示不同颜色
      if (this.lastResponseTime < 100) {
        timeElement.style.color = "#28a745";
      } else if (this.lastResponseTime < 500) {
        timeElement.style.color = "#ffc107";
      } else {
        timeElement.style.color = "#dc3545";
      }
    }
  }

  // 生成推荐理由
  generateRecommendationReasons(recommendations) {
    const reasons = [];
    
    // 根据机器学习模型返回格式生成理由
    if (recommendations && recommendations.recommendations && Array.isArray(recommendations.recommendations)) {
      recommendations.recommendations.forEach((item, index) => {
        // 结合产品特征和模型预测生成个性化理由
        const brand = item.brand || "未知品牌";
        const price = item.price || 0;
        const rating = item.rating || 0;
        
        let reason = `${index + 1}. <strong>${item.name || '产品'}</strong>`;
        reason += ` - ${brand}，价格: ¥${price}`;
        
        // 添加个性化推荐理由
        if (rating > 4) {
          reason += ` (用户评分高，非常受欢迎)`;
        } else if (price < 100) {
          reason += ` (性价比高，适合大多数人)`;
        } else {
          reason += ` (根据您的喜好精心推荐)`;
        }
        
        // 显示预测置信度（如果有）
        if (item.confidence) {
          const confidencePercent = Math.round(item.confidence * 100);
          reason += ` <span class="confidence-badge" style="background-color: #28a745; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8rem;">匹配度: ${confidencePercent}%</span>`;
        }
        
        reasons.push(reason);
      });
    }
    
    return reasons;
  }
  
  // 显示推荐结果
  displayRecommendations(recommendations, elementId) {
    const element = document.getElementById(elementId);
    if (!element || !recommendations || !recommendations.recommendations) {
      this.showError(elementId, "无法显示推荐结果，请稍后再试");
      return;
    }
    
    const reasons = this.generateRecommendationReasons(recommendations);
    
    let html = `
      <div class="mb-4">
        <div class="alert alert-info">
          <i class="fas fa-info-circle mr-2"></i>
          使用 <strong>${this.currentModelType}</strong> 模型为您生成了以下推荐
        </div>
      </div>
      <div class="recommendations-list">
    `;
    
    // 循环显示推荐产品
    recommendations.recommendations.forEach((product, index) => {
      const confidence = product.confidence || 0;
      const confidencePercent = Math.round(confidence * 100);
      
      html += `
        <div class="product-card animate-fade-in">
          <div class="d-flex justify-content-between">
            <h5>${index + 1}. ${product.name || '未知产品'}</h5>
            <span class="badge bg-primary">${product.category || '通用'}</span>
          </div>
          <p class="text-muted">品牌: ${product.brand || '未知品牌'} | 价格: ¥${product.price || 0}</p>
          
          <!-- 置信度进度条 -->
          <div class="confidence-bar">
            <div class="confidence-fill" style="width: ${confidencePercent}%;"></div>
          </div>
          <small class="text-success">匹配度: ${confidencePercent}%</small>
          
          <!-- 推荐理由 -->
          <p class="mt-2 text-sm">${reasons[index]}</p>
        </div>
      `;
    });
    
    html += '</div>';
    
    element.innerHTML = html;
    element.style.display = 'block';
    
    // 添加简单的动画效果
    this.addAnimationEffects();
  }
  
  // 添加动画效果
  addAnimationEffects() {
    const cards = document.querySelectorAll('.product-card');
    cards.forEach((card, index) => {
      setTimeout(() => {
        card.style.opacity = '1';
        card.style.transform = 'translateY(0)';
      }, 100 * index);
    });
  }
  
  // 清空缓存
  clearCache() {
    this.recommendationCache.clear();
    document.getElementById("cache-size").textContent = "0";
    return { success: true, message: "缓存已清空" };
  }
  
  // 获取热门产品
  async getTopRatedProducts(count) {
    try {
      // 如果有dataProcessor，尝试从实际数据中获取热门产品
      if (this.dataProcessor && this.dataProcessor.products && this.dataProcessor.products.length > 0) {
        // 按评分排序并返回前count个产品
        return [...this.dataProcessor.products]
          .sort((a, b) => b.Rank - a.Rank)
          .slice(0, count);
      } else {
        // 模拟API调用延迟
        await new Promise(resolve => setTimeout(resolve, 500));
        
        // 模拟热门产品数据
        const mockTopProducts = [
          {
            id: '1',
            name: '明星保湿面霜',
            brand: 'BeautyLab',
            price: 299,
            category: '面霜',
            rating: 4.8,
            image: 'images/moisturizer.jpg'
          },
          {
            id: '2',
            name: '水漾精华液',
            brand: 'HydraGlow',
            price: 359,
            category: '精华',
            rating: 4.7,
            image: 'images/serum.jpg'
          },
          {
            id: '3',
            name: '清透防晒霜',
            brand: 'SunGuard',
            price: 199,
            category: '防晒',
            rating: 4.9,
            image: 'images/sunscreen.jpg'
          },
          {
            id: '4',
            name: '深层清洁面膜',
            brand: 'PurityPlus',
            price: 168,
            category: '面膜',
            rating: 4.6,
            image: 'images/mask.jpg'
          },
          {
            id: '5',
            name: '持久粉底液',
            brand: 'ColorMe',
            price: 258,
            category: '彩妆',
            rating: 4.7,
            image: 'images/foundation.jpg'
          },
          {
            id: '6',
            name: '修护唇膏',
            brand: 'LipCare',
            price: 89,
            category: '唇部',
            rating: 4.8,
            image: 'images/lipstick.jpg'
          }
        ];
        
        // 返回指定数量的热门产品
        return mockTopProducts.slice(0, count);
      }
    } catch (error) {
      console.error('获取热门产品失败:', error);
      // 返回空数组作为备用
      return [];
    }
  }

  // 生成推荐理由
  getMockTopRatedProducts(limit) {
    const mockProducts = [
      { id: 1, name: "深层保湿精华液", brand: "L'Oreal", category: "精华液", price: 189, rating: 4.8 },
      { id: 2, name: "控油平衡洁面乳", brand: "Neutrogena", category: "洁面", price: 79, rating: 4.7 },
      { id: 3, name: "抗氧化日霜SPF50", brand: "La Roche-Posay", category: "面霜", price: 229, rating: 4.9 },
      { id: 4, name: "舒缓修复面膜", brand: "The Ordinary", category: "面膜", price: 119, rating: 4.6 },
      { id: 5, name: "眼部精华", brand: "Estée Lauder", category: "眼部护理", price: 450, rating: 4.8 },
      { id: 6, name: "玻尿酸补水喷雾", brand: "Vichy", category: "喷雾", price: 99, rating: 4.5 }
    ];
    
    return mockProducts.slice(0, limit);
  }
  
  // 添加获取推荐理由的方法，用于产品卡片显示
  getRecommendationReason(product, skinTypes) {
    if (!product || !skinTypes || skinTypes.length === 0) return '';
    
    // 检查产品是否适合用户的肤质
    const suitableSkinTypes = [];
    if (product.Combination === 1 && skinTypes.includes('Combination')) suitableSkinTypes.push('混合性肌肤');
    if (product.Dry === 1 && skinTypes.includes('Dry')) suitableSkinTypes.push('干性肌肤');
    if (product.Normal === 1 && skinTypes.includes('Normal')) suitableSkinTypes.push('中性肌肤');
    if (product.Oily === 1 && skinTypes.includes('Oily')) suitableSkinTypes.push('油性肌肤');
    if (product.Sensitive === 1 && skinTypes.includes('Sensitive')) suitableSkinTypes.push('敏感性肌肤');
    
    // 生成推荐理由
    let reason = '';
    if (suitableSkinTypes.length > 0) {
      reason += `特别适合${suitableSkinTypes.join('、')}；`;
    }
    
    // 基于评分添加理由
    if (product.Rank >= 4.5) {
      reason += '用户好评度高；';
    }
    
    // 基于价格添加理由
    if (product.Price < 100) {
      reason += '性价比极高；';
    } else if (product.Price > 500) {
      reason += '高端奢华体验；';
    }
    
    // 移除末尾的分号
    return reason.slice(0, -1);
  }
  
  // 规则推荐实现（当机器学习模型不可用时的回退方案）
  getRuleBasedRecommendations(userFeatures) {
    if (!this.dataProcessor || !this.dataProcessor.products) {
      return [];
    }
    
    const { skinTypes, category, minPrice, maxPrice } = userFeatures;
    
    // 根据规则过滤产品
    let filteredProducts = this.dataProcessor.products.filter(product => {
      // 价格过滤
      if (product.Price < minPrice || product.Price > maxPrice) return false;
      
      // 类别过滤
      if (category && category !== 'all' && product.Label !== category) return false;
      
      // 肤质过滤（至少匹配一种用户选择的肤质）
      if (skinTypes && skinTypes.length > 0) {
        let matchesSkinType = false;
        if (skinTypes.includes('Combination') && product.Combination === 1) matchesSkinType = true;
        if (skinTypes.includes('Dry') && product.Dry === 1) matchesSkinType = true;
        if (skinTypes.includes('Normal') && product.Normal === 1) matchesSkinType = true;
        if (skinTypes.includes('Oily') && product.Oily === 1) matchesSkinType = true;
        if (skinTypes.includes('Sensitive') && product.Sensitive === 1) matchesSkinType = true;
        if (!matchesSkinType) return false;
      }
      
      return true;
    });
    
    // 按评分排序
    filteredProducts.sort((a, b) => b.Rank - a.Rank);
    
    // 返回前10个产品
    return filteredProducts.slice(0, 10);
  }
}