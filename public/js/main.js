// 主JavaScript文件 - 处理用户交互和DOM操作

class CosmeticRecommendationSystem {
    constructor() {
        // 初始化数据处理器和推荐器
        this.dataProcessor = new DataProcessor();
        this.recommender = new Recommender(this.dataProcessor);
        // 存储实例到window，以便在事件处理中访问
        window.cosmeticSystem = this;
    }

    // 初始化应用
    async initialize() {
        // 加载数据添加页面加载动画
        this.addPageLoadAnimation();
        
        // 加载数据
        await this.loadData();
        
        // 初始化事件监听器
        this.setupEventListeners();
        
        // 初始化图表
        this.initializeCharts();
        
        // 显示热门产品（异步调用）
        await this.displayTopProducts();
    }
    
    // 添加页面加载动画
    addPageLoadAnimation() {
        document.body.classList.add('page-loading');
        
        // 监听页面内容加载完成
        window.addEventListener('load', () => {
            setTimeout(() => {
                document.body.classList.remove('page-loading');
            }, 500);
        });
    }
    
    // 显示通知
    showNotification(message, type = 'info') {
        // 检查是否已存在通知元素
        let notification = document.getElementById('notification');
        
        if (!notification) {
            // 创建通知元素
            notification = document.createElement('div');
            notification.id = 'notification';
            notification.style.position = 'fixed';
            notification.style.bottom = '20px';
            notification.style.right = '20px';
            notification.style.padding = '15px 25px';
            notification.style.borderRadius = '8px';
            notification.style.color = 'white';
            notification.style.fontWeight = 'bold';
            notification.style.zIndex = '3000';
            notification.style.opacity = '0';
            notification.style.transform = 'translateY(20px)';
            notification.style.transition = 'opacity 0.3s ease, transform 0.3s ease';
            document.body.appendChild(notification);
        }
        
        // 设置通知类型样式
        switch (type) {
            case 'success':
                notification.style.backgroundColor = '#2ecc71';
                break;
            case 'error':
                notification.style.backgroundColor = '#e74c3c';
                break;
            case 'warning':
                notification.style.backgroundColor = '#f39c12';
                break;
            default:
                notification.style.backgroundColor = '#3498db';
        }
        
        // 设置消息并显示
        notification.textContent = message;
        
        // 触发重排
        void notification.offsetWidth;
        
        // 显示通知
        notification.style.opacity = '1';
        notification.style.transform = 'translateY(0)';
        
        // 3秒后隐藏通知
        setTimeout(() => {
            notification.style.opacity = '0';
            notification.style.transform = 'translateY(20px)';
        }, 3000);
    }

    // 加载数据
    async loadData() {
        try {
            // 显示加载状态
            this.showLoading(true);
            
            await this.dataProcessor.loadData();
            console.log('数据加载成功，共', this.dataProcessor.products.length, '个产品');
            
            this.showNotification('数据加载成功，共 ' + this.dataProcessor.products.length + ' 个产品', 'success');
        } catch (error) {
            console.error('数据加载失败:', error);
            this.showNotification('数据加载失败，请稍后重试', 'error');
        } finally {
            // 隐藏加载状态
            this.showLoading(false);
        }
    }
    
    // 显示加载状态
    showLoading(show) {
        const loadingElement = document.getElementById('loading');
        if (loadingElement) {
            loadingElement.style.display = show ? 'flex' : 'none';
        }
        
        // 禁用/启用推荐按钮
        const recommendButton = document.getElementById('recommend-btn');
        if (recommendButton) {
            recommendButton.disabled = show;
        }
        
        // 禁用/启用分类筛选按钮
        const filterButtons = document.querySelectorAll('.filter-btn, .tab-btn');
        filterButtons.forEach(button => {
            button.disabled = show;
        });
    }

    // 设置事件监听器
    setupEventListeners() {
        // 导航栏交互
        this.setupNavigation();
        
        // 推荐按钮点击
        document.getElementById('recommend-btn').addEventListener('click', () => this.handleRecommend());
        
        // 价格滑块变化
        this.setupPriceSliders();
        
        // 分类标签点击
        this.setupCategoryTabs();
        
        // 模态框控制
        this.setupModal();
    }

    // 设置导航交互
    setupNavigation() {
        const navLinks = document.querySelectorAll('nav a');
        navLinks.forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                
                // 移除所有活动状态
                navLinks.forEach(a => a.classList.remove('active'));
                
                // 添加当前活动状态
                link.classList.add('active');
                
                // 滚动到对应部分
                const targetId = link.getAttribute('href');
                const targetSection = document.querySelector(targetId);
                if (targetSection) {
                    window.scrollTo({
                        top: targetSection.offsetTop - 70,
                        behavior: 'smooth'
                    });
                }
            });
        });
    }

    // 设置价格滑块
    setupPriceSliders() {
        const minSlider = document.getElementById('price-min');
        const maxSlider = document.getElementById('price-max');
        const minPriceDisplay = document.getElementById('min-price');
        const maxPriceDisplay = document.getElementById('max-price');
        
        minSlider.addEventListener('input', () => {
            minPriceDisplay.textContent = minSlider.value;
            if (parseInt(minSlider.value) > parseInt(maxSlider.value)) {
                maxSlider.value = minSlider.value;
                maxPriceDisplay.textContent = minSlider.value;
            }
        });
        
        maxSlider.addEventListener('input', () => {
            maxPriceDisplay.textContent = maxSlider.value;
            if (parseInt(maxSlider.value) < parseInt(minSlider.value)) {
                minSlider.value = maxSlider.value;
                minPriceDisplay.textContent = maxSlider.value;
            }
        });
    }

    // 设置分类标签
    setupCategoryTabs() {
        const tabButtons = document.querySelectorAll('.tab-btn');
        tabButtons.forEach(button => {
            button.addEventListener('click', () => {
                // 移除所有活动状态
                tabButtons.forEach(btn => btn.classList.remove('active'));
                
                // 添加当前活动状态
                button.classList.add('active');
                
                // 显示对应分类的产品
                const category = button.getAttribute('data-category');
                this.displayCategoryProducts(category);
            });
        });
    }

    // 设置模态框
    setupModal() {
        const modal = document.getElementById('product-modal');
        const closeBtn = document.querySelector('.close-btn');
        
        if (closeBtn) {
            closeBtn.addEventListener('click', () => {
                this.hideProductDetails();
            });
        }
        
        window.addEventListener('click', (e) => {
            if (e.target === modal) {
                this.hideProductDetails();
            }
        });
        
        // 添加ESC键监听
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && modal.classList.contains('show')) {
                this.hideProductDetails();
            }
        });
    }

    // 处理推荐请求
    async handleRecommend() {
        const recommendationsContainer = document.getElementById('recommendations');
        
        // 显示加载状态
        recommendationsContainer.innerHTML = '<div class="loading">正在生成推荐...</div>';
        
        try {
            // 收集用户偏好
            const preferences = this.collectUserPreferences();
            
            console.log('开始获取推荐，调用getPersonalRecommendations方法');
            // 获取推荐结果（异步）
            const recommendationsResult = await this.recommender.getPersonalRecommendations(preferences);
            
            // 从结果中提取产品数组，避免TypeError: products.forEach is not a function错误
            const products = recommendationsResult && recommendationsResult.recommendations ? 
                           recommendationsResult.recommendations : [];
            
            // 显示推荐结果，并传递用户偏好用于生成推荐理由
            this.displayProducts(products, recommendationsContainer, preferences);
            
            // 显示通知
            this.showNotification('推荐完成！', 'success');
        } catch (error) {
            console.error('推荐过程中出错:', error);
            recommendationsContainer.innerHTML = '<div class="error">推荐生成失败，请稍后重试</div>';
            this.showNotification('推荐生成失败，请稍后重试', 'error');
        }
    }

    // 收集用户偏好
    collectUserPreferences() {
        const skinTypes = [];
        const checkboxes = document.querySelectorAll('.checkbox-group input[type="checkbox"]:checked');
        checkboxes.forEach(checkbox => {
            skinTypes.push(checkbox.value);
        });
        
        return {
            skinTypes,
            category: document.getElementById('product-category').value,
            minPrice: parseInt(document.getElementById('price-min').value),
            maxPrice: parseInt(document.getElementById('price-max').value)
        };
    }

    // 显示产品列表
    displayProducts(products, container, preferences = null) {
        if (products.length === 0) {
            container.innerHTML = '<div class="empty-state"><h3>暂无匹配产品</h3><p>请尝试调整筛选条件</p></div>';
            return;
        }
        
        container.innerHTML = '';
        
        // 添加产品筛选信息
        const filterInfo = document.createElement('div');
        filterInfo.className = 'filter-info';
        
        let filtersText = '筛选条件: ';
        let filters = [];
        
        if (preferences) {
            if (preferences.skinTypes && preferences.skinTypes.length > 0) {
                filters.push(`肤质: ${preferences.skinTypes.join(', ')}`);
            }
            
            if (preferences.category && preferences.category !== 'all') {
                filters.push(`类别: ${preferences.category}`);
            }
            
            filters.push(`价格: ¥${preferences.minPrice} - ¥${preferences.maxPrice}`);
        }
        
        filterInfo.textContent = filters.length > 0 ? filtersText + filters.join(', ') : '全部产品';
        container.prepend(filterInfo);
        
        // 批量创建产品卡片
        const fragment = document.createDocumentFragment();
        
        products.forEach((product, index) => {
            const productCard = this.createProductCard(product, index, preferences);
            productCard.style.opacity = '0';
            productCard.style.transform = 'translateY(20px)';
            productCard.style.transition = `opacity 0.3s ease, transform 0.3s ease, box-shadow 0.3s ease`;
            productCard.style.transitionDelay = `${index * 30}ms`;
            fragment.appendChild(productCard);
        });
        
        container.appendChild(fragment);
        
        // 触发重排后应用动画
        setTimeout(() => {
            const cards = container.querySelectorAll('.product-card');
            cards.forEach(card => {
                card.style.opacity = '1';
                card.style.transform = 'translateY(0)';
            });
        }, 10);
    }

    // 创建产品卡片
    createProductCard(product, index, preferences = null) {
        const card = document.createElement('div');
        card.className = 'product-card';
        card.setAttribute('data-index', index);
        
        // 获取产品适合的肤质类型
        const skinTypes = [];
        if (product.Combination === 1) skinTypes.push('混合性');
        if (product.Dry === 1) skinTypes.push('干性');
        if (product.Normal === 1) skinTypes.push('中性');
        if (product.Oily === 1) skinTypes.push('油性');
        if (product.Sensitive === 1) skinTypes.push('敏感性');
        
        // 创建评分星星
        const ratingStars = '★'.repeat(Math.floor(product.Rank)) + '☆'.repeat(5 - Math.floor(product.Rank));
        
        // 获取推荐理由（如果有偏好信息）
        let recommendationReason = '';
        if (preferences && preferences.skinTypes && preferences.skinTypes.length > 0) {
            recommendationReason = this.recommender.getRecommendationReason(product, preferences.skinTypes);
        }
        
        card.innerHTML = `
            <div class="product-info">
                <span class="brand">${product.Brand}</span>
                <h3>${product.Name}</h3>
                <div class="product-rating">
                    <span class="rating-stars">${ratingStars}</span>
                    <span>${product.Rank}</span>
                </div>
                ${recommendationReason ? `<div class="recommendation-reason">${recommendationReason}</div>` : ''}
                ${product.matchScore ? `<div class="match-score">匹配度: ${product.matchScore}%</div>` : ''}
                <div class="price">¥${product.Price}</div>
                <div class="skin-types">
                    ${skinTypes.map(type => `<span class="skin-type-badge">${type}</span>`).join('')}
                </div>
            </div>
        `;
        
        // 添加点击事件以显示详情
        card.addEventListener('click', () => {
            this.showProductDetails(index);
        });
        
        return card;
    }

    // 显示产品详情
    showProductDetails(productIndex) {
        const product = this.dataProcessor.getProductById(productIndex);
        const modal = document.getElementById('product-modal');
        const modalContent = document.getElementById('modal-product-details');
        
        if (!product) return;
        
        // 获取产品适合的肤质类型
        const skinTypes = [];
        if (product.Combination === 1) skinTypes.push('混合性肌肤');
        if (product.Dry === 1) skinTypes.push('干性肌肤');
        if (product.Normal === 1) skinTypes.push('中性肌肤');
        if (product.Oily === 1) skinTypes.push('油性肌肤');
        if (product.Sensitive === 1) skinTypes.push('敏感性肌肤');
        
        // 分割成分列表
        const ingredients = product.Ingredients.split(',').map(ing => ing.trim()).filter(ing => ing.length > 0);
        
        modalContent.innerHTML = `
            <h2>${product.Name}</h2>
            <div class="detail-section">
                <h3>品牌信息</h3>
                <p>${product.Brand} - ${product.Label}</p>
            </div>
            <div class="detail-section">
                <h3>价格与评分</h3>
                <p>价格: ¥${product.Price} | 用户评分: ${product.Rank}/5</p>
            </div>
            <div class="detail-section">
                <h3>适合肤质</h3>
                <p>${skinTypes.join('、')}</p>
            </div>
            <div class="detail-section">
                <h3>成分列表</h3>
                <div class="ingredients-list">
                    ${ingredients.map(ing => `<span class="ingredient-badge">${ing}</span>`).join('')}
                </div>
            </div>
        `;
        
        // 显示模态框（带动画）
        modal.classList.add('show');
        
        // 防止背景滚动
        document.body.style.overflow = 'hidden';
        
        // 存储实例到window，以便在事件处理中访问
        window.cosmeticSystem = this;
    }
    
    // 隐藏产品详情模态框（带动画）
    hideProductDetails() {
        const modal = document.getElementById('product-modal');
        modal.classList.remove('show');
        
        // 等待动画完成后完全隐藏
        setTimeout(() => {
            modal.style.display = 'none';
            document.body.style.overflow = 'auto';
        }, 300);
    }
    
    // ESC键处理函数
    escapeKeyHandler(event) {
        if (event.key === 'Escape') {
            const modal = document.getElementById('product-modal');
            if (modal.classList.contains('show')) {
                const system = window.cosmeticSystem;
                if (system && system.hideProductDetails) {
                    system.hideProductDetails();
                }
            }
        }
    }

    // 显示热门产品
    async displayTopProducts() {
        try {
            const topProducts = await this.recommender.getTopRatedProducts(6);
            const categoryProductsContainer = document.getElementById('category-products');
            this.displayProducts(topProducts, categoryProductsContainer);
        } catch (error) {
            console.error('显示热门产品失败:', error);
        }
    }

    // 显示分类产品
    displayCategoryProducts(category) {
        // 反向转换：将中文类别名转回英文
        const reverseTranslateCategory = (chineseName) => {
            const reverseTranslations = {
                '保湿面霜': 'Moisturizer',
                '洁面产品': 'Cleanser',
                '精华液': 'Serum',
                '防晒霜': 'Sunscreen',
                '面膜': 'Mask',
                '全部类别': 'all'
            };
            return reverseTranslations[chineseName] || chineseName;
        };
        
        // 转换为英文类别名以匹配数据中的Label字段
        const englishCategory = reverseTranslateCategory(category);
        
        // 获取对应分类的产品
        const products = this.dataProcessor.getProductsByCategory(englishCategory);
        const container = document.getElementById('category-products');
        
        // 创建分类描述和统计信息
        const categoryStats = this.createCategoryInfo(category, products.length);
        
        // 显示产品并传递分类信息
        this.displayProducts(products, container, { category });
        
        // 添加分类描述
        const categoryInfoContainer = document.createElement('div');
        categoryInfoContainer.className = 'category-info';
        categoryInfoContainer.innerHTML = categoryStats;
        
        // 确保在产品网格前添加分类信息
        if (container.firstChild) {
            container.insertBefore(categoryInfoContainer, container.firstChild);
        } else {
            container.appendChild(categoryInfoContainer);
        }
    }
    
    // 创建分类信息和统计
    createCategoryInfo(category, productCount) {
        const categoryName = this.translateCategory(category);
        
        // 为不同分类提供简短描述
        const categoryDescriptions = {
            'Moisturizer': '保湿面霜帮助锁住肌肤水分，提供持久滋润，适合各种肤质日常使用。',
            'Cleanser': '洁面产品帮助清除面部污垢和多余油脂，是护肤程序的第一步。',
            'Serum': '精华液富含高浓度活性成分，可针对性解决特定肌肤问题。',
            'Sunscreen': '防晒霜可有效阻挡紫外线伤害，预防肌肤老化和色斑形成。',
            'Mask': '面膜提供深层护理，可根据不同功效选择适合的产品类型。',
            'all': '浏览我们的全部护肤产品，找到最适合您的选择。'
        };
        
        const description = categoryDescriptions[category] || '探索我们精选的护肤产品。';
        
        return `
            <div class="category-header">
                <h3>${categoryName}</h3>
                <p class="category-description">${description}</p>
                <div class="category-stats">
                    <span>共 ${productCount} 款产品</span>
                </div>
            </div>
        `;
    }

    // 初始化图表
    initializeCharts() {
        // 类别分布图表
        this.createCategoryChart();
        
        // 价格区间图表
        this.createPriceRangeChart();
    }
    
    // 翻译肤质类型为中文
    translateSkinType(skinType) {
        const translations = {
            'Combination': '混合性',
            'Dry': '干性',
            'Normal': '中性',
            'Oily': '油性',
            'Sensitive': '敏感性'
        };
        return translations[skinType] || skinType;
    }
    
    // 翻译产品类别为中文
    translateCategory(category) {
        const translations = {
            'Moisturizer': '保湿面霜',
            'Cleanser': '洁面产品',
            'Serum': '精华液',
            'Sunscreen': '防晒霜',
            'Mask': '面膜',
            'all': '全部类别'
        };
        return translations[category] || category;
    }

    // 创建类别分布图表
    createCategoryChart() {
        const ctx = document.getElementById('categoryChart').getContext('2d');
        const categoryStats = this.dataProcessor.getCategoryStats();
        
        // 转换类别名称为中文
        const labels = Object.keys(categoryStats).map(category => this.translateCategory(category));
        
        new Chart(ctx, {
            type: 'pie',
            data: {
                labels: labels,
                datasets: [{
                    data: Object.values(categoryStats),
                    backgroundColor: [
                        '#ff6b81',
                        '#ff9ff3',
                        '#5f27cd',
                        '#0abde3',
                        '#10ac84',
                        '#feca57'
                    ],
                    borderWidth: 2,
                    borderColor: '#ffffff'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'right',
                        labels: {
                            font: {
                                family: 'Microsoft YaHei'
                            }
                        }
                    },
                    title: {
                        display: true,
                        text: '产品类别分布',
                        font: {
                            family: 'Microsoft YaHei',
                            size: 16
                        }
                    }
                }
            }
        });
    }

    // 创建价格区间图表
    createPriceRangeChart() {
        const ctx = document.getElementById('priceRangeChart').getContext('2d');
        const priceStats = this.dataProcessor.getPriceRangeStats();
        
        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: Object.keys(priceStats),
                datasets: [{
                    label: '产品数量',
                    data: Object.values(priceStats),
                    backgroundColor: '#5f27cd',
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    title: {
                        display: true,
                        text: '产品价格区间分布',
                        font: {
                            family: 'Microsoft YaHei',
                            size: 16
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: {
                            font: {
                                family: 'Microsoft YaHei'
                            }
                        }
                    },
                    x: {
                        ticks: {
                            font: {
                                family: 'Microsoft YaHei'
                            }
                        }
                    }
                }
            }
        });
    }
}

// 当页面加载完成后初始化应用
document.addEventListener('DOMContentLoaded', () => {
    const app = new CosmeticRecommendationSystem();
    app.initialize();
});