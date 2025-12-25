// 数据处理模块
class DataProcessor {
    constructor() {
        this.products = [];
        this.isDataLoaded = false;
        this.loadingPromise = null;
        this.categories = new Set();
        this.brands = new Set();
        this.cache = new Map();
    }

    // 从CSV文件加载数据（添加缓存机制防止重复加载）
    async loadData() {
        // 如果数据已加载，直接返回
        if (this.isDataLoaded) {
            return this.products;
        }
        
        // 如果已有加载请求正在进行，返回该Promise
        if (this.loadingPromise) {
            return this.loadingPromise;
        }
        
        // 创建新的加载Promise并缓存
        this.loadingPromise = this._loadDataInternal();
        return this.loadingPromise;
    }
    
    // 内部加载数据方法
    async _loadDataInternal() {
        try {
            // 尝试从CSV文件加载数据
            let response;
            try {
                response = await fetch('../data/cosmatics dataset.csv');
            } catch (fetchError) {
                console.warn('无法加载CSV文件，将使用模拟数据:', fetchError);
                // 如果加载失败，生成模拟数据
                this.createMockData();
                this.isDataLoaded = true;
                this.loadingPromise = null;
                return this.products;
            }
            
            // 检查响应状态
            if (!response.ok) {
                console.warn(`HTTP错误! 状态: ${response.status}，将使用模拟数据`);
                this.createMockData();
                this.isDataLoaded = true;
                this.loadingPromise = null;
                return this.products;
            }
            
            const csvData = await response.text();
            
            // 验证CSV数据是否为空
            if (!csvData || csvData.trim().length === 0) {
                console.warn('CSV数据为空，将使用模拟数据');
                this.createMockData();
                this.isDataLoaded = true;
                this.loadingPromise = null;
                return this.products;
            }
            
            this.parseCSV(csvData);
            
            // 验证解析后的数据
            if (this.products.length === 0) {
                console.warn('无法从CSV数据中解析出产品信息，将使用模拟数据');
                this.createMockData();
            }
            
            this.extractCategoriesAndBrands();
            this.isDataLoaded = true;
            this.loadingPromise = null;
            
            return this.products;
        } catch (error) {
            console.error('加载数据时出错:', error);
            // 出错时使用模拟数据作为备选方案
            this.createMockData();
            this.isDataLoaded = true;
            this.loadingPromise = null;
            return this.products;
        }
    }

    // 解析CSV数据
    parseCSV(csvData) {
        try {
            const lines = csvData.split('\n');
            if (lines.length < 2) return; // 至少需要标题行和一行数据
            
            const headers = lines[0].split(',').map(header => header.trim());
            
            // 为了提高性能，使用for循环而不是forEach
            for (let i = 1; i < lines.length; i++) {
                const line = lines[i].trim();
                if (!line) continue; // 跳过空行
                
                const product = this.parseCSVLine(line, headers);
                if (product) {
                    this.products.push(product);
                }
            }
        } catch (error) {
            console.error('解析CSV数据时出错:', error);
            throw error;
        }
    }

    // 解析CSV行
    parseCSVLine(line, headers) {
        try {
            // 使用正则表达式处理包含逗号的字段
            const regex = /(?:^|,)("(?:[^"]+|"")*"|[^,]*)/g;
            const matches = [];
            let match;
            
            while ((match = regex.exec(line)) !== null) {
                matches.push(match[1]);
            }
            
            const product = {};
            
            for (let i = 0; i < headers.length; i++) {
                let value = matches[i] || '';
                
                // 移除引号
                if (value.startsWith('"') && value.endsWith('"')) {
                    value = value.substring(1, value.length - 1).replace(/""/g, '"');
                }
                
                const header = headers[i];
                
                // 尝试类型转换
                if (header === 'Price') {
                    product[header] = this.safeParseFloat(value);
                } else if (header === 'Rank') {
                    product[header] = this.safeParseFloat(value);
                } else if (header === 'Combination' || header === 'Dry' || 
                           header === 'Normal' || header === 'Oily' || 
                           header === 'Sensitive') {
                    product[header] = this.safeParseInt(value);
                } else {
                    product[header] = value.trim();
                }
            }
            
            // 基本验证
            if (!product.Name || !product.Label) {
                return null;
            }
            
            return product;
        } catch (error) {
            console.warn('解析CSV行时出错，跳过此行:', error);
            return null;
        }
    }

    // 安全地解析浮点数
    safeParseFloat(value) {
        const parsed = parseFloat(value);
        return isNaN(parsed) ? 0 : parsed;
    }

    // 安全地解析整数
    safeParseInt(value) {
        const parsed = parseInt(value);
        return isNaN(parsed) ? 0 : parsed;
    }

    // 提取类别和品牌信息
    extractCategoriesAndBrands() {
        for (const product of this.products) {
            if (product.Label) {
                this.categories.add(product.Label);
            }
            if (product.Brand) {
                this.brands.add(product.Brand);
            }
        }
    }

    // 创建模拟数据（当无法加载真实数据时使用）
    createMockData() {
        const categories = ['Moisturizer', 'Cleanser', 'Serum', 'Sunscreen', 'Mask'];
        const brands = ['品牌A', '品牌B', '品牌C', '品牌D', '品牌E'];
        const skinTypes = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive'];
        
        const productNames = {
            'Moisturizer': ['水漾保湿面霜', '深层滋养霜', '清爽控油保湿乳', '修复精华霜', '舒缓保湿凝露'],
            'Cleanser': ['温和洁面乳', '深层清洁洗面奶', '氨基酸洁面慕斯', '控油洁面凝胶', '敏感肌专用洁面'],
            'Serum': ['玻尿酸精华液', '维生素C精华', '烟酰胺精华', '视黄醇精华', '积雪草修护精华'],
            'Sunscreen': ['物理防晒霜', '化学防晒乳', '防水防晒喷雾', '敏感肌防晒', '隔离防晒霜'],
            'Mask': ['补水面膜', '清洁面膜', '美白面膜', '抗老面膜', '舒缓面膜']
        };
        
        this.products = [];
        
        // 确保每个类别至少有8个产品
        const productsPerCategory = 8;
        
        categories.forEach(category => {
            for (let i = 0; i < productsPerCategory; i++) {
                const categoryNames = productNames[category];
                const name = categoryNames[Math.floor(Math.random() * categoryNames.length)] + ' ' + (i + 1);
                const brand = brands[Math.floor(Math.random() * brands.length)];
                
                const product = {
                    Name: name,
                    Brand: brand,
                    Label: category,
                    Price: Math.floor(Math.random() * 300) + 1, // 1-300元
                    Rank: (Math.random() * 1.5 + 3.5).toFixed(1), // 3.5-5.0分
                    Ingredients: '水,甘油,透明质酸钠,维生素E,' + this.getRandomIngredients(),
                    // 随机设置适合的肤质
                    Combination: Math.random() > 0.3 ? 1 : 0,
                    Dry: Math.random() > 0.3 ? 1 : 0,
                    Normal: Math.random() > 0.3 ? 1 : 0,
                    Oily: Math.random() > 0.3 ? 1 : 0,
                    Sensitive: Math.random() > 0.6 ? 1 : 0 // 敏感性肌肤的产品较少
                };
                
                // 确保每个产品至少适合一种肤质
                if (skinTypes.every(type => product[type] === 0)) {
                    const randomSkinType = skinTypes[Math.floor(Math.random() * skinTypes.length)];
                    product[randomSkinType] = 1;
                }
                
                this.products.push(product);
            }
        });
        
        // 添加额外的随机产品以达到原有的50个产品数量
        const additionalProducts = 50 - (categories.length * productsPerCategory);
        for (let i = 0; i < additionalProducts; i++) {
            const category = categories[Math.floor(Math.random() * categories.length)];
            const categoryNames = productNames[category];
            const name = categoryNames[Math.floor(Math.random() * categoryNames.length)] + ' ' + (i + 100);
            const brand = brands[Math.floor(Math.random() * brands.length)];
            
            const product = {
                Name: name,
                Brand: brand,
                Label: category,
                Price: Math.floor(Math.random() * 300) + 1,
                Rank: (Math.random() * 1.5 + 3.5).toFixed(1),
                Ingredients: '水,甘油,透明质酸钠,维生素E,' + this.getRandomIngredients(),
                Combination: Math.random() > 0.3 ? 1 : 0,
                Dry: Math.random() > 0.3 ? 1 : 0,
                Normal: Math.random() > 0.3 ? 1 : 0,
                Oily: Math.random() > 0.3 ? 1 : 0,
                Sensitive: Math.random() > 0.6 ? 1 : 0
            };
            
            if (skinTypes.every(type => product[type] === 0)) {
                const randomSkinType = skinTypes[Math.floor(Math.random() * skinTypes.length)];
                product[randomSkinType] = 1;
            }
            
            this.products.push(product);
        }
        
        this.extractCategoriesAndBrands();
    }
    
    // 生成随机成分列表
    getRandomIngredients() {
        const ingredients = ['烟酰胺', '视黄醇', '积雪草提取物', '芦荟提取物', '绿茶提取物', 
                           '神经酰胺', '角鲨烷', '金缕梅', '熊果苷', '维A酸'];
        const count = Math.floor(Math.random() * 3) + 2; // 2-4种额外成分
        const selected = new Set();
        
        while (selected.size < count) {
            selected.add(ingredients[Math.floor(Math.random() * ingredients.length)]);
        }
        
        return Array.from(selected).join(',');
    }

    // 根据过滤条件获取产品
    getProductsByFilters(filters) {
        const { category, minPrice, maxPrice, skinTypes } = filters;
        
        // 使用缓存键提高性能
        const cacheKey = this.getCacheKey(filters);
        if (this.cache.has(cacheKey)) {
            return this.cache.get(cacheKey);
        }
        
        let filtered = [...this.products];
        
        // 类别过滤
        if (category && category !== 'all') {
            filtered = filtered.filter(product => product.Label === category);
        }
        
        // 价格范围过滤
        if (minPrice !== undefined) {
            filtered = filtered.filter(product => product.Price >= minPrice);
        }
        if (maxPrice !== undefined) {
            filtered = filtered.filter(product => product.Price <= maxPrice);
        }
        
        // 肤质过滤
        if (skinTypes && skinTypes.length > 0) {
            filtered = filtered.filter(product => {
                return skinTypes.some(skinType => product[skinType] === 1);
            });
        }
        
        // 缓存结果
        this.cache.set(cacheKey, filtered);
        
        return filtered;
    }
    
    // 生成缓存键
    getCacheKey(filters) {
        return JSON.stringify(filters);
    }

    // 根据类别获取产品
    getProductsByCategory(category) {
        return this.getProductsByFilters({ category });
    }

    // 获取类别统计信息
    getCategoryStats() {
        const stats = {};
        
        for (const product of this.products) {
            const category = product.Label;
            if (!stats[category]) {
                stats[category] = 0;
            }
            stats[category]++;
        }
        
        return stats;
    }

    // 获取价格区间统计信息
    getPriceRangeStats() {
        const ranges = {
            '0-100': 0,
            '101-200': 0,
            '201-300': 0,
            '301-400': 0,
            '401+': 0
        };
        
        for (const product of this.products) {
            const price = product.Price;
            if (price <= 100) {
                ranges['0-100']++;
            } else if (price <= 200) {
                ranges['101-200']++;
            } else if (price <= 300) {
                ranges['201-300']++;
            } else if (price <= 400) {
                ranges['301-400']++;
            } else {
                ranges['401+']++;
            }
        }
        
        return ranges;
    }

    // 根据ID获取产品
    getProductById(index) {
        return this.products[index] || null;
    }
}

// 导出类到全局作用域
window.DataProcessor = DataProcessor;



