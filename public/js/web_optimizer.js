// Web界面优化模块 - 提升响应速度和交互体验
class WebOptimizer {
    constructor() {
        this.observers = {};
        this.initTime = performance.now();
        this.metrics = {
            domLoaded: 0,
            resourcesLoaded: 0,
            firstPaint: 0,
            firstContentfulPaint: 0,
            interactions: []
        };
    }

    // 初始化所有优化
    init() {
        // 监控性能指标
        this.setupPerformanceMonitoring();
        
        // 懒加载图片
        this.setupImageLazyLoading();
        
        // 虚拟滚动（适用于产品列表）
        this.setupVirtualScrolling();
        
        // 骨架屏
        this.setupSkeletonScreens();
        
        // 资源预加载
        this.preloadCriticalResources();
        
        // 优化动画性能
        this.optimizeAnimations();
        
        // 事件委托优化
        this.optimizeEventListeners();
        
        console.log('Web优化模块已初始化');
    }

    // 设置性能监控
    setupPerformanceMonitoring() {
        // 监控DOM加载完成
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => {
                this.metrics.domLoaded = performance.now() - this.initTime;
                console.log(`DOM加载耗时: ${this.metrics.domLoaded.toFixed(2)}ms`);
            });
        } else {
            this.metrics.domLoaded = performance.now() - this.initTime;
        }
        
        // 监控所有资源加载完成
        window.addEventListener('load', () => {
            this.metrics.resourcesLoaded = performance.now() - this.initTime;
            console.log(`所有资源加载耗时: ${this.metrics.resourcesLoaded.toFixed(2)}ms`);
        });
        
        // 监控首次渲染
        if ('performance' in window && 'paint' in performance.getEntriesByType('navigation')[0]) {
            const paintEntries = performance.getEntriesByType('paint');
            paintEntries.forEach(entry => {
                if (entry.name === 'first-paint') {
                    this.metrics.firstPaint = entry.startTime;
                } else if (entry.name === 'first-contentful-paint') {
                    this.metrics.firstContentfulPaint = entry.startTime;
                }
            });
        }
    }

    // 设置图片懒加载
    setupImageLazyLoading() {
        // 检查是否支持IntersectionObserver
        if ('IntersectionObserver' in window) {
            this.observers.imageObserver = new IntersectionObserver((entries, observer) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        const img = entry.target;
                        const src = img.getAttribute('data-src');
                        
                        if (src) {
                            // 图片加载完成后显示
                            img.onload = () => {
                                img.classList.add('fade-in');
                                img.classList.remove('lazy-image');
                            };
                            
                            img.src = src;
                            img.removeAttribute('data-src');
                        }
                        
                        // 加载后不再观察
                        observer.unobserve(img);
                    }
                });
            }, {
                rootMargin: '200px', // 提前200px开始加载
                threshold: 0.01
            });
            
            // 处理现有和未来的懒加载图片
            this.processLazyImages();
            
            // 监听DOM变化，处理新添加的图片
            this.observeDOMChanges();
        } else {
            // 降级方案：立即加载所有图片
            this.loadAllLazyImages();
        }
    }

    // 处理懒加载图片
    processLazyImages() {
        const lazyImages = document.querySelectorAll('.lazy-image[data-src]');
        lazyImages.forEach(img => {
            this.observers.imageObserver.observe(img);
        });
    }

    // 加载所有懒加载图片（降级方案）
    loadAllLazyImages() {
        const lazyImages = document.querySelectorAll('.lazy-image[data-src]');
        lazyImages.forEach(img => {
            const src = img.getAttribute('data-src');
            if (src) {
                img.src = src;
                img.removeAttribute('data-src');
                img.classList.remove('lazy-image');
            }
        });
    }

    // 监听DOM变化
    observeDOMChanges() {
        if ('MutationObserver' in window) {
            this.observers.domObserver = new MutationObserver(mutations => {
                mutations.forEach(mutation => {
                    // 检查是否有新添加的图片元素
                    mutation.addedNodes.forEach(node => {
                        if (node.nodeType === 1) { // 元素节点
                            // 检查当前节点是否是懒加载图片
                            if (node.classList && node.classList.contains('lazy-image') && node.hasAttribute('data-src')) {
                                this.observers.imageObserver.observe(node);
                            }
                            
                            // 检查子节点中是否有懒加载图片
                            const lazyImages = node.querySelectorAll('.lazy-image[data-src]');
                            lazyImages.forEach(img => {
                                this.observers.imageObserver.observe(img);
                            });
                        }
                    });
                });
            });
            
            // 开始观察整个文档
            this.observers.domObserver.observe(document.body, {
                childList: true,
                subtree: true
            });
        }
    }

    // 设置虚拟滚动
    setupVirtualScrolling() {
        const virtualScrollContainers = document.querySelectorAll('.virtual-scroll-container');
        
        virtualScrollContainers.forEach(container => {
            const itemHeight = 320; // 产品卡片高度估计值
            const containerHeight = container.clientHeight;
            const itemCount = parseInt(container.dataset.items, 10) || 50;
            const visibleCount = Math.ceil(containerHeight / itemHeight) + 2; // 多渲染2个作为缓冲
            
            let startIndex = 0;
            let scrollTop = 0;
            
            // 初始化虚拟滚动容器
            const itemsContainer = document.createElement('div');
            itemsContainer.className = 'virtual-items-container';
            itemsContainer.style.position = 'relative';
            itemsContainer.style.height = `${itemHeight * itemCount}px`; // 设置总高度
            
            const visibleItems = document.createElement('div');
            visibleItems.className = 'virtual-visible-items';
            visibleItems.style.position = 'absolute';
            visibleItems.style.top = '0';
            
            itemsContainer.appendChild(visibleItems);
            container.innerHTML = '';
            container.appendChild(itemsContainer);
            
            // 渲染可见项目
            const renderItems = (startIdx) => {
                startIndex = Math.max(0, startIdx);
                const endIndex = Math.min(itemCount, startIndex + visibleCount);
                
                visibleItems.style.transform = `translateY(${startIndex * itemHeight}px)`;
                
                // 清空当前内容
                visibleItems.innerHTML = '';
                
                // 触发自定义事件获取产品数据
                const renderEvent = new CustomEvent('virtualScrollRender', {
                    detail: {
                        startIndex,
                        endIndex,
                        container: visibleItems
                    },
                    bubbles: true
                });
                
                container.dispatchEvent(renderEvent);
            };
            
            // 初始渲染
            renderItems(0);
            
            // 处理滚动事件
            container.addEventListener('scroll', () => {
                scrollTop = container.scrollTop;
                const newStartIndex = Math.floor(scrollTop / itemHeight);
                
                // 只在需要时重新渲染
                if (Math.abs(newStartIndex - startIndex) > 1) {
                    renderItems(newStartIndex);
                }
            });
            
            // 存储滚动信息
            container._virtualScrollInfo = {
                itemHeight,
                itemCount,
                visibleCount,
                renderItems
            };
        });
    }

    // 更新虚拟滚动数据
    updateVirtualScroll(container, newItemCount) {
        if (container._virtualScrollInfo) {
            container._virtualScrollInfo.itemCount = newItemCount;
            
            const itemsContainer = container.querySelector('.virtual-items-container');
            if (itemsContainer) {
                itemsContainer.style.height = `${container._virtualScrollInfo.itemHeight * newItemCount}px`;
            }
            
            // 重新渲染
            container._virtualScrollInfo.renderItems(0);
        }
    }

    // 设置骨架屏
    setupSkeletonScreens() {
        // 注册骨架屏创建方法到window
        window.createProductSkeleton = (count = 6) => {
            let skeletons = '';
            for (let i = 0; i < count; i++) {
                skeletons += `
                <div class="product-card skeleton">
                    <div class="skeleton-image"></div>
                    <div class="product-info">
                        <div class="skeleton-line"></div>
                        <div class="skeleton-line short"></div>
                        <div class="skeleton-line medium"></div>
                        <div class="skeleton-rating"></div>
                    </div>
                </div>`;
            }
            return skeletons;
        };
        
        // 添加骨架屏CSS
        this.addSkeletonCSS();
    }

    // 添加骨架屏CSS
    addSkeletonCSS() {
        if (!document.getElementById('skeleton-css')) {
            const style = document.createElement('style');
            style.id = 'skeleton-css';
            style.textContent = `
                .skeleton {
                    background: none !important;
                    overflow: hidden;
                    position: relative;
                }
                
                .skeleton::after {
                    content: '';
                    position: absolute;
                    top: 0;
                    left: -100%;
                    width: 100%;
                    height: 100%;
                    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
                    animation: skeleton-loading 1.5s infinite;
                }
                
                @keyframes skeleton-loading {
                    100% {
                        left: 100%;
                    }
                }
                
                .skeleton-image {
                    height: 200px;
                    background-color: #e0e0e0;
                }
                
                .skeleton-line {
                    height: 20px;
                    background-color: #e0e0e0;
                    margin-bottom: 10px;
                    border-radius: 4px;
                }
                
                .skeleton-line.short {
                    width: 60%;
                }
                
                .skeleton-line.medium {
                    width: 80%;
                }
                
                .skeleton-rating {
                    height: 16px;
                    background-color: #e0e0e0;
                    width: 120px;
                    border-radius: 4px;
                }
                
                .fade-in {
                    animation: fadeIn 0.5s ease-in;
                }
                
                @keyframes fadeIn {
                    from {
                        opacity: 0;
                    }
                    to {
                        opacity: 1;
                    }
                }
                
                .lazy-image {
                    opacity: 0;
                    transition: opacity 0.5s ease;
                    background-color: #f5f5f5;
                }
            `;
            document.head.appendChild(style);
        }
    }

    // 预加载关键资源
    preloadCriticalResources() {
        // 预加载关键字体
        this.preloadFonts();
        
        // 预加载首屏图片
        this.preloadAboveFoldImages();
    }

    // 预加载字体
    preloadFonts() {
        // 使用系统字体栈，避免外部字体依赖
        if (!document.getElementById('fallback-fonts')) {
            const style = document.createElement('style');
            style.id = 'fallback-fonts';
            style.textContent = `
                /* 系统字体栈，优先使用本地中文字体 */
                body {
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 
                               'Microsoft YaHei UI', 'Microsoft YaHei', '微软雅黑', 
                               'PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 
                               'Helvetica Neue', Helvetica, Arial, sans-serif;
                }
                
                /* 确保在无法加载外部字体时仍有良好的排版效果 */
                h1, h2, h3, h4, h5, h6 {
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 
                               'Microsoft YaHei UI', 'Microsoft YaHei', '微软雅黑', 
                               'PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 
                               'Helvetica Neue', Helvetica, Arial, sans-serif;
                    font-weight: 600;
                }
            `;
            document.head.appendChild(style);
        }
        
        // 记录字体加载状态
        console.log('使用系统字体栈，避免外部字体依赖');
    }

    // 预加载首屏图片
    preloadAboveFoldImages() {
        const viewportHeight = window.innerHeight;
        const images = document.querySelectorAll('img');
        
        images.forEach(img => {
            const rect = img.getBoundingClientRect();
            // 预加载视口内或接近视口的图片
            if (rect.top < viewportHeight * 1.5) {
                if (img.dataset.src) {
                    const src = img.dataset.src;
                    const link = document.createElement('link');
                    link.rel = 'preload';
                    link.as = 'image';
                    link.href = src;
                    document.head.appendChild(link);
                }
            }
        });
    }

    // 优化动画性能
    optimizeAnimations() {
        // 优化CSS动画，使用transform和opacity
        this.addHighPerformanceAnimations();
        
        // 实现requestAnimationFrame优化
        this.optimizeJavaScriptAnimations();
    }

    // 添加高性能动画CSS
    addHighPerformanceAnimations() {
        if (!document.getElementById('performance-animations')) {
            const style = document.createElement('style');
            style.id = 'performance-animations';
            style.textContent = `
                /* 使用GPU加速的动画类 */
                .gpu-accelerate {
                    transform: translateZ(0);
                    will-change: transform;
                }
                
                /* 优化的产品卡片悬停效果 */
                .product-card {
                    transform: translateZ(0);
                    will-change: transform, box-shadow;
                    transition: transform 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94), 
                                box-shadow 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
                }
                
                /* 平滑滚动优化 */
                html {
                    scroll-behavior: smooth;
                }
                
                /* 减少重绘的样式 */
                .no-repaint {
                    position: absolute;
                    will-change: transform, opacity;
                }
            `;
            document.head.appendChild(style);
        }
    }

    // 优化JavaScript动画
    optimizeJavaScriptAnimations() {
        // 提供优化的动画方法
        window.optimizedAnimation = (callback, duration = 300) => {
            const startTime = performance.now();
            
            const animate = (currentTime) => {
                const elapsed = currentTime - startTime;
                const progress = Math.min(elapsed / duration, 1);
                
                // 使用缓动函数
                const easeProgress = this.easeOutCubic(progress);
                
                callback(easeProgress, progress);
                
                if (progress < 1) {
                    requestAnimationFrame(animate);
                }
            };
            
            requestAnimationFrame(animate);
        };
        
        // 缓动函数
        window.easeOutCubic = this.easeOutCubic;
    }

    // 缓动函数 - 三次方缓出
    easeOutCubic(t) {
        return 1 - Math.pow(1 - t, 3);
    }

    // 优化事件监听器
    optimizeEventListeners() {
        // 实现事件委托的辅助方法
        window.delegateEvent = (parentSelector, eventType, childSelector, handler) => {
            const parent = document.querySelector(parentSelector);
            if (!parent) return;
            
            parent.addEventListener(eventType, (event) => {
                const closest = event.target.closest(childSelector);
                if (closest && parent.contains(closest)) {
                    // 设置this为closest元素，传递原始事件和匹配的元素
                    handler.call(closest, event, closest);
                }
            });
        };
    }

    // 批量更新DOM以提高性能
    batchDOMUpdates(callback) {
        if ('requestAnimationFrame' in window) {
            requestAnimationFrame(() => {
                requestAnimationFrame(callback);
            });
        } else {
            setTimeout(callback, 0);
        }
    }

    // 缓存DOM查询结果
    cacheDOM(selectors) {
        const cache = {};
        
        Object.keys(selectors).forEach(key => {
            cache[key] = document.querySelector(selectors[key]);
        });
        
        return cache;
    }

    // 检测并报告性能问题
    reportPerformanceIssues() {
        const issues = [];
        
        // 检查大图片
        const largeImages = Array.from(document.querySelectorAll('img')).filter(img => {
            return img.naturalWidth > 1200 || img.naturalHeight > 1200;
        });
        
        if (largeImages.length > 0) {
            issues.push(`发现 ${largeImages.length} 张过大的图片，建议优化尺寸`);
        }
        
        // 检查过多的DOM元素
        const totalElements = document.querySelectorAll('*').length;
        if (totalElements > 2000) {
            issues.push(`页面DOM元素过多 (${totalElements})，可能影响性能`);
        }
        
        return issues;
    }
}

// 导出到window对象
window.WebOptimizer = WebOptimizer;

// 当DOM加载完成后初始化优化器
document.addEventListener('DOMContentLoaded', () => {
    const optimizer = new WebOptimizer();
    optimizer.init();
    window.optimizer = optimizer;
});