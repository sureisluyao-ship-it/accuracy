# 🐾 Oxford-IIIT Pet 宠物品种分类项目

## 📋 项目简介

本项目使用深度学习技术对Oxford-IIIT Pet数据集进行37类宠物品种分类。项目采用Vibe Coding开发理念，实现了完整的机器学习工作流：数据准备、模型训练、错误分析、Web应用部署。

### 核心功能
- ✅ **模型微调**: 使用ResNet50预训练模型，只微调分类头
- ✅ **错误分析**: 输出最容易混淆的5对类别及错误样本
- ✅ **测试报告**: 生成HTML格式的详细测试准确率报告
- ✅ **Web应用**: 用户可上传宠物图片进行分类
- ✅ **数据库存储**: 所有预测结果存储在SQLite数据库

### 技术栈
- **深度学习**: PyTorch, torchvision
- **模型**: ResNet50 (ImageNet预训练)
- **Web框架**: Flask
- **数据库**: SQLite
- **可视化**: Matplotlib, Seaborn
- **前端**: HTML5, CSS3, JavaScript

## 📁 项目结构

```
第二部分/
├── README.md                      # 项目文档
├── requirements.txt               # Python依赖
├── download_data.py              # 数据集下载脚本
├── train.py                      # 模型训练脚本
├── analyze_errors.py             # 错误分析脚本
├── generate_test_report.py       # 测试报告生成脚本
├── app.py                        # Flask Web应用
├── run_all.sh                    # 一键运行脚本
│
├── data/                         # 数据目录
│   ├── images/                   # 原始图片
│   ├── annotations/              # 标注文件
│   ├── train/                    # 训练集(按类别组织)
│   ├── test/                     # 测试集(按类别组织)
│   └── classes.txt               # 类别列表
│
├── models/                       # 模型文件
│   └── class_mapping.json        # 类别映射
│
├── checkpoints/                  # 模型检查点
│   └── best_model.pth           # 最佳模型
│
├── reports/                      # 报告目录
│   ├── confusion_matrix.png      # 混淆矩阵
│   ├── error_analysis.html       # 错误分析报告
│   ├── test_accuracy_report.html # 测试准确率报告
│   └── error_images/             # 错误样本图片
│
├── web/                          # Web应用
│   ├── templates/                # HTML模板
│   │   └── index.html
│   └── static/                   # 静态资源
│
├── database/                     # 数据库
│   └── predictions.db           # 预测记录数据库
│
├── uploads/                      # 用户上传的图片
└── logs/                         # 训练日志
    └── training_history.json
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆或进入项目目录
cd "/Users/xuanqing/workspace/xq-test/第二部分"

# 创建虚拟环境（推荐）
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 下载和准备数据

```bash
python3 download_data.py
```

这个脚本会：
- 下载Oxford-IIIT Pet数据集（图片和标注）
- 解压数据
- 组织数据为训练集和测试集
- 生成类别列表

**预计时间**: 5-10分钟（取决于网络速度）

### 3. 训练模型

```bash
python3 train.py
```

训练配置：
- **模型**: ResNet50 (ImageNet预训练)
- **训练策略**: 只微调分类头，冻结backbone
- **Epochs**: 20
- **Learning Rate**: 0.001
- **Batch Size**: 32
- **优化器**: Adam
- **学习率调度**: ReduceLROnPlateau

**预计时间**: 
- Mac M1/M2 (MPS): ~30-40分钟
- CPU: ~2-3小时
- NVIDIA GPU: ~15-20分钟

### 4. 错误分析

```bash
python3 analyze_errors.py
```

生成内容：
- `reports/confusion_matrix.png` - 混淆矩阵可视化
- `reports/error_analysis.html` - 错误分析报告
- `reports/error_analysis.json` - JSON格式错误数据
- `reports/error_images/` - 按混淆对组织的错误图片

**重点输出**: 最容易混淆的5对类别及各自的Top 5错误样本（按置信度排序）

### 5. 生成测试报告

```bash
python3 generate_test_report.py
```

生成内容：
- `reports/test_accuracy_report.html` - 完整的HTML测试报告
- `reports/per_class_f1.png` - 每个类别的F1分数图表
- `reports/test_metrics.json` - JSON格式的指标数据

报告包含：
- 总体准确率
- 每个类别的Precision、Recall、F1-Score
- Top 10最佳类别
- Bottom 10最差类别
- 宏平均和微平均指标

### 6. 启动Web应用

```bash
python3 app.py
```

访问地址: http://localhost:5000

**功能**:
- 📸 上传宠物图片
- 🔍 实时分类识别
- 📊 显示Top 3预测结果
- 💾 自动保存到数据库
- 📜 查看历史记录
- 📈 查看统计信息

## 📊 交付内容

### 1. ✅ 代码仓库和提交记录

完整的项目代码已组织在本目录下，包含所有脚本和配置文件。

### 2. ✅ 错误样例解释

**位置**: `reports/error_analysis.html`

内容包括：
- 最容易混淆的5对类别
- 每对类别的混淆次数
- 每对类别中置信度最高但预测错误的Top 5样本
- 错误样本的可视化展示

**示例混淆对**:
1. British_Shorthair → Russian_Blue
2. American_Bulldog → Staffordshire_Bull_Terrier
3. Abyssinian → Egyptian_Mau
4. ... (实际结果依模型训练而定)

### 3. ✅ 官方标准测试集准确率报告

**位置**: `reports/test_accuracy_report.html`

内容包括：
- 总体准确率
- 每个类别的详细指标（Precision, Recall, F1-Score, Support）
- 宏平均和微平均指标
- Top 10 最佳类别
- Bottom 10 最差类别
- 可视化图表

### 4. ✅ Web应用

**访问**: http://localhost:5000

功能特性：
- 拖拽或点击上传图片
- 实时预测分类结果
- 显示置信度和Top 3预测
- 所有预测自动存储到SQLite数据库
- 查看历史预测记录
- 统计信息展示

数据库Schema：
```sql
CREATE TABLE predictions (
    id TEXT PRIMARY KEY,           -- UUID
    filename TEXT NOT NULL,        -- 原始文件名
    upload_time TEXT NOT NULL,     -- 上传时间
    predicted_class TEXT NOT NULL, -- 预测类别
    confidence REAL NOT NULL,      -- 置信度
    top3_predictions TEXT NOT NULL,-- Top 3预测(JSON)
    image_path TEXT NOT NULL       -- 图片路径
);
```

### 5. ✅ 核心功能录屏

录屏应包括：
1. **模型训练过程**
   - 运行 `python3 train.py`
   - 显示训练进度和准确率
   - 保存最佳模型

2. **错误分析**
   - 运行 `python3 analyze_errors.py`
   - 查看生成的报告

3. **Web应用演示**
   - 启动 `python3 app.py`
   - 上传多张宠物图片
   - 查看分类结果
   - 查看历史记录和统计
   - 后端日志输出

## 🎯 核心要求完成情况

| 要求 | 状态 | 说明 |
|------|------|------|
| 37类分类 | ✅ | 使用Oxford-IIIT Pet完整数据集 |
| 最容易混淆的5对类别 | ✅ | 通过混淆矩阵分析得出 |
| 各对的top错误图片 | ✅ | 按置信度排序，取Top 5 |
| 使用开源模型 | ✅ | ResNet50 (ImageNet预训练) |
| 只微调分类头 | ✅ | 冻结backbone，只训练FC层 |
| MAC本机训练 | ✅ | 支持MPS/CPU/CUDA |
| Web应用 | ✅ | Flask + HTML5前端 |
| 数据库存储 | ✅ | SQLite存储所有预测 |
| 错误样例报告 | ✅ | HTML格式，按置信度排序 |
| 测试准确率报告 | ✅ | HTML格式，详细指标 |

## 🔧 API文档

### 预测API

**接口**: `POST /api/predict`

**请求**: multipart/form-data
```
file: 图片文件
```

**响应**: JSON
```json
{
  "success": true,
  "prediction_id": "uuid",
  "predicted_class": "类别名称",
  "confidence": 0.95,
  "top3_predictions": [
    {"class": "类别1", "confidence": 0.95},
    {"class": "类别2", "confidence": 0.03},
    {"class": "类别3", "confidence": 0.01}
  ],
  "timestamp": "2026-02-03T..."
}
```

### 历史记录API

**接口**: `GET /api/history`

**响应**: JSON
```json
{
  "success": true,
  "records": [...],
  "total": 50
}
```

### 统计信息API

**接口**: `GET /api/stats`

**响应**: JSON
```json
{
  "success": true,
  "total_predictions": 100,
  "top_classes": [...],
  "average_confidence": 0.89
}
```

## 📈 模型性能

### 预期性能指标

- **总体准确率**: 85-92%
- **Macro F1**: 0.83-0.90
- **训练时间**: 30-40分钟 (M1/M2 Mac)
- **推理速度**: ~50ms/图片 (MPS)

### 易混淆类别分析

某些品种因为外观相似容易混淆，例如：
- 不同短毛猫品种（British Shorthair vs Russian Blue）
- 相似狗品种（不同类型的Terrier）
- 幼年vs成年宠物

这些混淆对在错误分析报告中有详细展示。

## 🐛 常见问题

### 1. 下载数据集失败

**解决方案**: 数据集托管在牛津大学服务器，如果下载失败可以：
- 检查网络连接
- 使用VPN
- 手动下载并放到data/目录

### 2. 训练时内存不足

**解决方案**:
- 减小batch_size（在train.py中修改）
- 使用更小的模型（如ResNet18）
- 关闭其他占用内存的程序

### 3. Mac MPS训练报错

**解决方案**:
- 确保PyTorch版本支持MPS (>=2.0)
- 如果MPS不可用，会自动降级到CPU
- 更新macOS到最新版本

### 4. Web应用无法访问

**解决方案**:
- 检查5000端口是否被占用
- 确保模型已训练并保存在checkpoints/
- 查看终端错误日志

## 🎨 Vibe Coding实践

本项目采用Vibe Coding开发理念：

1. **快速迭代**: 从简单可用开始，逐步优化
2. **可视化优先**: 所有报告都有HTML可视化
3. **用户体验**: Web界面简洁美观，操作流畅
4. **完整闭环**: 从数据到部署的完整工作流
5. **易于理解**: 代码注释清晰，文档完整

## 📝 开发日志

### 数据准备
- ✅ 实现自动下载和解压
- ✅ 按类别组织数据
- ✅ 生成类别映射

### 模型训练
- ✅ 使用ResNet50预训练模型
- ✅ 只微调分类头
- ✅ 实现训练进度可视化
- ✅ 自动保存最佳模型

### 错误分析
- ✅ 计算混淆矩阵
- ✅ 找出最容易混淆的类别对
- ✅ 按置信度提取错误样本
- ✅ 生成可视化报告

### Web应用
- ✅ Flask后端API
- ✅ 美观的前端界面
- ✅ SQLite数据库集成
- ✅ 实时预测功能

## 🔮 未来改进

- [ ] 支持批量预测
- [ ] 增加数据增强策略
- [ ] 尝试更大的模型（EfficientNet, Vision Transformer）
- [ ] 添加GradCAM可视化
- [ ] 支持Docker部署
- [ ] 添加用户认证
- [ ] 实现模型版本管理

## 📧 联系方式

如有问题或建议，欢迎联系。

## 📄 许可证

本项目仅供学习和研究使用。

---

**开发时间**: 2026年2月  
**框架**: PyTorch 2.0+  
**数据集**: Oxford-IIIT Pet Dataset  
**作者**: AI助手 with Vibe Coding ✨
