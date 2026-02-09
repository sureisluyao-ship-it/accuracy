# 📖 使用指南

## 快速开始

### 方法1: 使用一键运行脚本（推荐）

```bash
cd "/Users/xuanqing/workspace/xq-test/第二部分"
./run_all.sh
```

这个脚本会自动完成所有步骤：
1. 安装依赖
2. 下载数据集
3. 训练模型
4. 生成错误分析报告
5. 生成测试准确率报告
6. 启动Web应用

### 方法2: 手动逐步执行

#### 步骤 1: 安装依赖

```bash
# 创建虚拟环境（可选但推荐）
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

#### 步骤 2: 下载数据

```bash
python3 download_data.py
```

**输出**:
- `data/images/` - 原始图片
- `data/train/` - 训练集（按类别组织）
- `data/test/` - 测试集（按类别组织）
- `data/classes.txt` - 37个类别列表

#### 步骤 3: 训练模型

```bash
python3 train.py
```

**输出**:
- `checkpoints/best_model.pth` - 最佳模型
- `models/class_mapping.json` - 类别映射
- `logs/training_history.json` - 训练历史

**预计时间**: 30-40分钟（Mac M1/M2）

#### 步骤 4: 错误分析

```bash
python3 analyze_errors.py
```

**输出**:
- `reports/confusion_matrix.png` - 混淆矩阵图
- `reports/error_analysis.html` - 错误分析报告
- `reports/error_analysis.json` - JSON格式数据
- `reports/error_images/` - 错误样本图片

**报告内容**:
- 最容易混淆的5对类别
- 每对类别的混淆次数
- 置信度最高的错误样本（Top 5）

#### 步骤 5: 生成测试报告

```bash
python3 generate_test_report.py
```

**输出**:
- `reports/test_accuracy_report.html` - 测试准确率报告
- `reports/per_class_f1.png` - 每类别F1分数图
- `reports/test_metrics.json` - JSON格式指标

**报告内容**:
- 总体准确率
- 每个类别的Precision、Recall、F1
- Top 10 最佳类别
- Bottom 10 最差类别

#### 步骤 6: 启动Web应用

```bash
python3 app.py
```

访问: http://localhost:5000

## Web应用功能

### 1. 上传图片

- 点击上传区域或拖拽图片
- 支持格式: JPG, PNG, GIF, WEBP
- 最大大小: 16MB

### 2. 查看预测结果

- 预测类别
- 置信度
- Top 3 预测结果

### 3. 历史记录

- 查看所有历史预测
- 按时间倒序排列
- 显示文件名、类别、置信度

### 4. 统计信息

- 总预测次数
- 平均置信度
- 最常见品种

## API使用

### 预测API

```bash
curl -X POST -F "file=@pet.jpg" http://localhost:5000/api/predict
```

**响应**:
```json
{
  "success": true,
  "prediction_id": "uuid",
  "predicted_class": "British_Shorthair",
  "confidence": 0.95,
  "top3_predictions": [
    {"class": "British_Shorthair", "confidence": 0.95},
    {"class": "Russian_Blue", "confidence": 0.03},
    {"class": "American_Shorthair", "confidence": 0.01}
  ],
  "timestamp": "2026-02-03T..."
}
```

### 历史记录API

```bash
curl http://localhost:5000/api/history
```

### 统计信息API

```bash
curl http://localhost:5000/api/stats
```

## 查看报告

### 错误分析报告

```bash
open reports/error_analysis.html  # macOS
# 或在浏览器中打开该文件
```

### 测试准确率报告

```bash
open reports/test_accuracy_report.html  # macOS
# 或在浏览器中打开该文件
```

## 数据库

SQLite数据库位于: `database/predictions.db`

查看数据:
```bash
sqlite3 database/predictions.db "SELECT * FROM predictions LIMIT 10;"
```

## 日志

- 训练日志: `logs/training_history.json`
- Web应用日志: 终端输出

## 故障排除

### 问题: 下载数据集失败

```bash
# 检查网络连接
# 或手动下载:
# https://www.robots.ox.ac.uk/~vgg/data/pets/
```

### 问题: 训练时内存不足

编辑 `train.py`, 减小 batch_size:
```python
train_loader, test_loader = classifier.prepare_data(batch_size=16)  # 原来是32
```

### 问题: Web应用启动失败

```bash
# 检查模型是否存在
ls checkpoints/best_model.pth

# 检查端口是否占用
lsof -i :5000
```

## 性能优化

### 使用GPU (如果可用)

脚本会自动检测并使用可用的加速器:
- NVIDIA GPU (CUDA)
- Apple Silicon (MPS)
- CPU (后备选项)

### 加速训练

- 增大 batch_size (如果内存允许)
- 减少 epochs
- 使用更小的模型 (如ResNet18)

## 录屏演示要点

录制时应包括:

1. **完整流程**
   - 运行 `./run_all.sh`
   - 显示每个步骤的输出

2. **Web应用**
   - 启动应用
   - 上传多张不同宠物图片
   - 查看预测结果
   - 展示历史记录
   - 查看统计信息

3. **后端日志**
   - 显示终端日志输出
   - 预测请求的处理过程
   - 数据库保存操作

4. **报告展示**
   - 打开错误分析报告
   - 展示混淆类别对
   - 查看错误样本
   - 打开测试准确率报告

## 项目结构

```
第二部分/
├── download_data.py          # 数据下载
├── train.py                  # 模型训练
├── analyze_errors.py         # 错误分析
├── generate_test_report.py   # 测试报告
├── app.py                    # Web应用
├── run_all.sh               # 一键运行
├── requirements.txt         # 依赖
├── README.md                # 项目文档
├── USAGE_GUIDE.md          # 本使用指南
└── .gitignore              # Git忽略

生成的文件/
├── data/                   # 数据集
├── checkpoints/            # 模型
├── reports/               # 报告
├── database/              # 数据库
├── logs/                  # 日志
└── uploads/               # 上传的图片
```

## 下一步

1. 完成所有训练和测试
2. 查看生成的报告
3. 体验Web应用
4. 录制演示视频

## 联系支持

如遇到问题，请查看README.md的"常见问题"部分。
