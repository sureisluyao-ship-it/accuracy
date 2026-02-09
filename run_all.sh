#!/bin/bash
# 一键运行完整流程的脚本

set -e  # 遇到错误立即退出

echo "=========================================="
echo "🐾 Oxford-IIIT Pet 分类项目 - 完整流程"
echo "=========================================="
echo ""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3 未安装${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python3 已安装${NC}"
python3 --version
echo ""

# 1. 安装依赖
echo "=========================================="
echo "📦 步骤 1/6: 安装依赖"
echo "=========================================="
if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

echo "激活虚拟环境并安装依赖..."
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo -e "${GREEN}✓ 依赖安装完成${NC}"
echo ""

# 2. 下载数据
echo "=========================================="
echo "📥 步骤 2/6: 下载和准备数据"
echo "=========================================="
if [ ! -d "data/train" ] || [ ! -d "data/test" ]; then
    python3 download_data.py
else
    echo -e "${YELLOW}⚠ 数据集已存在，跳过下载${NC}"
fi
echo -e "${GREEN}✓ 数据准备完成${NC}"
echo ""

# 3. 训练模型
echo "=========================================="
echo "🚀 步骤 3/6: 训练模型"
echo "=========================================="
if [ ! -f "checkpoints/best_model.pth" ]; then
    echo -e "${YELLOW}⚠ 这可能需要30-40分钟（Mac M1/M2）${NC}"
    python3 train.py
else
    echo -e "${YELLOW}⚠ 模型已存在，跳过训练${NC}"
    read -p "是否重新训练？(y/N): " retrain
    if [ "$retrain" = "y" ] || [ "$retrain" = "Y" ]; then
        python3 train.py
    fi
fi
echo -e "${GREEN}✓ 模型训练完成${NC}"
echo ""

# 4. 错误分析
echo "=========================================="
echo "🔍 步骤 4/6: 错误分析"
echo "=========================================="
python3 analyze_errors.py
echo -e "${GREEN}✓ 错误分析完成${NC}"
echo ""

# 5. 生成测试报告
echo "=========================================="
echo "📊 步骤 5/6: 生成测试报告"
echo "=========================================="
python3 generate_test_report.py
echo -e "${GREEN}✓ 测试报告生成完成${NC}"
echo ""

# 6. 询问是否启动Web应用
echo "=========================================="
echo "🌐 步骤 6/6: Web应用"
echo "=========================================="
read -p "是否启动Web应用？(Y/n): " start_web
if [ "$start_web" != "n" ] && [ "$start_web" != "N" ]; then
    echo ""
    echo -e "${GREEN}🚀 启动Web应用...${NC}"
    echo -e "${GREEN}📡 访问地址: http://localhost:5000${NC}"
    echo ""
    python3 app.py
else
    echo -e "${YELLOW}⚠ 跳过Web应用启动${NC}"
fi

echo ""
echo "=========================================="
echo "✅ 所有步骤完成！"
echo "=========================================="
echo ""
echo "📁 生成的文件："
echo "  - checkpoints/best_model.pth         (训练好的模型)"
echo "  - reports/confusion_matrix.png       (混淆矩阵)"
echo "  - reports/error_analysis.html        (错误分析报告)"
echo "  - reports/test_accuracy_report.html  (测试准确率报告)"
echo "  - database/predictions.db            (预测数据库)"
echo ""
echo "🌐 启动Web应用："
echo "  python3 app.py"
echo ""
