#!/usr/bin/env python3
"""
错误分析脚本：分析模型最容易混淆的类别对和错误样本
"""

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import shutil

class ErrorAnalyzer:
    """错误分析器"""
    
    def __init__(self, model_path='checkpoints/best_model.pth'):
        """初始化分析器"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  使用设备: {self.device}")
        
        # 加载模型
        print("📥 加载模型...")
        self.model = models.resnet50()
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 修改分类头
        num_ftrs = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(num_ftrs, 37)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 加载类别映射
        with open('models/class_mapping.json', 'r') as f:
            mapping = json.load(f)
            self.class_to_idx = mapping['class_to_idx']
            self.idx_to_class = {int(k): v for k, v in mapping['idx_to_class'].items()}
        
        print(f"✓ 模型加载完成 (准确率: {checkpoint.get('test_acc', 0):.2f}%)")
        
    def prepare_test_data(self):
        """准备测试数据"""
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        test_dataset = datasets.ImageFolder('data/test', transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
        
        return test_dataset, test_loader
    
    def get_predictions(self, test_loader):
        """获取所有测试样本的预测结果"""
        print("\n🔍 获取预测结果...")
        
        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader):
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probs = F.softmax(outputs, dim=1)
                _, preds = outputs.max(1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        return np.array(all_preds), np.array(all_labels), np.array(all_probs)
    
    def compute_confusion_matrix(self, labels, preds):
        """计算混淆矩阵"""
        print("\n📊 计算混淆矩阵...")
        cm = confusion_matrix(labels, preds)
        return cm
    
    def plot_confusion_matrix(self, cm, save_path='reports/confusion_matrix.png'):
        """绘制混淆矩阵"""
        print("📈 绘制混淆矩阵...")
        
        plt.figure(figsize=(20, 18))
        sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', 
                    xticklabels=[self.idx_to_class[i] for i in range(37)],
                    yticklabels=[self.idx_to_class[i] for i in range(37)])
        plt.title('Confusion Matrix - Oxford-IIIT Pet Dataset', fontsize=16)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=90, fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ 混淆矩阵已保存: {save_path}")
    
    def find_most_confused_pairs(self, cm, top_k=5):
        """找出最容易混淆的类别对"""
        print(f"\n🔎 查找最容易混淆的{top_k}对类别...")
        
        # 获取非对角线的混淆数量
        confused_pairs = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] > 0:  # 排除对角线（正确分类）
                    confused_pairs.append({
                        'true_class': self.idx_to_class[i],
                        'pred_class': self.idx_to_class[j],
                        'true_idx': i,
                        'pred_idx': j,
                        'count': int(cm[i, j])
                    })
        
        # 按混淆数量排序
        confused_pairs.sort(key=lambda x: x['count'], reverse=True)
        top_pairs = confused_pairs[:top_k]
        
        print(f"\n🏆 Top {top_k} 最容易混淆的类别对:")
        for idx, pair in enumerate(top_pairs, 1):
            print(f"  {idx}. {pair['true_class']} → {pair['pred_class']}: {pair['count']} 次")
        
        return top_pairs
    
    def find_top_errors(self, test_dataset, preds, labels, probs, confused_pairs, top_n=5):
        """为每对混淆类别找出置信度最高的错误样本"""
        print(f"\n🖼️  查找每对类别的Top {top_n}错误样本...")
        
        error_samples = []
        
        for pair in confused_pairs:
            true_idx = pair['true_idx']
            pred_idx = pair['pred_idx']
            
            # 找出这一对的所有错误样本
            mask = (labels == true_idx) & (preds == pred_idx)
            error_indices = np.where(mask)[0]
            
            if len(error_indices) == 0:
                continue
            
            # 获取这些错误样本的置信度
            error_confs = probs[error_indices, pred_idx]
            
            # 按置信度排序
            sorted_indices = error_indices[np.argsort(error_confs)[::-1]]
            top_errors = sorted_indices[:top_n]
            
            pair_errors = []
            for idx in top_errors:
                img_path, label = test_dataset.samples[idx]
                confidence = probs[idx, pred_idx]
                
                pair_errors.append({
                    'image_path': img_path,
                    'true_class': pair['true_class'],
                    'pred_class': pair['pred_class'],
                    'confidence': float(confidence),
                    'true_idx': true_idx,
                    'pred_idx': pred_idx
                })
            
            error_samples.append({
                'pair': pair,
                'errors': pair_errors
            })
        
        return error_samples
    
    def generate_error_report(self, confused_pairs, error_samples):
        """生成HTML错误报告"""
        print("\n📝 生成HTML错误报告...")
        
        # 创建报告目录
        report_dir = Path('reports/error_images')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制错误图片到报告目录
        for pair_data in error_samples:
            pair = pair_data['pair']
            pair_name = f"{pair['true_class']}_to_{pair['pred_class']}"
            pair_dir = report_dir / pair_name
            pair_dir.mkdir(exist_ok=True)
            
            for idx, error in enumerate(pair_data['errors'], 1):
                src_path = Path(error['image_path'])
                dst_path = pair_dir / f"error_{idx}_{src_path.name}"
                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)
                error['report_image_path'] = f"error_images/{pair_name}/{dst_path.name}"
        
        # 生成HTML报告
        html_content = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Oxford-IIIT Pet 错误分析报告</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        h1 {
            color: #333;
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }
        h2 {
            color: #555;
            margin-top: 40px;
            background-color: #e8f5e9;
            padding: 15px;
            border-left: 5px solid #4CAF50;
        }
        .summary {
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        .pair-container {
            background-color: white;
            margin-bottom: 30px;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .pair-header {
            font-size: 20px;
            font-weight: bold;
            color: #d32f2f;
            margin-bottom: 15px;
            padding: 10px;
            background-color: #ffebee;
            border-left: 5px solid #d32f2f;
        }
        .error-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .error-item {
            border: 2px solid #ddd;
            border-radius: 8px;
            padding: 10px;
            background-color: #fafafa;
            transition: transform 0.2s;
        }
        .error-item:hover {
            transform: scale(1.05);
            border-color: #4CAF50;
        }
        .error-item img {
            width: 100%;
            height: 200px;
            object-fit: cover;
            border-radius: 4px;
        }
        .error-info {
            margin-top: 10px;
            font-size: 14px;
        }
        .label {
            font-weight: bold;
            color: #666;
        }
        .true-label {
            color: #4CAF50;
        }
        .pred-label {
            color: #d32f2f;
        }
        .confidence {
            color: #FF9800;
            font-weight: bold;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        .stat-box {
            background-color: #e3f2fd;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border: 2px solid #2196F3;
        }
        .stat-value {
            font-size: 28px;
            font-weight: bold;
            color: #1976D2;
        }
        .stat-label {
            color: #666;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <h1>🐾 Oxford-IIIT Pet 错误分析报告</h1>
    
    <div class="summary">
        <h2>📊 概览</h2>
        <div class="stats">
            <div class="stat-box">
                <div class="stat-value">37</div>
                <div class="stat-label">总类别数</div>
            </div>
            <div class="stat-box">
                <div class="stat-value">""" + str(len(confused_pairs)) + """</div>
                <div class="stat-label">Top混淆类别对</div>
            </div>
            <div class="stat-box">
                <div class="stat-value">""" + str(sum(p['count'] for p in confused_pairs)) + """</div>
                <div class="stat-label">总错误数</div>
            </div>
        </div>
        <p style="color: #666; margin-top: 20px;">
            <strong>说明：</strong>本报告展示了模型最容易混淆的类别对，以及每对类别中置信度最高但预测错误的样本。
            这些错误样本可以帮助我们理解模型的弱点，并指导后续的改进方向。
        </p>
    </div>
"""
        
        # 添加每对混淆类别的错误样本
        for idx, pair_data in enumerate(error_samples, 1):
            pair = pair_data['pair']
            errors = pair_data['errors']
            
            html_content += f"""
    <div class="pair-container">
        <div class="pair-header">
            #{idx} {pair['true_class']} → {pair['pred_class']} (共{pair['count']}次混淆)
        </div>
        <p style="color: #666;">
            模型将 <span class="true-label">{pair['true_class']}</span> 
            误分类为 <span class="pred-label">{pair['pred_class']}</span>，
            以下是置信度最高的{len(errors)}个错误样本：
        </p>
        <div class="error-grid">
"""
            
            for error_idx, error in enumerate(errors, 1):
                html_content += f"""
            <div class="error-item">
                <img src="{error['report_image_path']}" alt="Error {error_idx}">
                <div class="error-info">
                    <div><span class="label">真实类别:</span> <span class="true-label">{error['true_class']}</span></div>
                    <div><span class="label">预测类别:</span> <span class="pred-label">{error['pred_class']}</span></div>
                    <div><span class="label">置信度:</span> <span class="confidence">{error['confidence']:.2%}</span></div>
                </div>
            </div>
"""
            
            html_content += """
        </div>
    </div>
"""
        
        html_content += """
</body>
</html>
"""
        
        # 保存报告
        report_path = Path('reports/error_analysis.html')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"✓ 错误分析报告已保存: {report_path}")
        
        # 同时保存JSON格式
        json_data = {
            'confused_pairs': confused_pairs,
            'error_samples': [{
                'pair': pair_data['pair'],
                'errors': [{
                    'image_path': e['image_path'],
                    'true_class': e['true_class'],
                    'pred_class': e['pred_class'],
                    'confidence': e['confidence']
                } for e in pair_data['errors']]
            } for pair_data in error_samples]
        }
        
        with open('reports/error_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ JSON格式报告已保存: reports/error_analysis.json")

def main():
    """主函数"""
    # 创建报告目录
    Path('reports').mkdir(exist_ok=True)
    
    # 检查模型
    if not Path('checkpoints/best_model.pth').exists():
        print("❌ 错误: 模型文件不存在！")
        print("请先运行: python train.py")
        return
    
    # 初始化分析器
    analyzer = ErrorAnalyzer()
    
    # 准备测试数据
    test_dataset, test_loader = analyzer.prepare_test_data()
    
    # 获取预测结果
    preds, labels, probs = analyzer.get_predictions(test_loader)
    
    # 计算准确率
    accuracy = 100. * np.sum(preds == labels) / len(labels)
    print(f"\n✅ 测试集准确率: {accuracy:.2f}%")
    
    # 计算混淆矩阵
    cm = analyzer.compute_confusion_matrix(labels, preds)
    
    # 绘制混淆矩阵
    analyzer.plot_confusion_matrix(cm)
    
    # 找出最容易混淆的类别对
    confused_pairs = analyzer.find_most_confused_pairs(cm, top_k=5)
    
    # 找出top错误样本
    error_samples = analyzer.find_top_errors(
        test_dataset, preds, labels, probs, confused_pairs, top_n=5
    )
    
    # 生成错误报告
    analyzer.generate_error_report(confused_pairs, error_samples)
    
    print("\n✅ 错误分析完成！")
    print(f"📊 混淆矩阵: reports/confusion_matrix.png")
    print(f"📝 错误报告: reports/error_analysis.html")
    print(f"📁 错误图片: reports/error_images/")

if __name__ == "__main__":
    main()
