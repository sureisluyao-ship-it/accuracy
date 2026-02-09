#!/usr/bin/env python3
"""
生成HTML格式的测试准确率报告
"""

import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

class TestReportGenerator:
    """测试报告生成器"""
    
    def __init__(self, model_path='checkpoints/best_model.pth'):
        """初始化"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  使用设备: {self.device}")
        
        # 加载模型
        print("📥 加载模型...")
        self.model = models.resnet50()
        checkpoint = torch.load(model_path, map_location=self.device)
        
        num_ftrs = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(num_ftrs, 37)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 加载类别映射
        with open('models/class_mapping.json', 'r') as f:
            mapping = json.load(f)
            self.idx_to_class = {int(k): v for k, v in mapping['idx_to_class'].items()}
        
        print("✓ 模型加载完成")
    
    def evaluate_test_set(self):
        """在测试集上评估"""
        print("\n📊 在测试集上评估...")
        
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        test_dataset = datasets.ImageFolder('data/test', transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc="评估中"):
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                _, preds = outputs.max(1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return np.array(all_preds), np.array(all_labels)
    
    def compute_metrics(self, preds, labels):
        """计算各类指标"""
        print("\n📈 计算指标...")
        
        # 总体准确率
        accuracy = accuracy_score(labels, preds)
        
        # 每个类别的指标
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        
        # 宏平均和微平均
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )
        
        micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='micro', zero_division=0
        )
        
        # 组织每个类别的结果
        class_metrics = []
        for idx in range(37):
            class_metrics.append({
                'class_name': self.idx_to_class[idx],
                'precision': float(precision[idx]),
                'recall': float(recall[idx]),
                'f1': float(f1[idx]),
                'support': int(support[idx]),
                'accuracy': float(np.sum((labels == idx) & (preds == idx)) / np.sum(labels == idx)) if np.sum(labels == idx) > 0 else 0
            })
        
        # 按F1分数排序
        class_metrics_sorted = sorted(class_metrics, key=lambda x: x['f1'], reverse=True)
        
        return {
            'overall_accuracy': float(accuracy),
            'macro_precision': float(macro_precision),
            'macro_recall': float(macro_recall),
            'macro_f1': float(macro_f1),
            'micro_precision': float(micro_precision),
            'micro_recall': float(micro_recall),
            'micro_f1': float(micro_f1),
            'class_metrics': class_metrics,
            'class_metrics_sorted': class_metrics_sorted,
            'total_samples': len(labels),
            'correct_samples': int(np.sum(preds == labels))
        }
    
    def plot_per_class_performance(self, metrics):
        """绘制每个类别的性能图"""
        print("\n📊 绘制性能图表...")
        
        class_names = [m['class_name'] for m in metrics['class_metrics']]
        f1_scores = [m['f1'] for m in metrics['class_metrics']]
        
        plt.figure(figsize=(16, 10))
        bars = plt.barh(class_names, f1_scores, color='skyblue')
        
        # 为最好和最差的类别着色
        best_indices = np.argsort(f1_scores)[-5:]
        worst_indices = np.argsort(f1_scores)[:5]
        
        for idx in best_indices:
            bars[idx].set_color('green')
        for idx in worst_indices:
            bars[idx].set_color('red')
        
        plt.xlabel('F1 Score', fontsize=12)
        plt.ylabel('Class', fontsize=12)
        plt.title('Per-Class F1 Score (Green=Top5, Red=Bottom5)', fontsize=14, fontweight='bold')
        plt.xlim(0, 1.0)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('reports/per_class_f1.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ 性能图表已保存: reports/per_class_f1.png")
    
    def generate_html_report(self, metrics):
        """生成HTML报告"""
        print("\n📝 生成HTML报告...")
        
        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Oxford-IIIT Pet 测试报告</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}
        .container {{
            background-color: white;
            border-radius: 12px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        h1 {{
            color: #333;
            text-align: center;
            font-size: 36px;
            margin-bottom: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .subtitle {{
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 16px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            transition: transform 0.3s;
        }}
        .metric-card:hover {{
            transform: translateY(-5px);
        }}
        .metric-value {{
            font-size: 42px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .metric-label {{
            font-size: 14px;
            opacity: 0.9;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .section {{
            margin: 40px 0;
            background-color: #f8f9fa;
            padding: 25px;
            border-radius: 8px;
        }}
        .section-title {{
            font-size: 24px;
            color: #333;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            background-color: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 12px;
            letter-spacing: 1px;
        }}
        td {{
            padding: 12px 15px;
            border-bottom: 1px solid #eee;
        }}
        tr:hover {{
            background-color: #f5f7fa;
        }}
        .best-row {{
            background-color: #e8f5e9 !important;
        }}
        .worst-row {{
            background-color: #ffebee !important;
        }}
        .score {{
            font-weight: bold;
        }}
        .score-high {{
            color: #4CAF50;
        }}
        .score-medium {{
            color: #FF9800;
        }}
        .score-low {{
            color: #f44336;
        }}
        .chart-container {{
            margin: 30px 0;
            text-align: center;
        }}
        .chart-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }}
        .summary-box {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }}
        .summary-box h3 {{
            margin-top: 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🐾 Oxford-IIIT Pet 测试准确率报告</h1>
        <div class="subtitle">基于ResNet50的37类宠物品种分类模型</div>
        
        <!-- 核心指标 -->
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">总体准确率</div>
                <div class="metric-value">{metrics['overall_accuracy']:.2%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Macro F1</div>
                <div class="metric-value">{metrics['macro_f1']:.2%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">测试样本数</div>
                <div class="metric-value">{metrics['total_samples']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">正确分类</div>
                <div class="metric-value">{metrics['correct_samples']}</div>
            </div>
        </div>
        
        <!-- 汇总信息 -->
        <div class="summary-box">
            <h3>📊 性能摘要</h3>
            <p><strong>Macro Precision:</strong> {metrics['macro_precision']:.4f}</p>
            <p><strong>Macro Recall:</strong> {metrics['macro_recall']:.4f}</p>
            <p><strong>Macro F1-Score:</strong> {metrics['macro_f1']:.4f}</p>
            <p><strong>Micro Precision:</strong> {metrics['micro_precision']:.4f}</p>
            <p><strong>Micro Recall:</strong> {metrics['micro_recall']:.4f}</p>
            <p><strong>Micro F1-Score:</strong> {metrics['micro_f1']:.4f}</p>
        </div>
        
        <!-- 每个类别性能图表 -->
        <div class="section">
            <div class="section-title">📈 每类别F1分数分布</div>
            <div class="chart-container">
                <img src="per_class_f1.png" alt="Per-Class F1 Score">
            </div>
        </div>
        
        <!-- Top 10 最佳类别 -->
        <div class="section">
            <div class="section-title">🏆 Top 10 表现最佳类别</div>
            <table>
                <thead>
                    <tr>
                        <th>排名</th>
                        <th>类别名称</th>
                        <th>准确率</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1-Score</th>
                        <th>样本数</th>
                    </tr>
                </thead>
                <tbody>
"""
        
        # Top 10 最佳类别
        for idx, metric in enumerate(metrics['class_metrics_sorted'][:10], 1):
            score_class = 'score-high' if metric['f1'] >= 0.9 else 'score-medium' if metric['f1'] >= 0.7 else 'score-low'
            html_content += f"""
                    <tr class="best-row">
                        <td>{idx}</td>
                        <td><strong>{metric['class_name']}</strong></td>
                        <td class="score {score_class}">{metric['accuracy']:.2%}</td>
                        <td class="score {score_class}">{metric['precision']:.4f}</td>
                        <td class="score {score_class}">{metric['recall']:.4f}</td>
                        <td class="score {score_class}">{metric['f1']:.4f}</td>
                        <td>{metric['support']}</td>
                    </tr>
"""
        
        html_content += """
                </tbody>
            </table>
        </div>
        
        <!-- Bottom 10 最差类别 -->
        <div class="section">
            <div class="section-title">⚠️ Bottom 10 表现最差类别</div>
            <table>
                <thead>
                    <tr>
                        <th>排名</th>
                        <th>类别名称</th>
                        <th>准确率</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1-Score</th>
                        <th>样本数</th>
                    </tr>
                </thead>
                <tbody>
"""
        
        # Bottom 10 最差类别
        for idx, metric in enumerate(metrics['class_metrics_sorted'][-10:][::-1], 1):
            score_class = 'score-high' if metric['f1'] >= 0.9 else 'score-medium' if metric['f1'] >= 0.7 else 'score-low'
            html_content += f"""
                    <tr class="worst-row">
                        <td>{idx}</td>
                        <td><strong>{metric['class_name']}</strong></td>
                        <td class="score {score_class}">{metric['accuracy']:.2%}</td>
                        <td class="score {score_class}">{metric['precision']:.4f}</td>
                        <td class="score {score_class}">{metric['recall']:.4f}</td>
                        <td class="score {score_class}">{metric['f1']:.4f}</td>
                        <td>{metric['support']}</td>
                    </tr>
"""
        
        html_content += """
                </tbody>
            </table>
        </div>
        
        <!-- 所有类别详细指标 -->
        <div class="section">
            <div class="section-title">📋 所有类别详细指标</div>
            <table>
                <thead>
                    <tr>
                        <th>类别ID</th>
                        <th>类别名称</th>
                        <th>准确率</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1-Score</th>
                        <th>样本数</th>
                    </tr>
                </thead>
                <tbody>
"""
        
        # 所有类别
        for idx, metric in enumerate(metrics['class_metrics']):
            score_class = 'score-high' if metric['f1'] >= 0.9 else 'score-medium' if metric['f1'] >= 0.7 else 'score-low'
            html_content += f"""
                    <tr>
                        <td>{idx}</td>
                        <td>{metric['class_name']}</td>
                        <td class="score {score_class}">{metric['accuracy']:.2%}</td>
                        <td class="score {score_class}">{metric['precision']:.4f}</td>
                        <td class="score {score_class}">{metric['recall']:.4f}</td>
                        <td class="score {score_class}">{metric['f1']:.4f}</td>
                        <td>{metric['support']}</td>
                    </tr>
"""
        
        html_content += """
                </tbody>
            </table>
        </div>
        
        <div style="text-align: center; margin-top: 40px; color: #999; font-size: 14px;">
            <p>Generated by Oxford-IIIT Pet Classification Model</p>
            <p>ResNet50 with Fine-tuned Classification Head</p>
        </div>
    </div>
</body>
</html>
"""
        
        # 保存HTML报告
        report_path = Path('reports/test_accuracy_report.html')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"✓ HTML报告已保存: {report_path}")
        
        # 保存JSON格式
        with open('reports/test_metrics.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        
        print(f"✓ JSON指标已保存: reports/test_metrics.json")

def main():
    """主函数"""
    # 创建报告目录
    Path('reports').mkdir(exist_ok=True)
    
    # 检查模型
    if not Path('checkpoints/best_model.pth').exists():
        print("❌ 错误: 模型文件不存在！")
        print("请先运行: python train.py")
        return
    
    # 初始化报告生成器
    generator = TestReportGenerator()
    
    # 评估测试集
    preds, labels = generator.evaluate_test_set()
    
    # 计算指标
    metrics = generator.compute_metrics(preds, labels)
    
    print(f"\n✅ 总体准确率: {metrics['overall_accuracy']:.2%}")
    print(f"📊 Macro F1: {metrics['macro_f1']:.4f}")
    print(f"📊 Micro F1: {metrics['micro_f1']:.4f}")
    
    # 绘制性能图
    generator.plot_per_class_performance(metrics)
    
    # 生成HTML报告
    generator.generate_html_report(metrics)
    
    print("\n✅ 测试报告生成完成！")
    print(f"📝 HTML报告: reports/test_accuracy_report.html")
    print(f"📊 性能图表: reports/per_class_f1.png")

if __name__ == "__main__":
    main()
