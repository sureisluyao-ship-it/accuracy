#!/usr/bin/env python3
"""
Oxford-IIIT Pet 模型训练脚本
只微调分类头，使用ResNet50预训练模型
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import time
from pathlib import Path
import json

class PetClassifier:
    """宠物分类器"""
    
    def __init__(self, num_classes=37, device=None):
        """初始化分类器"""
        self.num_classes = num_classes
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🖥️  使用设备: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
        elif self.device.type == 'mps':
            print(f"   Apple Silicon MPS")
        
        # 加载预训练模型
        print("📥 加载预训练ResNet50模型...")
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # 冻结所有层
        print("🔒 冻结backbone参数...")
        for param in self.model.parameters():
            param.requires_grad = False
        
        # 只训练分类头
        print("🔓 解冻分类头...")
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
        self.model = self.model.to(self.device)
        
        # 统计参数
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📊 总参数: {total_params:,}")
        print(f"📊 可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
    
    def get_data_transforms(self):
        """获取数据增强和预处理"""
        
        # 训练集数据增强
        train_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # 测试集预处理
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        return train_transform, test_transform
    
    def prepare_data(self, batch_size=32, num_workers=4):
        """准备数据加载器"""
        print("\n📂 准备数据...")
        
        train_transform, test_transform = self.get_data_transforms()
        
        # 加载数据集
        train_dataset = datasets.ImageFolder('data/train', transform=train_transform)
        test_dataset = datasets.ImageFolder('data/test', transform=test_transform)
        
        # 保存类别映射
        self.class_to_idx = train_dataset.class_to_idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        # 保存类别信息
        with open('models/class_mapping.json', 'w') as f:
            json.dump({
                'class_to_idx': self.class_to_idx,
                'idx_to_class': self.idx_to_class
            }, f, indent=2)
        
        print(f"✓ 训练集: {len(train_dataset)} 样本, {len(train_dataset.classes)} 类")
        print(f"✓ 测试集: {len(test_dataset)} 样本, {len(test_dataset.classes)} 类")
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader, criterion, optimizer, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def evaluate(self, test_loader, criterion):
        """评估模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc="Evaluating"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(test_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, test_loader, epochs=20, lr=0.001):
        """训练模型"""
        print(f"\n🚀 开始训练 (Epochs: {epochs}, LR: {lr})\n")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.fc.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3
        )
        
        best_acc = 0.0
        history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': []
        }
        
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{epochs}")
            print(f"{'='*60}")
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer, epoch)
            print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
            
            # 评估
            test_loss, test_acc = self.evaluate(test_loader, criterion)
            print(f"  测试 - Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")
            
            # 记录历史
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['test_loss'].append(test_loss)
            history['test_acc'].append(test_acc)
            
            # 学习率调度
            scheduler.step(test_acc)
            
            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_acc': test_acc,
                    'class_to_idx': self.class_to_idx
                }, 'checkpoints/best_model.pth')
                print(f"  💾 保存最佳模型 (Acc: {best_acc:.2f}%)")
            
            # 保存检查点
            if epoch % 5 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_acc': test_acc,
                }, f'checkpoints/checkpoint_epoch_{epoch}.pth')
        
        elapsed_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"✅ 训练完成！")
        print(f"⏱️  总用时: {elapsed_time/60:.2f} 分钟")
        print(f"🏆 最佳准确率: {best_acc:.2f}%")
        print(f"{'='*60}")
        
        # 保存训练历史
        with open('logs/training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        return history

def main():
    """主函数"""
    # 创建必要的目录
    Path('checkpoints').mkdir(exist_ok=True)
    Path('models').mkdir(exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    
    # 检查数据集
    if not Path('data/train').exists() or not Path('data/test').exists():
        print("❌ 错误: 数据集未准备好！")
        print("请先运行: python download_data.py")
        return
    
    # 初始化分类器
    classifier = PetClassifier(num_classes=37)
    
    # 准备数据
    train_loader, test_loader = classifier.prepare_data(batch_size=32, num_workers=4)
    
    # 训练模型
    history = classifier.train(
        train_loader, 
        test_loader, 
        epochs=20,
        lr=0.001
    )
    
    print("\n✅ 任务完成！模型已保存到 checkpoints/ 目录")

if __name__ == "__main__":
    main()
