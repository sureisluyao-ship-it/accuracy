#!/usr/bin/env python3
"""
Oxford-IIIT Pet Dataset下载和预处理脚本
数据集: 37类宠物，每类约200张图片
"""

import os
import tarfile
import urllib.request
from pathlib import Path
import shutil
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    """带进度条的下载器"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    """下载文件并显示进度"""
    with DownloadProgressBar(unit='B', unit_scale=True,
                              miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def download_oxford_pet_dataset():
    """下载Oxford-IIIT Pet数据集"""
    
    # 数据集URL
    images_url = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
    annotations_url = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"
    
    # 创建数据目录
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 下载图片
    print("📥 下载Oxford-IIIT Pet图片数据...")
    images_tar = data_dir / "images.tar.gz"
    if not images_tar.exists():
        download_url(images_url, images_tar)
    else:
        print("✓ 图片数据已存在，跳过下载")
    
    # 下载标注
    print("📥 下载Oxford-IIIT Pet标注数据...")
    annotations_tar = data_dir / "annotations.tar.gz"
    if not annotations_tar.exists():
        download_url(annotations_url, annotations_tar)
    else:
        print("✓ 标注数据已存在，跳过下载")
    
    # 解压图片
    print("📦 解压图片数据...")
    if not (data_dir / "images").exists():
        with tarfile.open(images_tar) as tar:
            tar.extractall(data_dir)
        print("✓ 图片数据解压完成")
    else:
        print("✓ 图片数据已解压")
    
    # 解压标注
    print("📦 解压标注数据...")
    if not (data_dir / "annotations").exists():
        with tarfile.open(annotations_tar) as tar:
            tar.extractall(data_dir)
        print("✓ 标注数据解压完成")
    else:
        print("✓ 标注数据已解压")
    
    print("✅ 数据集准备完成！")
    
    # 统计数据集信息
    images_dir = data_dir / "images"
    image_files = list(images_dir.glob("*.jpg"))
    print(f"📊 图片总数: {len(image_files)}")
    
    # 读取类别信息
    annotations_dir = data_dir / "annotations"
    trainval_file = annotations_dir / "trainval.txt"
    test_file = annotations_dir / "test.txt"
    
    if trainval_file.exists():
        with open(trainval_file, 'r') as f:
            trainval_samples = len(f.readlines())
        print(f"📊 训练+验证集样本数: {trainval_samples}")
    
    if test_file.exists():
        with open(test_file, 'r') as f:
            test_samples = len(f.readlines())
        print(f"📊 测试集样本数: {test_samples}")
    
    # 提取类别名称
    class_names = set()
    for img_file in image_files:
        # 文件名格式: Abyssinian_1.jpg
        # 类别名称是最后一个数字前的部分
        name = img_file.stem
        class_name = '_'.join(name.split('_')[:-1])
        class_names.add(class_name)
    
    class_names = sorted(class_names)
    print(f"📊 类别总数: {len(class_names)}")
    print(f"📋 类别列表: {', '.join(class_names[:5])}... (显示前5个)")
    
    # 保存类别列表
    class_file = data_dir / "classes.txt"
    with open(class_file, 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    print(f"✓ 类别列表已保存到: {class_file}")
    
    return class_names

def organize_dataset():
    """组织数据集为训练集和测试集"""
    data_dir = Path("data")
    annotations_dir = data_dir / "annotations"
    images_dir = data_dir / "images"
    
    # 创建训练和测试目录
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    train_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)
    
    print("📂 组织数据集结构...")
    
    # 读取训练集文件列表
    trainval_file = annotations_dir / "trainval.txt"
    test_file = annotations_dir / "test.txt"
    
    def copy_images(file_list, target_dir):
        """复制图片到目标目录"""
        with open(file_list, 'r') as f:
            for line in tqdm(f, desc=f"处理{target_dir.name}"):
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                img_name = parts[0]
                class_id = int(parts[1]) - 1  # 类别ID从1开始，转换为从0开始
                
                # 获取类别名称
                class_name = '_'.join(img_name.split('_')[:-1])
                
                # 创建类别目录
                class_dir = target_dir / class_name
                class_dir.mkdir(exist_ok=True)
                
                # 复制图片
                src_img = images_dir / f"{img_name}.jpg"
                dst_img = class_dir / f"{img_name}.jpg"
                
                if src_img.exists() and not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
    
    # 组织训练集
    if trainval_file.exists():
        copy_images(trainval_file, train_dir)
        print(f"✓ 训练集组织完成: {train_dir}")
    
    # 组织测试集
    if test_file.exists():
        copy_images(test_file, test_dir)
        print(f"✓ 测试集组织完成: {test_dir}")
    
    # 统计每个类别的样本数
    print("\n📊 数据集统计:")
    for split_name, split_dir in [("训练集", train_dir), ("测试集", test_dir)]:
        if split_dir.exists():
            class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
            total_images = sum(len(list(d.glob("*.jpg"))) for d in class_dirs)
            print(f"  {split_name}: {len(class_dirs)} 类, {total_images} 张图片")

if __name__ == "__main__":
    print("🚀 开始下载和准备Oxford-IIIT Pet数据集\n")
    
    # 下载数据集
    class_names = download_oxford_pet_dataset()
    
    print("\n" + "="*60)
    
    # 组织数据集
    organize_dataset()
    
    print("\n" + "="*60)
    print("✅ 所有数据准备工作完成！")
    print("📁 数据目录结构:")
    print("  data/")
    print("    ├── images/          # 原始图片")
    print("    ├── annotations/     # 标注文件")
    print("    ├── train/           # 训练集(按类别组织)")
    print("    ├── test/            # 测试集(按类别组织)")
    print("    └── classes.txt      # 类别列表")
