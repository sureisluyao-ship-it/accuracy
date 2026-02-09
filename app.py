#!/usr/bin/env python3
"""
Flask Web应用 - 宠物图片分类
用户可以上传宠物图片，得到分类结果，并存储到数据库
"""

import os
import sqlite3
import json
from datetime import datetime
from pathlib import Path
import uuid

import torch
from torchvision import transforms, models
from PIL import Image
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# 初始化Flask应用
app = Flask(__name__, template_folder='web/templates', static_folder='web/static')
CORS(app)

# 配置
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['DATABASE'] = 'database/predictions.db'
app.config['MODEL_PATH'] = 'checkpoints/best_model.pth'

# 允许的文件类型
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# 确保必要的目录存在
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path('database').mkdir(exist_ok=True)

# 全局变量：模型和转换
model = None
device = None
class_mapping = None
transform = None

def init_database():
    """初始化数据库"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # 创建预测记录表
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            upload_time TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            top3_predictions TEXT NOT NULL,
            image_path TEXT NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✓ 数据库初始化完成")

def load_model():
    """加载模型"""
    global model, device, class_mapping, transform
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  使用设备: {device}")
    
    # 加载模型
    print("📥 加载模型...")
    model = models.resnet50()
    checkpoint = torch.load(app.config['MODEL_PATH'], map_location=device)
    
    # 修改分类头
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, 37)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 加载类别映射
    with open('models/class_mapping.json', 'r') as f:
        mapping = json.load(f)
        class_mapping = {int(k): v for k, v in mapping['idx_to_class'].items()}
    
    # 定义图像转换
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    print("✓ 模型加载完成")

def allowed_file(filename):
    """检查文件类型是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    """预测图片类别"""
    # 加载并预处理图片
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # 预测
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # 获取top3预测
        top3_prob, top3_idx = torch.topk(probabilities, 3)
        top3_prob = top3_prob[0].cpu().numpy()
        top3_idx = top3_idx[0].cpu().numpy()
        
        # 最佳预测
        best_idx = top3_idx[0]
        best_class = class_mapping[best_idx]
        best_conf = float(top3_prob[0])
        
        # Top3预测
        top3_predictions = [
            {
                'class': class_mapping[idx],
                'confidence': float(prob)
            }
            for idx, prob in zip(top3_idx, top3_prob)
        ]
    
    return best_class, best_conf, top3_predictions

def save_to_database(filename, predicted_class, confidence, top3_predictions, image_path):
    """保存预测结果到数据库"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    prediction_id = str(uuid.uuid4())
    upload_time = datetime.now().isoformat()
    top3_json = json.dumps(top3_predictions)
    
    c.execute('''
        INSERT INTO predictions (id, filename, upload_time, predicted_class, confidence, top3_predictions, image_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (prediction_id, filename, upload_time, predicted_class, confidence, top3_json, image_path))
    
    conn.commit()
    conn.close()
    
    return prediction_id

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """预测API"""
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'}), 400
        
        file = request.files['file']
        
        # 检查文件名
        if file.filename == '':
            return jsonify({'error': '文件名为空'}), 400
        
        # 检查文件类型
        if not allowed_file(file.filename):
            return jsonify({'error': f'不支持的文件类型。支持的类型: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
        
        # 生成唯一文件名
        file_ext = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4()}.{file_ext}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # 保存文件
        file.save(file_path)
        print(f"📸 收到图片: {file.filename} -> {unique_filename}")
        
        # 预测
        predicted_class, confidence, top3_predictions = predict_image(file_path)
        print(f"🎯 预测结果: {predicted_class} (置信度: {confidence:.2%})")
        
        # 保存到数据库
        prediction_id = save_to_database(
            file.filename,
            predicted_class,
            confidence,
            top3_predictions,
            file_path
        )
        print(f"💾 已保存到数据库: {prediction_id}")
        
        # 返回结果
        return jsonify({
            'success': True,
            'prediction_id': prediction_id,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top3_predictions': top3_predictions,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """获取预测历史"""
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # 获取最近50条记录
        c.execute('''
            SELECT id, filename, upload_time, predicted_class, confidence, top3_predictions
            FROM predictions
            ORDER BY upload_time DESC
            LIMIT 50
        ''')
        
        records = []
        for row in c.fetchall():
            records.append({
                'id': row[0],
                'filename': row[1],
                'upload_time': row[2],
                'predicted_class': row[3],
                'confidence': row[4],
                'top3_predictions': json.loads(row[5])
            })
        
        conn.close()
        
        return jsonify({
            'success': True,
            'records': records,
            'total': len(records)
        })
    
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """获取统计信息"""
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # 总预测数
        c.execute('SELECT COUNT(*) FROM predictions')
        total_predictions = c.fetchone()[0]
        
        # 按类别统计
        c.execute('''
            SELECT predicted_class, COUNT(*) as count
            FROM predictions
            GROUP BY predicted_class
            ORDER BY count DESC
            LIMIT 10
        ''')
        
        top_classes = [{'class': row[0], 'count': row[1]} for row in c.fetchall()]
        
        # 平均置信度
        c.execute('SELECT AVG(confidence) FROM predictions')
        avg_confidence = c.fetchone()[0] or 0
        
        conn.close()
        
        return jsonify({
            'success': True,
            'total_predictions': total_predictions,
            'top_classes': top_classes,
            'average_confidence': avg_confidence
        })
    
    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device)
    })

if __name__ == '__main__':
    print("="*60)
    print("🚀 启动宠物分类Web应用")
    print("="*60)
    
    # 检查模型文件
    if not Path(app.config['MODEL_PATH']).exists():
        print("❌ 错误: 模型文件不存在！")
        print("请先运行: python train.py")
        exit(1)
    
    # 初始化数据库
    init_database()
    
    # 加载模型
    load_model()
    
    print("\n" + "="*60)
    print("✅ 应用启动成功！")
    print("📡 访问地址: http://localhost:5000")
    print("="*60 + "\n")
    
    # 启动Flask应用
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
