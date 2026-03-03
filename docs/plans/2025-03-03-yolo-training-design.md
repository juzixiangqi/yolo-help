# YOLO自定义训练工具 - 设计文档

**日期:** 2025-03-03  
**作者:** Claude  
**状态:** 已批准

---

## 1. 项目概述

### 1.1 目标
构建一个完整的YOLOv8自定义训练工具，支持从Label Studio标注到模型训练的全流程，包括预标注功能。

### 1.2 核心功能
1. **数据转换**: Label Studio JSON → YOLO格式
2. **预标注服务**: 通过Label Studio ML Backend接口提供实时预标注
3. **模型训练**: 基于预训练权重的迁移学习
4. **简单推理**: 验证训练效果

### 1.3 技术栈
- **核心框架**: Ultralytics YOLOv8
- **ML Backend**: Flask/FastAPI (Label Studio集成)
- **CLI**: Typer (Python CLI框架)
- **数据处理**: PyYAML, Pillow, NumPy
- **日志**: Loguru

---

## 2. 架构设计

### 2.1 模块结构

```
yolo_help/
├── __init__.py
├── cli.py                    # 统一命令行入口
├── data/
│   ├── __init__.py
│   ├── converter.py          # Label Studio ↔ YOLO 格式转换
│   └── validator.py          # 数据集验证
├── training/
│   ├── __init__.py
│   ├── trainer.py            # 训练器封装
│   └── config.py             # 训练配置管理
├── ml_backend/
│   ├── __init__.py
│   ├── server.py             # Label Studio ML Backend服务
│   └── model.py              # 模型加载和推理封装
└── utils/
    ├── __init__.py
    └── logger.py             # 日志配置
```

### 2.2 数据流

**完整工作流程:**

```
用户上传图片到Label Studio
        ↓
调用ML Backend预标注API
        ↓
YOLOv8预训练模型生成预测结果
        ↓
Label Studio显示预标注供人工修正
        ↓
用户完成标注，导出JSON
        ↓
使用CLI转换数据格式
        ↓
生成YOLO数据集(data.yaml)
        ↓
训练模型(迁移学习)
        ↓
验证推理效果
```

**预标注集成流程:**

```
Label Studio → POST /predict → ML Backend Server
                                         ↓
                              加载YOLO模型推理
                                         ↓
                        返回Label Studio格式的标注JSON
```

---

## 3. 详细设计

### 3.1 数据转换模块 (data/converter.py)

**职责:** 处理Label Studio和YOLO格式之间的双向转换

**关键功能:**
- `convert_ls_to_yolo()`: Label Studio JSON → YOLO格式
- `generate_data_yaml()`: 生成YOLO训练配置文件
- `split_dataset()`: 划分训练/验证集

**Label Studio格式 → YOLO格式映射:**
- Label Studio坐标: `[x, y, width, height]` (百分比, 左上角原点)
- YOLO格式: `[class_id, x_center, y_center, width, height]` (百分比, 归一化)

### 3.2 ML Backend服务 (ml_backend/)

**职责:** 提供Label Studio ML Backend接口

**API端点:**
- `POST /setup`: 初始化模型
- `POST /predict`: 接收图片，返回预标注
- `POST /fit`: 可选的训练端点

**模型管理:**
- 使用Ultralytics YOLO加载预训练模型
- 支持热加载/模型缓存
- 可配置置信度阈值

### 3.3 训练模块 (training/)

**职责:** 封装YOLOv8训练流程

**关键功能:**
- `YOLOTrainer`: 训练器类
- 支持自定义超参数
- 自动保存最佳模型检查点
- 训练日志和可视化

### 3.4 CLI接口 (cli.py)

**命令设计:**

```bash
# 数据转换
yolo-help convert --input labels.json --output ./dataset --split 0.8

# 启动预标注服务
yolo-help ml-backend --model yolov8n.pt --port 9090

# 训练模型
yolo-help train --data ./dataset/data.yaml --epochs 100 --imgsz 640

# 简单推理验证
yolo-help predict --model best.pt --image test.jpg
```

---

## 4. 配置设计

### 4.1 训练配置 (configs/training.yaml)

```yaml
# 模型配置
model:
  base_model: yolov8n.pt
  imgsz: 640
  
# 训练参数
train:
  epochs: 100
  batch: 16
  lr0: 0.01
  patience: 50
  
# 数据增强
augmentation:
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
  degrees: 0.0
  translate: 0.1
  scale: 0.5
  flipud: 0.0
  fliplr: 0.5
```

### 4.2 ML Backend配置

```yaml
# ml_backend/config.yaml
model:
  path: yolov8n.pt
  confidence_threshold: 0.25
  
server:
  host: 0.0.0.0
  port: 9090
  debug: false
```

---

## 5. 依赖管理

**pyproject.toml 依赖:**

```toml
dependencies = [
    "ultralytics>=8.0.0",
    "flask>=2.3.0",
    "fastapi>=0.100.0",
    "uvicorn>=0.23.0",
    "typer>=0.9.0",
    "pyyaml>=6.0",
    "loguru>=0.7.0",
    "pillow>=10.0.0",
    "numpy>=1.24.0",
]
```

---

## 6. 测试策略

### 6.1 单元测试
- 数据转换测试
- 模型加载测试
- API端点测试

### 6.2 集成测试
- 完整工作流程测试
- Label Studio集成测试

---

## 7. 部署说明

### 7.1 开发环境
```bash
# 安装依赖
pip install -e ".[dev]"

# 运行测试
pytest tests/
```

### 7.2 生产部署
```bash
# 安装
pip install yolo-help

# 启动ML Backend
cd ml_backend && python server.py
```

---

## 8. 使用示例

### 8.1 完整工作流程

```bash
# 1. 启动预标注服务
yolo-help ml-backend --model yolov8n.pt

# 2. 在Label Studio中添加ML Backend
# URL: http://localhost:9090

# 3. 完成标注后，导出JSON

# 4. 转换数据格式
yolo-help convert \
  --input annotations.json \
  --output ./my_dataset \
  --split 0.8

# 5. 训练模型
yolo-help train \
  --data ./my_dataset/data.yaml \
  --epochs 100 \
  --imgsz 640

# 6. 验证效果
yolo-help predict --model runs/train/exp/weights/best.pt --image test.jpg
```

---

## 9. 风险评估

### 9.1 已知风险
- **数据格式兼容性**: Label Studio版本更新可能导致格式变化
- **模型兼容性**: 需要测试不同YOLOv8版本
- **性能**: 预标注服务需要GPU支持以达到实时性能

### 9.2 缓解措施
- 使用明确的版本依赖
- 编写兼容性测试
- 支持CPU/GPU自动切换

---

## 10. 后续优化

- [ ] 支持更多预训练模型(YOLOv8-seg, YOLOv8-pose)
- [ ] 分布式训练支持
- [ ] 模型量化导出
- [ ] Web UI界面
- [ ] 自动超参数优化

---

**设计确认日期:** 2025-03-03  
**设计版本:** 1.0
