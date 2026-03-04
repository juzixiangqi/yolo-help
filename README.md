# YOLO-Help

YOLO自定义训练工具，支持Label Studio预标注和数据转换

## 功能特性

- **数据转换**: Label Studio JSON → YOLO格式
- **预标注服务**: 通过Label Studio ML Backend提供实时预标注
- **模型训练**: 基于预训练权重的迁移学习
- **简单推理**: 验证训练效果

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd yolo-help

# 安装依赖
uv add --editable ".[dev]"

# 安装前端依赖
cd frontend && npm install && cd ..
```

## 使用方式

本项目提供两种使用方式：命令行（CLI）和可视化Web界面。

### 方式一：可视化Web界面（推荐）

启动前后端服务：

```bash
# 终端1 - 启动后端API服务
uv run python backend/main.py

# 终端2 - 启动前端界面
cd frontend && npm run dev
```

访问 http://localhost:5173 打开Web界面。

**功能模块：**
- **仪表盘**：系统概览和快捷入口
- **数据集**：上传Label Studio JSON → 转换为YOLO格式
- **训练**：配置参数 → 启动训练 → 实时监控指标和曲线
- **推理**：上传图片 → 检测目标 → 查看结果并下载

### 方式二：命令行（CLI）

## 快速开始

### 1. 启动预标注服务

```bash
yolo-help ml-backend --model yolov8n.pt --port 9090
```

在Label Studio中添加ML Backend:
- URL: `http://localhost:9090`
- 类型: `Custom`

### 2. 转换数据格式

```bash
yolo-help convert --input annotations.json --output ./dataset
```

### 3. 训练模型

```bash
yolo-help train --data ./dataset/data.yaml --epochs 100
```

### 4. 推理验证

```bash
yolo-help predict --model runs/train/exp/weights/best.pt --image test.jpg
```

## 完整工作流程

### Web界面工作流程

```bash
# 1. 启动服务
uv run python backend/main.py              # 终端1: 启动后端
cd frontend && npm run dev                  # 终端2: 启动前端

# 2. 访问 http://localhost:5173

# 3. 数据集页面 → 上传Label Studio JSON → 转换为YOLO格式

# 4. 训练页面 → 选择模型和数据集 → 配置参数 → 开始训练
#    - 实时监控训练进度、损失曲线、mAP指标
#    - 支持随时停止训练

# 5. 推理页面 → 选择训练好的模型 → 上传图片 → 查看检测结果
```

### CLI工作流程

```bash
# 1. 启动预标注服务（在Label Studio中配置）
yolo-help ml-backend --model yolov8n.pt

# 2. 在Label Studio中完成标注，导出JSON

# 3. 转换数据
yolo-help convert --input annotations.json --output ./my_dataset

# 4. 验证数据集
yolo-help validate ./my_dataset

# 5. 训练模型
yolo-help train --data ./my_dataset/data.yaml --epochs 100 --batch 16

# 6. 验证效果
yolo-help predict --model runs/train/exp/weights/best.pt --image test.jpg
```

## Web界面功能

- **仪表盘**: 系统状态概览、快捷操作入口
- **数据集管理**: 上传Label Studio JSON、自动解析统计、一键转换为YOLO格式
- **训练控制台**: 
  - 支持从 config.yaml 配置的模型字典中选择模型
  - 实时显示训练进度、损失曲线（可切换损失/mAP视图）
  - 实时更新指标卡片（mAP50、mAP50-95、Box Loss、CLS Loss）
  - WebSocket实时通信
  - 支持停止训练
- **推理测试**: 支持选择预训练模型或训练好的模型、调整置信度、查看检测结果、下载结果图片

## CLI命令

### convert - 数据转换

```bash
yolo-help convert [OPTIONS] INPUT

选项:
  -o, --output TEXT    输出目录  [默认: ./dataset]
  -s, --split FLOAT    训练集比例  [默认: 0.8]
  --validate / --no-validate  转换后验证  [默认: True]
```

### ml-backend - 预标注服务

```bash
yolo-help ml-backend [OPTIONS]

选项:
  -m, --model TEXT     模型路径  [默认: yolov8n.pt]
  -h, --host TEXT      主机地址  [默认: 0.0.0.0]
  -p, --port INTEGER   端口号  [默认: 9090]
  -c, --conf FLOAT     置信度阈值  [默认: 0.25]
  --debug              调试模式
```

### train - 训练模型

```bash
yolo-help train [OPTIONS] DATA

选项:
  -c, --config TEXT    训练配置文件
  -m, --model TEXT     基础模型  [默认: yolov8n.pt]
  -e, --epochs INTEGER 训练轮数  [默认: 100]
  -b, --batch INTEGER  批次大小  [默认: 16]
  -i, --imgsz INTEGER  图片尺寸  [默认: 640]
  -w, --workers INTEGER 数据加载线程数  [默认: 8]
  -p, --patience INTEGER 早停耐心值  [默认: 50]
  -d, --device TEXT    设备(cpu/cuda/mps)
  --project TEXT       输出项目目录  [默认: runs/train]
  -n, --name TEXT      实验名称  [默认: exp]
```

### predict - 推理预测

```bash
yolo-help predict [OPTIONS] MODEL SOURCE

选项:
  -c, --conf FLOAT     置信度阈值  [默认: 0.25]
  --save / --no-save   保存结果  [默认: True]
  -s, --show           显示结果
```

### validate - 验证数据集

```bash
yolo-help validate DATASET
```

## 项目结构

### 后端 (backend/)

```
backend/
├── api/                    # API路由
│   ├── config.py          # 配置管理API
│   ├── dataset.py         # 数据集API
│   ├── training.py        # 训练任务API + WebSocket
│   └── inference.py       # 推理API
├── services/              # 业务逻辑服务
│   ├── config_manager.py  # 配置管理（支持热更新）
│   ├── dataset_manager.py # 数据集管理
│   └── training_manager.py # 训练任务管理
├── websocket/             # WebSocket处理
└── main.py               # FastAPI入口
```

### 前端 (frontend/)

```
frontend/
├── src/
│   ├── api/              # API调用封装
│   │   ├── config.ts
│   │   ├── dataset.ts
│   │   ├── training.ts
│   │   └── inference.ts
│   ├── views/            # 页面组件
│   │   ├── DashboardView.vue
│   │   ├── DatasetView.vue
│   │   ├── TrainingView.vue
│   │   └── InferenceView.vue
│   ├── layouts/          # 布局组件
│   │   └── MainLayout.vue
│   ├── router/           # 路由配置
│   ├── utils/            # 工具函数
│   └── main.ts          # 入口文件
```

### CLI模块 (yolo_help/)

```
yolo_help/
├── data/           # 数据处理模块
│   ├── converter.py      # Label Studio → YOLO 转换
│   └── validator.py      # 数据集验证
├── training/       # 训练模块
│   ├── trainer.py        # 训练器
│   └── config.py         # 配置管理
├── ml_backend/     # ML Backend服务
│   ├── server.py         # Flask服务
│   └── model.py          # 模型封装
├── utils/          # 工具模块
│   └── logger.py         # 日志配置
└── cli.py          # CLI入口
```

## 配置示例

### 模型配置 (config.yaml)

在 `config.yaml` 中配置可用的模型列表，第一个模型将作为默认选项：

```yaml
models:
  - name: "YOLOv8n (Nano)"
    path: "models/yolov8n.pt"
  - name: "YOLOv8s (Small)"
    path: "models/yolov8s.pt"
  - name: "YOLOv8m (Medium)"
    path: "models/yolov8m.pt"
  - name: "YOLOv8l (Large)"
    path: "models/yolov8l.pt"
  - name: "YOLOv8x (XLarge)"
    path: "models/yolov8x.pt"

training_defaults:
  epochs: 100
  batch_size: 16
  img_size: 640
  patience: 50

inference_defaults:
  conf_threshold: 0.25

system:
  config_reload_interval: 5  # 配置文件热更新检测间隔（秒）
  max_log_entries: 1000
  api_port: 8000
  frontend_port: 5173
```

### 训练配置 (configs/training.yaml)

```yaml
model:
  base_model: yolov8n.pt
  imgsz: 640

train:
  epochs: 100
  batch: 16
  workers: 8
  patience: 50

output:
  project: runs/train
  name: exp
```

## 开发

```bash
# 运行测试
pytest tests/ -v

# 代码格式化
black yolo_help/ tests/
ruff check yolo_help/ tests/

# 类型检查
mypy yolo_help/
```

## 许可证

MIT License
