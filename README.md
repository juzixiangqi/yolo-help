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
```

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
