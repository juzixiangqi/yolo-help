# YOLO训练可视化平台 - 设计方案

## 1. 概述

为YOLO-Help项目构建Web前端，提供可视化的训练流程监控和简化的图形化操作界面。

## 2. 设计目标

- **可视化训练流程**: 实时展示训练进度、损失曲线、关键指标
- **简化操作**: 通过表单替代命令行参数，降低使用门槛
- **可配置模型**: 通过配置文件管理模型选项

## 3. 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| 前端 | Vue3 + TypeScript + Vite | Vue 3.4+ |
| UI库 | Element Plus | 2.5+ |
| 状态管理 | Pinia | 2.1+ |
| 图表 | ECharts | 5.4+ |
| 后端 | FastAPI | 0.100+ |
| 实时通信 | WebSocket | FastAPI原生 |
| API文档 | Swagger UI | 自动生成 |

## 4. 项目结构

```
yolo-help/
├── backend/                    # 后端API服务
│   ├── main.py                # FastAPI入口
│   ├── api/                   # API路由
│   │   ├── dataset.py
│   │   ├── training.py
│   │   ├── inference.py
│   │   └── config.py
│   ├── services/              # 业务逻辑
│   │   ├── trainer.py
│   │   ├── converter.py
│   │   └── model_manager.py
│   └── websocket/             # WebSocket处理
│       └── training_ws.py
├── frontend/                   # Vue3前端
│   ├── src/
│   │   ├── views/             # 页面组件
│   │   │   ├── Dashboard.vue
│   │   │   ├── Dataset.vue
│   │   │   ├── Training.vue
│   │   │   ├── Inference.vue
│   │   │   └── Settings.vue
│   │   ├── components/        # 可复用组件
│   │   │   ├── TrainProgress.vue
│   │   │   ├── MetricCards.vue
│   │   │   ├── LossChart.vue
│   │   │   └── DatasetUploader.vue
│   │   ├── api/               # API调用
│   │   │   ├── dataset.ts
│   │   │   ├── training.ts
│   │   │   └── inference.ts
│   │   ├── stores/            # Pinia状态管理
│   │   │   └── training.ts
│   │   └── utils/             # 工具函数
│   │       └── websocket.ts
│   ├── package.json
│   └── vite.config.ts
├── config.yaml                # 模型配置（新增）
└── pyproject.toml
```

## 5. 配置文件设计

### 5.1 config.yaml - 模型字典配置

```yaml
# YOLO训练平台配置
models:
  # 名称: 本地文件路径（相对于项目根目录或绝对路径）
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
  - name: "自定义模型"
    path: "custom_models/my_model.pt"

# 训练默认参数
training_defaults:
  epochs: 100
  batch_size: 16
  img_size: 640
  patience: 50
  
# 推理默认参数
inference_defaults:
  conf_threshold: 0.25
  
# 系统配置
system:
  # 配置文件变更检测间隔（秒）
  config_reload_interval: 5
  # 训练日志保留数量
  max_log_entries: 1000
```

### 5.2 配置说明

- **第一个模型自动作为默认选中项**
- **配置变更自动检测**: 后端每5秒检查文件修改时间，变更后通过API通知前端
- **本地文件路径**: 支持相对路径（基于项目根目录）或绝对路径
- **动态加载**: 前端启动时从 `/api/config/models` 获取模型列表

## 6. API设计

### 6.1 REST API

```
# 配置相关
GET  /api/config/models           - 获取模型列表（含默认标记）
POST /api/config/reload           - 手动重新加载配置

# 数据集相关
GET  /api/datasets                - 获取数据集列表
POST /api/datasets/upload         - 上传数据集文件（multipart/form-data）
POST /api/datasets/convert        - 转换Label Studio数据
     Body: {input_path: str, output_path: str, split: float}
GET  /api/datasets/{id}/status    - 获取数据集状态

# 训练相关
GET  /api/training/status         - 获取当前训练状态
POST /api/training/start          - 开始训练
     Body: {model: str, data_path: str, epochs: int, batch: int, ...}
POST /api/training/stop           - 停止训练
POST /api/training/pause          - 暂停训练（可选）
GET  /api/training/history        - 获取训练历史（最近N条）

# 推理相关
POST /api/inference/predict       - 单图推理
     Body: {model: str, image: file, conf: float}
POST /api/inference/batch         - 批量推理
     Body: {model: str, images: files[], conf: float}
```

### 6.2 WebSocket API

```
WS /ws/training/{task_id}

# 服务器 → 客户端 消息格式
{
  "type": "progress",
  "data": {
    "epoch": 25,
    "total_epochs": 100,
    "progress_percent": 25.0,
    "metrics": {
      "box_loss": 1.234,
      "cls_loss": 0.567,
      "dfl_loss": 0.890,
      "mAP50": 0.823,
      "mAP50-95": 0.654
    },
    "eta_seconds": 3600,
    "status": "running"  // running, paused, completed, failed
  }
}

# 服务器 → 客户端 日志消息
{
  "type": "log",
  "data": {
    "level": "info",  // info, warning, error, success
    "message": "Epoch 25/100 completed",
    "timestamp": "2024-03-04T10:30:00Z"
  }
}
```

## 7. 页面设计

### 7.1 仪表盘 (Dashboard)

**布局:**
```
┌─────────────────────────────────────────────────────────────┐
│  YOLO-Help  │ 仪表盘 │ 数据集 │ 训练 │ 推理测试 │ 设置        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  欢迎使用YOLO训练平台                                        │
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │  📊         │  │  🔄         │  │  🚀         │         │
│  │  数据集管理  │  │  数据转换   │  │  开始训练   │         │
│  │  [进入]     │  │  [转换]     │  │  [训练]     │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
│                                                             │
│  系统状态                                                   │
│  ┌────────────────────────────────────────────────────┐   │
│  │  CUDA可用: ✓  |  已配置模型: 6个  |  版本: v0.1.0   │   │
│  └────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

**功能:**
- 快速导航到各功能页面
- 系统状态概览
- 快捷操作卡片

### 7.2 数据集管理 (Dataset)

**布局:**
```
┌─────────────────────────────────────────────────────────────┐
│  数据集管理                              [+ 上传数据集]      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  拖拽Label Studio JSON文件到这里，或点击上传          │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│  数据集列表                                                  │
│  ┌───────────────────────────────────────────────────────┐ │
│  │ 名称          │ 图片数 │ 类别数 │ 状态    │ 操作      │ │
│  │ my_dataset    │ 1,234  │ 5      │ ✓ 就绪 │ [转换]    │ │
│  │ new_data      │ 567    │ 3      │ ⏳ 待转 │ [转换]    │ │
│  └───────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

**功能:**
- 拖拽上传Label Studio JSON
- 显示数据集统计信息
- 一键转换为YOLO格式
- 转换进度和结果提示

### 7.3 训练控制台 (Training)

**布局:**
```
┌─────────────────────────────────────────────────────────────┐
│  训练控制台                                                  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  训练配置                                                    │
│  ┌────────────────────────────────────────────────────┐   │
│  │ 模型选择: [YOLOv8n (Nano) ▼]  ← 从config.yaml加载   │   │
│  │ 数据集:   [选择数据集 ▼]                             │   │
│  │ Epochs:  [========●====] 100                        │   │
│  │ Batch:   [====●========] 16                         │   │
│  │ 图片尺寸: [640 ▼]                                    │   │
│  │ 设备:     [自动检测 ▼]                               │   │
│  │                                                    │   │
│  │         [开始训练]  [高级设置]                       │   │
│  └────────────────────────────────────────────────────┘   │
│                                                             │
│  训练监控                                                    │
│  ┌──────────────────┐ ┌──────────────────┐                │
│  │ mAP50     0.823  │ │ Epoch      25/100│                │
│  │ mAP50-95  0.654  │ │ 剩余时间   1h    │                │
│  │ Box Loss  1.234  │ │ 状态      🟢 运行│                │
│  │ CLS Loss  0.567  │ │ [停止]  [暂停]   │                │
│  └──────────────────┘ └──────────────────┘                │
│                                                             │
│  损失曲线                                                    │
│  ┌────────────────────────────────────────────────────┐   │
│  │  [mAP] [Loss] [Precision] [Recall]  ← 切换指标      │   │
│  │                                                    │   │
│  │                    📈                              │   │
│  │                  曲线图                            │   │
│  │                                                    │   │
│  └────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

**功能:**
- 模型下拉框（从config.yaml动态加载）
- 表单配置训练参数
- 实时指标卡片（mAP50、mAP50-95、Loss、Epoch）
- 进度条 + 预计剩余时间
- 动态损失曲线图（可切换指标）
- 停止/暂停控制按钮

### 7.4 推理测试 (Inference)

**布局:**
```
┌─────────────────────────────────────────────────────────────┐
│  推理测试                                                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  推理配置                                                    │
│  ┌────────────────────────────────────────────────────┐   │
│  │ 模型:   [选择训练好的模型 ▼]                        │   │
│  │ 置信度: [====●====] 0.25                          │   │
│  └────────────────────────────────────────────────────┘   │
│                                                             │
│  上传测试图片                                                │
│  ┌────────────────────────────────────────────────────┐   │
│  │           拖拽图片或点击上传                        │   │
│  └────────────────────────────────────────────────────┘   │
│                                                             │
│  检测结果                                                    │
│  ┌────────────────────────────────────────────────────┐   │
│  │  ┌──────────────┐  ┌──────────────────────────┐   │   │
│  │  │              │  │ 检测结果:                │   │   │
│  │  │   带框图片    │  │  - person: 0.95         │   │   │
│  │  │              │  │  - car: 0.87            │   │   │
│  │  │              │  │  - dog: 0.76            │   │   │
│  │  └──────────────┘  │                         │   │   │
│  │                    │ [下载结果] [重新检测]    │   │   │
│  │                    └──────────────────────────┘   │   │
│  └────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

**功能:**
- 选择训练好的模型（自动扫描runs/train目录）
- 图片上传
- 显示检测结果（带框选的图片）
- 检测类别和置信度列表
- 下载结果图片

## 8. 关键组件设计

### 8.1 ModelSelect 组件

```vue
<!-- 模型选择下拉框 -->
<template>
  <el-select v-model="selectedModel" placeholder="选择模型">
    <el-option
      v-for="model in models"
      :key="model.path"
      :label="model.name"
      :value="model.path"
    />
  </el-select>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getModels } from '@/api/config'

const models = ref([])
const selectedModel = ref('')

onMounted(async () => {
  const response = await getModels()
  models.value = response.models
  // 第一个为默认
  if (models.value.length > 0) {
    selectedModel.value = models.value[0].path
  }
})
</script>
```

### 8.2 LossChart 组件

```vue
<!-- 损失曲线图 -->
<template>
  <div class="loss-chart">
    <el-radio-group v-model="currentMetric">
      <el-radio-button label="mAP">mAP</el-radio-button>
      <el-radio-button label="loss">Loss</el-radio-button>
      <el-radio-button label="precision">Precision</el-radio-button>
      <el-radio-button label="recall">Recall</el-radio-button>
    </el-radio-group>
    <v-chart class="chart" :option="chartOption" autoresize />
  </div>
</template>
```

### 8.3 TrainProgress 组件

```vue
<!-- 训练进度组件 -->
<template>
  <div class="train-progress">
    <el-progress 
      :percentage="progress" 
      :status="status"
      :format="format"
    />
    <div class="eta">预计剩余: {{ formatTime(eta) }}</div>
  </div>
</template>
```

## 9. 数据流设计

### 9.1 训练流程

```
用户点击[开始训练]
    ↓
前端: POST /api/training/start
    ↓
后端: 启动训练任务（子进程）
    ↓
后端: 创建WebSocket连接
    ↓
前端: 连接 WS /ws/training/{task_id}
    ↓
后端: 实时推送训练进度
    ↓
前端: 更新UI（进度条、指标卡片、曲线图）
    ↓
训练完成
    ↓
后端: 发送 completion 消息
    ↓
前端: 显示完成提示，更新模型列表
```

### 9.2 配置更新流程

```
用户修改 config.yaml
    ↓
后端: 定时检测文件修改时间
    ↓
后端: 检测到变更，重新加载配置
    ↓
后端: 发送配置更新事件
    ↓
前端: 重新获取模型列表
    ↓
前端: 更新ModelSelect组件选项
```

## 10. 错误处理

### 10.1 常见错误场景

| 场景 | 处理方式 |
|------|----------|
| 模型文件不存在 | 下拉框标记为不可用，显示提示 |
| CUDA不可用 | 自动回退CPU，显示警告通知 |
| 训练中断 | WebSocket发送error消息，前端显示错误详情 |
| 数据集格式错误 | 转换API返回400，显示具体错误信息 |

### 10.2 错误提示组件

使用 Element Plus 的 `ElNotification` 显示错误信息：

```typescript
ElNotification({
  title: '训练失败',
  message: error.message,
  type: 'error',
  duration: 5000
})
```

## 11. 开发计划

### 阶段1: 基础架构 (Day 1-2)
- [ ] 创建后端FastAPI项目结构
- [ ] 创建前端Vue3项目结构
- [ ] 配置CORS和API路由
- [ ] 实现config.yaml读取和API

### 阶段2: 核心功能 (Day 3-5)
- [ ] 数据集上传和转换API
- [ ] 训练任务管理（启动/停止）
- [ ] WebSocket实时通信
- [ ] 前端Dashboard和Dataset页面

### 阶段3: 训练监控 (Day 6-7)
- [ ] 训练进度组件
- [ ] 损失曲线图表
- [ ] 指标卡片组件
- [ ] Training页面完成

### 阶段4: 推理功能 (Day 8)
- [ ] 推理API
- [ ] Inference页面
- [ ] 结果展示组件

### 阶段5: 优化完善 (Day 9-10)
- [ ] 错误处理优化
- [ ] UI/UX细节调整
- [ ] 文档编写
- [ ] 测试验证

## 12. 附录

### 12.1 依赖安装

```bash
# 后端依赖
uv add fastapi uvicorn websockets python-multipart pyyaml watchdog

# 前端依赖
cd frontend
npm install vue@3 element-plus pinia vue-router echarts vue-echarts axios
npm install -D typescript vite @vitejs/plugin-vue
```

### 12.2 启动命令

```bash
# 开发模式（同时启动前后端）
# 后端
uv run python backend/main.py

# 前端（新终端）
cd frontend
npm run dev

# 生产构建
# 前端构建
cd frontend
npm run build

# 后端直接运行
uv run python backend/main.py
```

### 12.3 配置文件示例

```yaml
# config.yaml 完整示例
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
  - name: "自定义模型-版本A"
    path: "/home/user/models/custom_v1.pt"
  - name: "自定义模型-版本B"
    path: "/home/user/models/custom_v2.pt"

training_defaults:
  epochs: 100
  batch_size: 16
  img_size: 640
  patience: 50
  
inference_defaults:
  conf_threshold: 0.25
  
system:
  config_reload_interval: 5
  max_log_entries: 1000
  api_port: 8000
  frontend_port: 5173
```

---

**设计确认**

本设计方案涵盖了：
- Vue3 + Element Plus 技术栈
- FastAPI 后端 + WebSocket 实时通信
- 可配置的模型字典（config.yaml）
- 四个主要页面：Dashboard、Dataset、Training、Inference
- 完整的API设计
- 开发计划和实施步骤

请确认是否通过，如有修改意见请提出。
