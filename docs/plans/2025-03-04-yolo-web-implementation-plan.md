# YOLO训练可视化平台实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 构建基于Vue3+FastAPI的YOLO训练可视化Web平台，支持可配置模型字典

**Architecture:** 前后端分离架构，前端Vue3+Element Plus提供可视化界面，后端FastAPI提供REST API和WebSocket实时推送训练进度，通过config.yaml管理模型配置

**Tech Stack:** Vue3 + TypeScript + Vite + Element Plus + Pinia + ECharts + FastAPI + WebSocket

---

## 阶段1: 项目基础架构搭建

### Task 1.1: 创建后端项目结构

**Files:**
- Create: `backend/main.py`
- Create: `backend/__init__.py`
- Create: `backend/api/__init__.py`
- Create: `backend/services/__init__.py`
- Create: `backend/websocket/__init__.py`

**Step 1: 创建backend目录结构**

```bash
mkdir -p backend/api backend/services backend/websocket
```

**Step 2: 编写FastAPI入口文件**

```python
# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="YOLO训练平台API",
    description="YOLO训练可视化平台后端服务",
    version="0.1.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vue dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "YOLO训练平台API服务运行中"}

@app.get("/api/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Step 3: 创建空__init__.py文件**

```bash
touch backend/__init__.py
touch backend/api/__init__.py
touch backend/services/__init__.py
touch backend/websocket/__init__.py
```

**Step 4: 测试后端启动**

```bash
uv run python backend/main.py
```

Expected: 服务在 http://localhost:8000 启动，Swagger文档在 http://localhost:8000/docs

**Step 5: 提交**

```bash
git add backend/
git commit -m "feat(backend): 创建FastAPI项目基础结构"
```

---

### Task 1.2: 安装后端依赖

**Files:**
- Modify: `pyproject.toml`

**Step 1: 添加后端依赖**

```bash
uv add fastapi uvicorn websockets python-multipart pyyaml watchdog
```

**Step 2: 验证安装**

```bash
uv run python -c "import fastapi; import yaml; import watchdog; print('依赖安装成功')"
```

Expected: "依赖安装成功"

**Step 3: 提交**

```bash
git add pyproject.toml
git commit -m "chore(deps): 添加FastAPI后端依赖"
```

---

### Task 1.3: 创建配置管理系统

**Files:**
- Create: `backend/services/config_manager.py`
- Create: `config.yaml`
- Create: `tests/test_config_manager.py`

**Step 1: 编写配置管理器**

```python
# backend/services/config_manager.py
import os
import yaml
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


@dataclass
class ModelConfig:
    name: str
    path: str


@dataclass
class TrainingDefaults:
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    patience: int = 50


@dataclass
class InferenceDefaults:
    conf_threshold: float = 0.25


@dataclass
class SystemConfig:
    config_reload_interval: int = 5
    max_log_entries: int = 1000
    api_port: int = 8000
    frontend_port: int = 5173


@dataclass
class AppConfig:
    models: List[ModelConfig] = field(default_factory=list)
    training_defaults: TrainingDefaults = field(default_factory=TrainingDefaults)
    inference_defaults: InferenceDefaults = field(default_factory=InferenceDefaults)
    system: SystemConfig = field(default_factory=SystemConfig)


class ConfigManager:
    _instance = None
    _config: AppConfig = None
    _config_path: Path = None
    _last_modified: float = 0
    _observers: List = []
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self._config_path = Path("config.yaml")
            self.load_config()
            self._start_watching()
    
    def load_config(self) -> AppConfig:
        """从文件加载配置"""
        if not self._config_path.exists():
            self._create_default_config()
        
        with open(self._config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        # 解析模型列表
        models = []
        for model_data in data.get('models', []):
            models.append(ModelConfig(
                name=model_data['name'],
                path=model_data['path']
            ))
        
        # 解析训练默认参数
        training_defaults = TrainingDefaults(**data.get('training_defaults', {}))
        
        # 解析推理默认参数
        inference_defaults = InferenceDefaults(**data.get('inference_defaults', {}))
        
        # 解析系统配置
        system = SystemConfig(**data.get('system', {}))
        
        self._config = AppConfig(
            models=models,
            training_defaults=training_defaults,
            inference_defaults=inference_defaults,
            system=system
        )
        
        self._last_modified = self._config_path.stat().st_mtime
        return self._config
    
    def _create_default_config(self):
        """创建默认配置文件"""
        default_config = {
            'models': [
                {'name': 'YOLOv8n (Nano)', 'path': 'models/yolov8n.pt'},
                {'name': 'YOLOv8s (Small)', 'path': 'models/yolov8s.pt'},
                {'name': 'YOLOv8m (Medium)', 'path': 'models/yolov8m.pt'},
                {'name': 'YOLOv8l (Large)', 'path': 'models/yolov8l.pt'},
                {'name': 'YOLOv8x (XLarge)', 'path': 'models/yolov8x.pt'},
            ],
            'training_defaults': {
                'epochs': 100,
                'batch_size': 16,
                'img_size': 640,
                'patience': 50
            },
            'inference_defaults': {
                'conf_threshold': 0.25
            },
            'system': {
                'config_reload_interval': 5,
                'max_log_entries': 1000,
                'api_port': 8000,
                'frontend_port': 5173
            }
        }
        
        with open(self._config_path, 'w', encoding='utf-8') as f:
            yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True)
    
    def _start_watching(self):
        """启动文件监控"""
        class ConfigFileHandler(FileSystemEventHandler):
            def __init__(self, manager):
                self.manager = manager
            
            def on_modified(self, event):
                if event.src_path == str(self.manager._config_path.absolute()):
                    self.manager.load_config()
        
        observer = Observer()
        handler = ConfigFileHandler(self)
        observer.schedule(handler, str(self._config_path.parent), recursive=False)
        observer.start()
        self._observers.append(observer)
    
    def get_config(self) -> AppConfig:
        """获取当前配置"""
        return self._config
    
    def get_models(self) -> List[ModelConfig]:
        """获取模型列表"""
        return self._config.models
    
    def get_model_by_path(self, path: str) -> Optional[ModelConfig]:
        """根据路径获取模型配置"""
        for model in self._config.models:
            if model.path == path:
                return model
        return None
    
    def reload(self) -> AppConfig:
        """手动重新加载配置"""
        return self.load_config()


# 全局配置管理器实例
config_manager = ConfigManager()
```

**Step 2: 编写测试**

```python
# tests/test_config_manager.py
import os
import pytest
import yaml
from pathlib import Path
from backend.services.config_manager import ConfigManager, ModelConfig


class TestConfigManager:
    @pytest.fixture(autouse=True)
    def setup_teardown(self, tmp_path):
        """测试前后的设置和清理"""
        # 保存原始工作目录
        self.original_cwd = os.getcwd()
        
        # 切换到临时目录
        os.chdir(tmp_path)
        
        # 重置ConfigManager单例
        ConfigManager._instance = None
        ConfigManager._config = None
        
        yield
        
        # 恢复原始工作目录
        os.chdir(self.original_cwd)
    
    def test_create_default_config(self):
        """测试自动创建默认配置"""
        manager = ConfigManager()
        
        # 检查配置文件是否创建
        assert Path("config.yaml").exists()
        
        # 检查配置内容
        config = manager.get_config()
        assert len(config.models) == 5
        assert config.models[0].name == "YOLOv8n (Nano)"
        assert config.training_defaults.epochs == 100
    
    def test_load_existing_config(self):
        """测试加载已有配置"""
        # 创建自定义配置
        custom_config = {
            'models': [
                {'name': '自定义模型', 'path': 'custom/model.pt'}
            ],
            'training_defaults': {'epochs': 50, 'batch_size': 8},
            'inference_defaults': {'conf_threshold': 0.3},
            'system': {'api_port': 9000}
        }
        
        with open("config.yaml", "w", encoding='utf-8') as f:
            yaml.dump(custom_config, f)
        
        manager = ConfigManager()
        config = manager.get_config()
        
        assert len(config.models) == 1
        assert config.models[0].name == "自定义模型"
        assert config.training_defaults.epochs == 50
        assert config.system.api_port == 9000
    
    def test_get_models(self):
        """测试获取模型列表"""
        manager = ConfigManager()
        models = manager.get_models()
        
        assert isinstance(models, list)
        assert len(models) > 0
        assert isinstance(models[0], ModelConfig)
    
    def test_get_model_by_path(self):
        """测试根据路径获取模型"""
        manager = ConfigManager()
        model = manager.get_model_by_path("models/yolov8n.pt")
        
        assert model is not None
        assert model.name == "YOLOv8n (Nano)"
    
    def test_reload_config(self):
        """测试重新加载配置"""
        manager = ConfigManager()
        
        # 修改配置文件
        with open("config.yaml", "r", encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        config['models'].append({'name': '新模型', 'path': 'new/model.pt'})
        
        with open("config.yaml", "w", encoding='utf-8') as f:
            yaml.dump(config, f)
        
        # 重新加载
        manager.reload()
        new_config = manager.get_config()
        
        assert len(new_config.models) == 6
```

**Step 3: 运行测试**

```bash
uv run pytest tests/test_config_manager.py -v
```

Expected: 所有测试通过

**Step 4: 提交**

```bash
git add backend/services/config_manager.py tests/test_config_manager.py
git commit -m "feat(backend): 实现配置管理系统"
```

---

### Task 1.4: 实现配置API

**Files:**
- Create: `backend/api/config.py`
- Modify: `backend/main.py`

**Step 1: 编写配置API**

```python
# backend/api/config.py
from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
from pydantic import BaseModel

from backend.services.config_manager import config_manager, ModelConfig

router = APIRouter(prefix="/api/config", tags=["配置"])


class ModelResponse(BaseModel):
    name: str
    path: str
    is_default: bool = False


class ConfigResponse(BaseModel):
    models: List[ModelResponse]
    training_defaults: Dict[str, Any]
    inference_defaults: Dict[str, Any]


@router.get("/models", response_model=List[ModelResponse])
async def get_models():
    """获取模型列表"""
    models = config_manager.get_models()
    result = []
    
    for i, model in enumerate(models):
        result.append(ModelResponse(
            name=model.name,
            path=model.path,
            is_default=(i == 0)  # 第一个为默认
        ))
    
    return result


@router.post("/reload")
async def reload_config():
    """手动重新加载配置"""
    try:
        config_manager.reload()
        return {"message": "配置重新加载成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"配置加载失败: {str(e)}")


@router.get("/all", response_model=ConfigResponse)
async def get_all_config():
    """获取完整配置"""
    config = config_manager.get_config()
    
    models = []
    for i, model in enumerate(config.models):
        models.append(ModelResponse(
            name=model.name,
            path=model.path,
            is_default=(i == 0)
        ))
    
    return ConfigResponse(
        models=models,
        training_defaults={
            "epochs": config.training_defaults.epochs,
            "batch_size": config.training_defaults.batch_size,
            "img_size": config.training_defaults.img_size,
            "patience": config.training_defaults.patience
        },
        inference_defaults={
            "conf_threshold": config.inference_defaults.conf_threshold
        }
    )
```

**Step 2: 修改main.py注册路由**

```python
# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="YOLO训练平台API",
    description="YOLO训练可视化平台后端服务",
    version="0.1.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
from backend.api import config
app.include_router(config.router)

@app.get("/")
async def root():
    return {"message": "YOLO训练平台API服务运行中"}

@app.get("/api/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Step 3: 测试API**

启动后端服务：
```bash
uv run python backend/main.py
```

测试API：
```bash
curl http://localhost:8000/api/config/models
```

Expected: 返回JSON格式的模型列表

**Step 4: 提交**

```bash
git add backend/api/config.py backend/main.py
git commit -m "feat(api): 实现配置管理API"
```

---

## 阶段2: 前端项目初始化

### Task 2.1: 创建Vue3项目

**Files:**
- Create: `frontend/` (整个目录)

**Step 1: 创建Vue3项目**

```bash
cd frontend
npm create vue@latest .
```

选择：
- TypeScript: Yes
- JSX Support: No
- Vue Router: Yes
- Pinia: Yes
- Vitest: No
- Cypress: No
- ESLint: Yes
- Prettier: Yes

**Step 2: 安装依赖**

```bash
npm install
npm install element-plus @element-plus/icons-vue
npm install echarts vue-echarts
npm install axios
```

**Step 3: 配置Element Plus**

```typescript
// frontend/src/main.ts
import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ElementPlus from 'element-plus'
import * as ElementPlusIconsVue from '@element-plus/icons-vue'
import 'element-plus/dist/index.css'

import App from './App.vue'
import router from './router'

const app = createApp(App)

// 注册所有图标
for (const [key, component] of Object.entries(ElementPlusIconsVue)) {
  app.component(key, component)
}

app.use(createPinia())
app.use(router)
app.use(ElementPlus)

app.mount('#app')
```

**Step 4: 配置axios**

```typescript
// frontend/src/utils/request.ts
import axios from 'axios'

const request = axios.create({
  baseURL: 'http://localhost:8000',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器
request.interceptors.request.use(
  (config) => {
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// 响应拦截器
request.interceptors.response.use(
  (response) => {
    return response.data
  },
  (error) => {
    console.error('API错误:', error)
    return Promise.reject(error)
  }
)

export default request
```

**Step 5: 测试前端启动**

```bash
npm run dev
```

Expected: 前端在 http://localhost:5173 启动

**Step 6: 提交**

```bash
cd ..
git add frontend/
git commit -m "feat(frontend): 初始化Vue3项目"
```

---

### Task 2.2: 创建基础布局和路由

**Files:**
- Create: `frontend/src/layouts/MainLayout.vue`
- Create: `frontend/src/views/DashboardView.vue`
- Create: `frontend/src/views/DatasetView.vue`
- Create: `frontend/src/views/TrainingView.vue`
- Create: `frontend/src/views/InferenceView.vue`
- Modify: `frontend/src/router/index.ts`
- Modify: `frontend/src/App.vue`

**Step 1: 创建主布局组件**

```vue
<!-- frontend/src/layouts/MainLayout.vue -->
<template>
  <el-container class="main-layout">
    <el-header class="header">
      <div class="logo">
        <el-icon size="24"><Monitor /></el-icon>
        <span>YOLO-Help</span>
      </div>
      <el-menu
        :default-active="activeMenu"
        class="nav-menu"
        mode="horizontal"
        router
        background-color="#409eff"
        text-color="#fff"
        active-text-color="#ffd04b"
      >
        <el-menu-item index="/">仪表盘</el-menu-item>
        <el-menu-item index="/dataset">数据集</el-menu-item>
        <el-menu-item index="/training">训练</el-menu-item>
        <el-menu-item index="/inference">推理测试</el-menu-item>
      </el-menu>
    </el-header>
    
    <el-main class="main-content">
      <router-view />
    </el-main>
    
    <el-footer class="footer">
      YOLO训练可视化平台 v0.1.0
    </el-footer>
  </el-container>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const activeMenu = computed(() => route.path)
</script>

<style scoped>
.main-layout {
  min-height: 100vh;
}

.header {
  display: flex;
  align-items: center;
  padding: 0 20px;
  background-color: #409eff;
}

.logo {
  display: flex;
  align-items: center;
  gap: 10px;
  color: white;
  font-size: 20px;
  font-weight: bold;
  margin-right: 40px;
}

.nav-menu {
  flex: 1;
  border-bottom: none;
}

.main-content {
  background-color: #f5f7fa;
  padding: 20px;
}

.footer {
  text-align: center;
  color: #909399;
  background-color: #fff;
  border-top: 1px solid #e4e7ed;
}
</style>
```

**Step 2: 创建视图组件**

```vue
<!-- frontend/src/views/DashboardView.vue -->
<template>
  <div class="dashboard">
    <h1>欢迎使用YOLO训练平台</h1>
    <p>YOLO自定义训练工具，支持Label Studio预标注和数据转换</p>
    
    <div class="quick-actions">
      <el-card class="action-card" @click="$router.push('/dataset')">
        <el-icon size="48" color="#409eff"><Upload /></el-icon>
        <h3>数据集管理</h3>
        <p>上传和转换Label Studio数据</p>
      </el-card>
      
      <el-card class="action-card" @click="$router.push('/training')">
        <el-icon size="48" color="#67c23a"><VideoPlay /></el-icon>
        <h3>开始训练</h3>
        <p>配置参数并启动模型训练</p>
      </el-card>
      
      <el-card class="action-card" @click="$router.push('/inference')">
        <el-icon size="48" color="#e6a23c"><View /></el-icon>
        <h3>推理测试</h3>
        <p>测试训练好的模型效果</p>
      </el-card>
    </div>
    
    <el-card class="system-status">
      <template #header>
        <span>系统状态</span>
      </template>
      <div class="status-items">
        <div class="status-item">
          <span class="label">API服务:</span>
          <el-tag type="success">运行中</el-tag>
        </div>
        <div class="status-item">
          <span class="label">已配置模型:</span>
          <span>{{ models.length }}个</span>
        </div>
        <div class="status-item">
          <span class="label">版本:</span>
          <span>v0.1.0</span>
        </div>
      </div>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { getModels } from '@/api/config'

const models = ref([])

onMounted(async () => {
  try {
    models.value = await getModels()
  } catch (error) {
    console.error('获取模型列表失败:', error)
  }
})
</script>

<style scoped>
.dashboard {
  max-width: 1200px;
  margin: 0 auto;
}

.quick-actions {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  margin: 30px 0;
}

.action-card {
  cursor: pointer;
  text-align: center;
  padding: 20px;
  transition: transform 0.2s, box-shadow 0.2s;
}

.action-card:hover {
  transform: translateY(-5px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
}

.action-card h3 {
  margin: 15px 0 10px;
  color: #303133;
}

.action-card p {
  color: #909399;
  margin: 0;
}

.system-status {
  margin-top: 30px;
}

.status-items {
  display: flex;
  gap: 40px;
}

.status-item {
  display: flex;
  align-items: center;
  gap: 10px;
}

.status-item .label {
  color: #606266;
  font-weight: 500;
}
</style>
```

```vue
<!-- frontend/src/views/DatasetView.vue -->
<template>
  <div class="dataset-view">
    <h2>数据集管理</h2>
    
    <el-card class="upload-section">
      <el-upload
        class="upload-area"
        drag
        action="/api/datasets/upload"
        :on-success="handleUploadSuccess"
        :on-error="handleUploadError"
        accept=".json"
      >
        <el-icon class="el-icon--upload" size="67"><upload-filled /></el-icon>
        <div class="el-upload__text">
          拖拽Label Studio JSON文件到这里，或 <em>点击上传</em>
        </div>
        <template #tip>
          <div class="el-upload__tip">
            仅支持从Label Studio导出的JSON格式文件
          </div>
        </template>
      </el-upload>
    </el-card>
    
    <el-card class="dataset-list">
      <template #header>
        <span>数据集列表</span>
        <el-button class="button" text>刷新</el-button>
      </template>
      <el-table :data="datasets" style="width: 100%">
        <el-table-column prop="name" label="名称" />
        <el-table-column prop="image_count" label="图片数" />
        <el-table-column prop="class_count" label="类别数" />
        <el-table-column prop="status" label="状态">
          <template #default="scope">
            <el-tag :type="scope.row.status === 'ready' ? 'success' : 'warning'">
              {{ scope.row.status === 'ready' ? '✓ 就绪' : '⏳ 待转换' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="操作">
          <template #default="scope">
            <el-button 
              v-if="scope.row.status !== 'ready'" 
              size="small" 
              type="primary"
              @click="convertDataset(scope.row)"
            >
              转换
            </el-button>
            <el-button size="small" type="danger">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { ElMessage } from 'element-plus'

const datasets = ref([
  { name: 'my_dataset', image_count: 1234, class_count: 5, status: 'ready' },
  { name: 'new_data', image_count: 567, class_count: 3, status: 'pending' }
])

const handleUploadSuccess = () => {
  ElMessage.success('上传成功')
}

const handleUploadError = () => {
  ElMessage.error('上传失败')
}

const convertDataset = (dataset: any) => {
  console.log('转换数据集:', dataset.name)
}
</script>

<style scoped>
.dataset-view {
  max-width: 1200px;
  margin: 0 auto;
}

.upload-section {
  margin-bottom: 20px;
}

.upload-area {
  width: 100%;
}
</style>
```

```vue
<!-- frontend/src/views/TrainingView.vue -->
<template>
  <div class="training-view">
    <h2>训练控制台</h2>
    
    <el-row :gutter="20">
      <el-col :span="8">
        <el-card class="config-card">
          <template #header>
            <span>训练配置</span>
          </template>
          
          <el-form :model="trainingForm" label-position="top">
            <el-form-item label="模型选择">
              <el-select v-model="trainingForm.model" placeholder="选择模型">
                <el-option
                  v-for="model in models"
                  :key="model.path"
                  :label="model.name"
                  :value="model.path"
                />
              </el-select>
            </el-form-item>
            
            <el-form-item label="数据集">
              <el-select v-model="trainingForm.dataset" placeholder="选择数据集">
                <el-option label="my_dataset" value="my_dataset" />
              </el-select>
            </el-form-item>
            
            <el-form-item label="Epochs">
              <el-slider v-model="trainingForm.epochs" :max="500" show-input />
            </el-form-item>
            
            <el-form-item label="Batch Size">
              <el-slider v-model="trainingForm.batch" :max="64" show-input />
            </el-form-item>
            
            <el-form-item label="图片尺寸">
              <el-select v-model="trainingForm.imgSize">
                <el-option label="640" :value="640" />
                <el-option label="1280" :value="1280" />
              </el-select>
            </el-form-item>
            
            <el-form-item label="设备">
              <el-select v-model="trainingForm.device">
                <el-option label="自动检测" value="auto" />
                <el-option label="CPU" value="cpu" />
                <el-option label="CUDA" value="cuda" />
              </el-select>
            </el-form-item>
            
            <el-form-item>
              <el-button type="primary" size="large" @click="startTraining">
                开始训练
              </el-button>
              <el-button size="large">高级设置</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>
      
      <el-col :span="16">
        <el-card class="monitor-card">
          <template #header>
            <span>训练监控</span>
          </template>
          
          <div class="metrics">
            <div class="metric-item">
              <div class="metric-value">0.823</div>
              <div class="metric-label">mAP50</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">0.654</div>
              <div class="metric-label">mAP50-95</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">1.234</div>
              <div class="metric-label">Box Loss</div>
            </div>
            <div class="metric-item">
              <div class="metric-value">0.567</div>
              <div class="metric-label">CLS Loss</div>
            </div>
          </div>
          
          <div class="progress-section">
            <div class="progress-info">
              <span>Epoch: 25/100</span>
              <span>预计剩余: 1小时</span>
            </div>
            <el-progress :percentage="25" :stroke-width="20" />
          </div>
          
          <div class="chart-section">
            <v-chart class="chart" :option="chartOption" autoresize />
          </div>
          
          <div class="actions">
            <el-button type="danger">停止</el-button>
            <el-button>暂停</el-button>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent } from 'echarts/components'
import VChart from 'vue-echarts'
import { getModels } from '@/api/config'

use([CanvasRenderer, LineChart, GridComponent, TooltipComponent, LegendComponent])

const models = ref([])

const trainingForm = ref({
  model: '',
  dataset: '',
  epochs: 100,
  batch: 16,
  imgSize: 640,
  device: 'auto'
})

const chartOption = ref({
  title: { text: '训练损失' },
  tooltip: { trigger: 'axis' },
  xAxis: { type: 'category', data: ['1', '10', '20', '30', '40', '50'] },
  yAxis: { type: 'value' },
  series: [
    {
      name: 'Box Loss',
      type: 'line',
      data: [2.5, 2.0, 1.5, 1.3, 1.2, 1.1]
    },
    {
      name: 'CLS Loss',
      type: 'line',
      data: [2.0, 1.5, 1.0, 0.8, 0.6, 0.5]
    }
  ]
})

onMounted(async () => {
  try {
    models.value = await getModels()
    if (models.value.length > 0) {
      trainingForm.value.model = models.value[0].path
    }
  } catch (error) {
    console.error('获取模型列表失败:', error)
  }
})

const startTraining = () => {
  console.log('开始训练:', trainingForm.value)
}
</script>

<style scoped>
.training-view {
  max-width: 1400px;
  margin: 0 auto;
}

.metrics {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
  margin-bottom: 30px;
}

.metric-item {
  text-align: center;
  padding: 20px;
  background-color: #f5f7fa;
  border-radius: 8px;
}

.metric-value {
  font-size: 32px;
  font-weight: bold;
  color: #409eff;
}

.metric-label {
  margin-top: 8px;
  color: #606266;
}

.progress-section {
  margin: 30px 0;
}

.progress-info {
  display: flex;
  justify-content: space-between;
  margin-bottom: 10px;
  color: #606266;
}

.chart-section {
  height: 300px;
  margin: 30px 0;
}

.chart {
  width: 100%;
  height: 100%;
}

.actions {
  display: flex;
  gap: 10px;
  justify-content: center;
}
</style>
```

```vue
<!-- frontend/src/views/InferenceView.vue -->
<template>
  <div class="inference-view">
    <h2>推理测试</h2>
    
    <el-card class="config-card">
      <el-form :inline="true" :model="inferenceForm">
        <el-form-item label="模型">
          <el-select v-model="inferenceForm.model" placeholder="选择模型">
            <el-option label="runs/train/exp/weights/best.pt" value="exp" />
          </el-select>
        </el-form-item>
        
        <el-form-item label="置信度">
          <el-slider v-model="inferenceForm.conf" :max="1" :step="0.05" style="width: 200px" />
        </el-form-item>
      </el-form>
    </el-card>
    
    <el-row :gutter="20" class="content-row">
      <el-col :span="12">
        <el-card>
          <template #header>
            <span>上传测试图片</span>
          </template>
          <el-upload
            class="upload-demo"
            drag
            action="/api/inference/predict"
            :on-success="handlePredictSuccess"
            accept=".jpg,.jpeg,.png"
          >
            <el-icon class="el-icon--upload" size="67"><upload-filled /></el-icon>
            <div class="el-upload__text">
              拖拽图片到这里，或 <em>点击上传</em>
            </div>
          </el-upload>
        </el-card>
      </el-col>
      
      <el-col :span="12">
        <el-card>
          <template #header>
            <span>检测结果</span>
          </template>
          <div class="result-placeholder">
            <el-empty description="上传图片查看检测结果" />
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

const inferenceForm = ref({
  model: '',
  conf: 0.25
})

const handlePredictSuccess = (response: any) => {
  console.log('推理结果:', response)
}
</script>

<style scoped>
.inference-view {
  max-width: 1400px;
  margin: 0 auto;
}

.config-card {
  margin-bottom: 20px;
}

.content-row {
  margin-top: 20px;
}

.result-placeholder {
  min-height: 300px;
  display: flex;
  align-items: center;
  justify-content: center;
}
</style>
```

**Step 3: 配置路由**

```typescript
// frontend/src/router/index.ts
import { createRouter, createWebHistory } from 'vue-router'
import MainLayout from '@/layouts/MainLayout.vue'
import DashboardView from '@/views/DashboardView.vue'
import DatasetView from '@/views/DatasetView.vue'
import TrainingView from '@/views/TrainingView.vue'
import InferenceView from '@/views/InferenceView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      component: MainLayout,
      children: [
        {
          path: '',
          name: 'dashboard',
          component: DashboardView
        },
        {
          path: 'dataset',
          name: 'dataset',
          component: DatasetView
        },
        {
          path: 'training',
          name: 'training',
          component: TrainingView
        },
        {
          path: 'inference',
          name: 'inference',
          component: InferenceView
        }
      ]
    }
  ]
})

export default router
```

**Step 4: 修改App.vue**

```vue
<!-- frontend/src/App.vue -->
<template>
  <router-view />
</template>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: 'Helvetica Neue', Helvetica, 'PingFang SC', 'Hiragino Sans GB',
    'Microsoft YaHei', '微软雅黑', Arial, sans-serif;
}
</style>
```

**Step 5: 创建config API**

```typescript
// frontend/src/api/config.ts
import request from '@/utils/request'

export interface Model {
  name: string
  path: string
  is_default: boolean
}

export const getModels = (): Promise<Model[]> => {
  return request.get('/api/config/models')
}

export const getAllConfig = () => {
  return request.get('/api/config/all')
}

export const reloadConfig = () => {
  return request.post('/api/config/reload')
}
```

**Step 6: 配置路径别名**

```typescript
// frontend/vite.config.ts
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')
    }
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true
      }
    }
  }
})
```

**Step 7: 测试前端**

确保后端服务运行：
```bash
# 终端1
uv run python backend/main.py
```

启动前端：
```bash
# 终端2
cd frontend
npm run dev
```

访问 http://localhost:5173，验证：
- 导航菜单正常
- 四个页面都可以访问
- Dashboard显示模型数量

**Step 8: 提交**

```bash
git add frontend/
git commit -m "feat(frontend): 实现基础布局和页面路由"
```

---

## 阶段3: 实现数据集管理功能

### Task 3.1: 实现数据集上传API

**Files:**
- Create: `backend/api/dataset.py`
- Create: `backend/services/dataset_manager.py`
- Modify: `backend/main.py`

**Step 1: 编写数据集管理服务**

```python
# backend/services/dataset_manager.py
import os
import shutil
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from dataclasses import dataclass, asdict


@dataclass
class DatasetInfo:
    id: str
    name: str
    path: str
    image_count: int
    class_count: int
    status: str  # 'uploaded', 'converted', 'ready'
    created_at: str
    updated_at: str


class DatasetManager:
    def __init__(self, base_dir: str = "datasets"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.metadata_file = self.base_dir / "metadata.json"
        self.datasets: Dict[str, DatasetInfo] = {}
        self._load_metadata()
    
    def _load_metadata(self):
        """加载元数据"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    dataset = DatasetInfo(**item)
                    self.datasets[dataset.id] = dataset
    
    def _save_metadata(self):
        """保存元数据"""
        data = [asdict(dataset) for dataset in self.datasets.values()]
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def create_dataset(self, name: str, source_file: Path) -> DatasetInfo:
        """创建新数据集"""
        dataset_id = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_dir = self.base_dir / dataset_id
        dataset_dir.mkdir(exist_ok=True)
        
        # 复制源文件
        dest_file = dataset_dir / "label_studio.json"
        shutil.copy(source_file, dest_file)
        
        # 解析数据集信息
        info = self._parse_dataset_info(dest_file)
        
        dataset = DatasetInfo(
            id=dataset_id,
            name=name,
            path=str(dataset_dir),
            image_count=info.get('image_count', 0),
            class_count=info.get('class_count', 0),
            status='uploaded',
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
        
        self.datasets[dataset_id] = dataset
        self._save_metadata()
        
        return dataset
    
    def _parse_dataset_info(self, json_file: Path) -> Dict:
        """解析数据集信息"""
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                image_count = len(data)
                # 提取所有类别
                classes = set()
                for item in data:
                    annotations = item.get('annotations', [])
                    for ann in annotations:
                        result = ann.get('result', [])
                        for r in result:
                            if 'value' in r and 'rectanglelabels' in r['value']:
                                classes.update(r['value']['rectanglelabels'])
                
                return {
                    'image_count': image_count,
                    'class_count': len(classes)
                }
        except Exception as e:
            print(f"解析数据集失败: {e}")
        
        return {'image_count': 0, 'class_count': 0}
    
    def get_all_datasets(self) -> List[DatasetInfo]:
        """获取所有数据集"""
        return list(self.datasets.values())
    
    def get_dataset(self, dataset_id: str) -> Optional[DatasetInfo]:
        """获取指定数据集"""
        return self.datasets.get(dataset_id)
    
    def update_status(self, dataset_id: str, status: str):
        """更新数据集状态"""
        if dataset_id in self.datasets:
            self.datasets[dataset_id].status = status
            self.datasets[dataset_id].updated_at = datetime.now().isoformat()
            self._save_metadata()
    
    def delete_dataset(self, dataset_id: str) -> bool:
        """删除数据集"""
        if dataset_id in self.datasets:
            dataset_dir = Path(self.datasets[dataset_id].path)
            if dataset_dir.exists():
                shutil.rmtree(dataset_dir)
            del self.datasets[dataset_id]
            self._save_metadata()
            return True
        return False


# 全局数据集管理器
dataset_manager = DatasetManager()
```

**Step 2: 编写数据集API**

```python
# backend/api/dataset.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from pydantic import BaseModel
import shutil
from pathlib import Path

from backend.services.dataset_manager import dataset_manager, DatasetInfo

router = APIRouter(prefix="/api/datasets", tags=["数据集"])


class DatasetResponse(BaseModel):
    id: str
    name: str
    image_count: int
    class_count: int
    status: str
    created_at: str


class ConvertRequest(BaseModel):
    input_path: str
    output_path: str
    split: float = 0.8


@router.get("", response_model=List[DatasetResponse])
async def get_datasets():
    """获取所有数据集"""
    datasets = dataset_manager.get_all_datasets()
    return [
        DatasetResponse(
            id=d.id,
            name=d.name,
            image_count=d.image_count,
            class_count=d.class_count,
            status=d.status,
            created_at=d.created_at
        )
        for d in datasets
    ]


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """上传数据集文件"""
    try:
        # 保存临时文件
        temp_path = Path(f"/tmp/{file.filename}")
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 提取数据集名称
        name = file.filename.replace('.json', '')
        
        # 创建数据集
        dataset = dataset_manager.create_dataset(name, temp_path)
        
        # 删除临时文件
        temp_path.unlink(missing_ok=True)
        
        return {
            "message": "上传成功",
            "dataset": {
                "id": dataset.id,
                "name": dataset.name,
                "status": dataset.status
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@router.post("/convert")
async def convert_dataset(request: ConvertRequest):
    """转换数据集"""
    try:
        # 这里调用现有的转换逻辑
        from yolo_help.data.converter import convert_ls_to_yolo
        
        convert_ls_to_yolo(request.input_path, request.output_path, request.split)
        
        # 更新状态
        # TODO: 根据实际数据集ID更新状态
        
        return {"message": "转换成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"转换失败: {str(e)}")


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """删除数据集"""
    success = dataset_manager.delete_dataset(dataset_id)
    if success:
        return {"message": "删除成功"}
    else:
        raise HTTPException(status_code=404, detail="数据集不存在")
```

**Step 3: 注册路由**

```python
# backend/main.py 添加
from backend.api import dataset
app.include_router(dataset.router)
```

**Step 4: 测试API**

```bash
curl http://localhost:8000/api/datasets
```

Expected: 返回数据集列表（初始为空数组）

**Step 5: 提交**

```bash
git add backend/api/dataset.py backend/services/dataset_manager.py
git commit -m "feat(backend): 实现数据集管理API"
```

---

（由于篇幅限制，实施计划分为两部分，请查看2025-03-04-yolo-web-implementation-plan-part2.md继续）
