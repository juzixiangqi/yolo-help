# YOLO自定义训练工具 - 实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 构建完整的YOLOv8自定义训练工具，支持Label Studio预标注和数据转换

**Architecture:** 使用Ultralytics YOLOv8 + Flask ML Backend + Typer CLI的三层架构，实现从数据标注到模型训练的完整工作流

**Tech Stack:** Python 3.12, Ultralytics YOLOv8, Flask, Typer, PyYAML, Loguru

---

## 目录

- [项目初始化](#task-1-项目初始化)
- [数据转换模块](#task-2-数据转换模块)
- [ML Backend服务](#task-3-ml-backend服务)
- [训练模块](#task-4-训练模块)
- [CLI工具](#task-5-cli工具)
- [测试和验证](#task-6-测试和验证)

---

## Task 1: 项目初始化

**目标:** 设置项目结构、依赖和基础配置

### Step 1: 更新项目结构

**文件:** Create `yolo_help/__init__.py`

```python
"""YOLO自定义训练工具"""

__version__ = "0.1.0"
```

**文件:** Create `yolo_help/data/__init__.py`

```python
"""数据处理模块"""

from .converter import convert_ls_to_yolo
from .validator import validate_dataset

__all__ = ["convert_ls_to_yolo", "validate_dataset"]
```

**文件:** Create `yolo_help/training/__init__.py`

```python
"""训练模块"""

from .trainer import YOLOTrainer

__all__ = ["YOLOTrainer"]
```

**文件:** Create `yolo_help/ml_backend/__init__.py`

```python
"""ML Backend模块"""

from .server import create_app

__all__ = ["create_app"]
```

**文件:** Create `yolo_help/utils/__init__.py`

```python
"""工具模块"""
```

**文件:** Create `tests/__init__.py`

```python
"""测试模块"""
```

**文件:** Create `configs/__init__.py`

```python
"""配置文件目录"""
```

### Step 2: 更新 pyproject.toml

**文件:** Modify `pyproject.toml`

```toml
[project]
name = "yolo-help"
version = "0.1.0"
description = "YOLO自定义训练工具，支持Label Studio预标注"
readme = "README.md"
requires-python = ">=3.12"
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
    "requests>=2.31.0",
    "python-multipart>=0.0.6",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.7.0",
    "ruff>=0.0.280",
    "mypy>=1.5.0",
]

[project.scripts]
yolo-help = "yolo_help.cli:main"

[tool.setuptools.packages.find]
where = ["."]
include = ["yolo_help*"]

[[tool.uv.index]]
name = "tencent"
url = "https://mirrors.cloud.tencent.com/pypi/simple/"
default = true
```

### Step 3: 创建日志配置

**文件:** Create `yolo_help/utils/logger.py`

```python
"""日志配置"""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_dir: str = "logs", level: str = "INFO"):
    """配置日志
    
    Args:
        log_dir: 日志文件目录
        level: 日志级别
    """
    # 移除默认处理器
    logger.remove()
    
    # 添加控制台处理器
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
    )
    
    # 添加文件处理器
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    logger.add(
        log_path / "yolo_help_{time:YYYY-MM-DD}.log",
        level=level,
        rotation="00:00",
        retention="30 days",
        encoding="utf-8",
    )
    
    return logger
```

### Step 4: 安装依赖

**运行:**
```bash
uv sync
```

**预期输出:** 依赖安装成功

### Step 5: 提交

```bash
git add pyproject.toml yolo_help/ tests/ configs/ docs/
git commit -m "feat: initialize project structure"
```

---

## Task 2: 数据转换模块

**目标:** 实现Label Studio格式到YOLO格式的转换

### Step 1: 编写数据转换器

**文件:** Create `yolo_help/data/converter.py`

```python
"""Label Studio格式转YOLO格式"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
from loguru import logger


class LabelStudioConverter:
    """Label Studio数据转换器"""
    
    def __init__(self, label_config: Dict = None):
        """
        Args:
            label_config: Label Studio标签配置
        """
        self.label_config = label_config or {}
        self.class_names = []
        
    def load_annotations(self, json_path: str) -> List[Dict]:
        """加载Label Studio导出的JSON文件
        
        Args:
            json_path: JSON文件路径
            
        Returns:
            标注数据列表
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"加载了 {len(data)} 条标注数据")
        return data
    
    def extract_class_names(self, annotations: List[Dict]) -> List[str]:
        """从标注中提取类别名称
        
        Args:
            annotations: 标注数据列表
            
        Returns:
            类别名称列表（去重且有序）
        """
        class_names = set()
        for item in annotations:
            for annotation in item.get('annotations', []):
                for result in annotation.get('result', []):
                    if result.get('type') == 'rectanglelabels':
                        labels = result.get('value', {}).get('rectanglelabels', [])
                        class_names.update(labels)
        
        self.class_names = sorted(list(class_names))
        logger.info(f"发现 {len(self.class_names)} 个类别: {self.class_names}")
        return self.class_names
    
    def convert_bbox(self, ls_bbox: Dict, img_width: int, img_height: int) -> Tuple[float, ...]:
        """转换边界框坐标
        
        Label Studio格式: [x, y, width, height] (左上角, 百分比)
        YOLO格式: [x_center, y_center, width, height] (中心点, 百分比, 归一化)
        
        Args:
            ls_bbox: Label Studio边界框
            img_width: 图片宽度
            img_height: 图片高度
            
        Returns:
            YOLO格式边界框 (class_id, x_center, y_center, width, height)
        """
        x = ls_bbox['x'] / 100.0
        y = ls_bbox['y'] / 100.0
        width = ls_bbox['width'] / 100.0
        height = ls_bbox['height'] / 100.0
        
        # 转换为YOLO格式
        x_center = x + width / 2
        y_center = y + height / 2
        
        # 确保值在[0, 1]范围内
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))
        
        return (x_center, y_center, width, height)
    
    def convert_item(self, item: Dict) -> Tuple[str, List[str]]:
        """转换单个标注项
        
        Args:
            item: Label Studio标注项
            
        Returns:
            (图片文件名, YOLO格式标注行列表)
        """
        # 获取图片路径
        img_path = item.get('data', {}).get('image', '')
        if not img_path:
            # 尝试从task_path获取
            img_path = item.get('task_path', '')
        
        img_name = Path(img_path).name
        
        # 解析图片尺寸
        img_width = item.get('annotations', [{}])[0].get('result', [{}])[0].get('original_width', 1920)
        img_height = item.get('annotations', [{}])[0].get('result', [{}])[0].get('original_height', 1080)
        
        yolo_lines = []
        
        for annotation in item.get('annotations', []):
            for result in annotation.get('result', []):
                if result.get('type') == 'rectanglelabels':
                    # 获取标签
                    labels = result.get('value', {}).get('rectanglelabels', [])
                    if not labels:
                        continue
                    
                    label = labels[0]
                    if label not in self.class_names:
                        continue
                    
                    class_id = self.class_names.index(label)
                    
                    # 转换边界框
                    bbox = result.get('value', {})
                    x_center, y_center, width, height = self.convert_bbox(bbox, img_width, img_height)
                    
                    yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        
        return img_name, yolo_lines
    
    def convert(self, json_path: str, output_dir: str, split_ratio: float = 0.8):
        """执行转换
        
        Args:
            json_path: Label Studio JSON文件路径
            output_dir: 输出目录
            split_ratio: 训练集比例
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 加载标注
        annotations = self.load_annotations(json_path)
        
        # 提取类别
        self.extract_class_names(annotations)
        
        # 创建目录结构
        images_dir = output_path / 'images'
        labels_dir = output_path / 'labels'
        
        for split in ['train', 'val']:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (labels_dir / split).mkdir(parents=True, exist_ok=True)
        
        # 转换所有标注
        total = len(annotations)
        train_count = int(total * split_ratio)
        
        for idx, item in enumerate(annotations):
            img_name, yolo_lines = self.convert_item(item)
            
            # 确定split
            split = 'train' if idx < train_count else 'val'
            
            # 保存YOLO格式标注
            label_name = Path(img_name).stem + '.txt'
            label_path = labels_dir / split / label_name
            
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))
            
            logger.debug(f"已转换: {img_name} -> {label_name}")
        
        # 生成data.yaml
        self._generate_data_yaml(output_path)
        
        logger.info(f"转换完成! 训练集: {train_count}, 验证集: {total - train_count}")
    
    def _generate_data_yaml(self, output_dir: Path):
        """生成YOLO数据配置文件"""
        data_config = {
            'path': str(output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'nc': len(self.class_names),
            'names': {i: name for i, name in enumerate(self.class_names)}
        }
        
        yaml_path = output_dir / 'data.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data_config, f, allow_unicode=True, sort_keys=False)
        
        logger.info(f"生成数据配置: {yaml_path}")


def convert_ls_to_yolo(json_path: str, output_dir: str, split_ratio: float = 0.8):
    """便捷函数：转换Label Studio数据到YOLO格式
    
    Args:
        json_path: Label Studio JSON文件路径
        output_dir: 输出目录
        split_ratio: 训练集比例
    """
    converter = LabelStudioConverter()
    converter.convert(json_path, output_dir, split_ratio)
```

### Step 2: 编写数据验证器

**文件:** Create `yolo_help/data/validator.py`

```python
"""数据集验证工具"""

from pathlib import Path
from typing import List, Tuple
from PIL import Image
from loguru import logger


class DatasetValidator:
    """YOLO数据集验证器"""
    
    def __init__(self, dataset_dir: str):
        """
        Args:
            dataset_dir: 数据集目录路径
        """
        self.dataset_dir = Path(dataset_dir)
        self.errors = []
        self.warnings = []
    
    def validate(self) -> bool:
        """执行完整验证
        
        Returns:
            验证是否通过
        """
        logger.info(f"开始验证数据集: {self.dataset_dir}")
        
        # 检查目录结构
        self._check_structure()
        
        # 验证训练集
        self._validate_split('train')
        
        # 验证验证集
        self._validate_split('val')
        
        # 验证data.yaml
        self._validate_data_yaml()
        
        # 输出结果
        if self.errors:
            logger.error(f"验证失败，发现 {len(self.errors)} 个错误:")
            for error in self.errors:
                logger.error(f"  - {error}")
        
        if self.warnings:
            logger.warning(f"发现 {len(self.warnings)} 个警告:")
            for warning in self.warnings:
                logger.warning(f"  - {warning}")
        
        if not self.errors and not self.warnings:
            logger.success("数据集验证通过!")
        
        return len(self.errors) == 0
    
    def _check_structure(self):
        """检查目录结构"""
        required_dirs = [
            'images/train',
            'images/val',
            'labels/train',
            'labels/val'
        ]
        
        for dir_path in required_dirs:
            full_path = self.dataset_dir / dir_path
            if not full_path.exists():
                self.errors.append(f"缺少目录: {dir_path}")
    
    def _validate_split(self, split: str):
        """验证某个split的数据
        
        Args:
            split: 'train' 或 'val'
        """
        images_dir = self.dataset_dir / 'images' / split
        labels_dir = self.dataset_dir / 'labels' / split
        
        if not images_dir.exists() or not labels_dir.exists():
            return
        
        # 获取所有图片
        image_files = list(images_dir.glob('*'))
        image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        # 获取所有标注
        label_files = list(labels_dir.glob('*.txt'))
        label_stems = {f.stem for f in label_files}
        
        logger.info(f"{split}集: {len(image_files)} 张图片, {len(label_files)} 个标注")
        
        # 检查是否有图片缺少标注
        for img_file in image_files:
            if img_file.stem not in label_stems:
                self.warnings.append(f"{split}/{img_file.name} 缺少标注文件")
        
        # 检查是否有标注缺少图片
        for label_file in label_files:
            img_exists = any(
                (images_dir / f"{label_file.stem}{ext}").exists()
                for ext in ['.jpg', '.jpeg', '.png', '.bmp']
            )
            if not img_exists:
                self.errors.append(f"{split}/{label_file.name} 缺少对应的图片")
        
        # 验证标注格式
        for label_file in label_files:
            self._validate_label_file(label_file)
    
    def _validate_label_file(self, label_path: Path):
        """验证单个标注文件
        
        Args:
            label_path: 标注文件路径
        """
        try:
            with open(label_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 5:
                    self.errors.append(f"{label_path}:{line_num} 格式错误，应为5个数值")
                    continue
                
                try:
                    values = [float(p) for p in parts]
                    class_id = int(values[0])
                    x_center, y_center, width, height = values[1:]
                    
                    # 检查值范围
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                            0 <= width <= 1 and 0 <= height <= 1):
                        self.errors.append(f"{label_path}:{line_num} 坐标值超出[0,1]范围")
                    
                except ValueError:
                    self.errors.append(f"{label_path}:{line_num} 包含非数值")
        
        except Exception as e:
            self.errors.append(f"{label_path} 读取失败: {e}")
    
    def _validate_data_yaml(self):
        """验证data.yaml文件"""
        yaml_path = self.dataset_dir / 'data.yaml'
        
        if not yaml_path.exists():
            self.errors.append("缺少 data.yaml 配置文件")
            return
        
        try:
            import yaml
            with open(yaml_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            required_keys = ['path', 'train', 'val', 'nc', 'names']
            for key in required_keys:
                if key not in config:
                    self.errors.append(f"data.yaml 缺少 '{key}' 配置")
            
            if 'nc' in config and 'names' in config:
                if len(config['names']) != config['nc']:
                    self.errors.append(f"类别数量不匹配: nc={config['nc']}, names数量={len(config['names'])}")
        
        except Exception as e:
            self.errors.append(f"data.yaml 解析失败: {e}")


def validate_dataset(dataset_dir: str) -> bool:
    """便捷函数：验证YOLO数据集
    
    Args:
        dataset_dir: 数据集目录路径
        
    Returns:
        验证是否通过
    """
    validator = DatasetValidator(dataset_dir)
    return validator.validate()
```

### Step 3: 编写测试

**文件:** Create `tests/test_converter.py`

```python
"""测试数据转换器"""

import json
import tempfile
from pathlib import Path
import pytest

from yolo_help.data.converter import LabelStudioConverter


class TestLabelStudioConverter:
    """测试Label Studio转换器"""
    
    @pytest.fixture
    def sample_annotations(self):
        """创建示例标注数据"""
        return [
            {
                "data": {
                    "image": "/data/images/cat_001.jpg"
                },
                "annotations": [
                    {
                        "result": [
                            {
                                "type": "rectanglelabels",
                                "original_width": 640,
                                "original_height": 480,
                                "value": {
                                    "x": 10.0,
                                    "y": 20.0,
                                    "width": 30.0,
                                    "height": 40.0,
                                    "rectanglelabels": ["cat"]
                                }
                            }
                        ]
                    }
                ]
            },
            {
                "data": {
                    "image": "/data/images/dog_001.jpg"
                },
                "annotations": [
                    {
                        "result": [
                            {
                                "type": "rectanglelabels",
                                "original_width": 800,
                                "original_height": 600,
                                "value": {
                                    "x": 25.0,
                                    "y": 25.0,
                                    "width": 50.0,
                                    "height": 50.0,
                                    "rectanglelabels": ["dog"]
                                }
                            }
                        ]
                    }
                ]
            }
        ]
    
    def test_load_annotations(self, sample_annotations):
        """测试加载标注"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(sample_annotations, f)
            temp_path = f.name
        
        converter = LabelStudioConverter()
        data = converter.load_annotations(temp_path)
        
        assert len(data) == 2
        Path(temp_path).unlink()
    
    def test_extract_class_names(self, sample_annotations):
        """测试提取类别名称"""
        converter = LabelStudioConverter()
        converter.extract_class_names(sample_annotations)
        
        assert len(converter.class_names) == 2
        assert "cat" in converter.class_names
        assert "dog" in converter.class_names
    
    def test_convert_bbox(self):
        """测试边界框转换"""
        converter = LabelStudioConverter()
        
        ls_bbox = {
            "x": 10.0,
            "y": 20.0,
            "width": 30.0,
            "height": 40.0
        }
        
        x_center, y_center, width, height = converter.convert_bbox(ls_bbox, 640, 480)
        
        # 验证转换结果
        assert x_center == 0.25  # 10 + 30/2 = 25% = 0.25
        assert y_center == 0.4   # 20 + 40/2 = 40% = 0.4
        assert width == 0.3
        assert height == 0.4
    
    def test_convert_item(self, sample_annotations):
        """测试转换单个项"""
        converter = LabelStudioConverter()
        converter.extract_class_names(sample_annotations)
        
        img_name, yolo_lines = converter.convert_item(sample_annotations[0])
        
        assert img_name == "cat_001.jpg"
        assert len(yolo_lines) == 1
        # 检查格式: class_id x_center y_center width height
        parts = yolo_lines[0].split()
        assert len(parts) == 5
        assert float(parts[0]) == 0  # cat是第0类
```

### Step 4: 运行测试

**运行:**
```bash
pytest tests/test_converter.py -v
```

**预期输出:**
```
tests/test_converter.py::TestLabelStudioConverter::test_load_annotations PASSED
tests/test_converter.py::TestLabelStudioConverter::test_extract_class_names PASSED
tests/test_converter.py::TestLabelStudioConverter::test_convert_bbox PASSED
tests/test_converter.py::TestLabelStudioConverter::test_convert_item PASSED
```

### Step 5: 提交

```bash
git add yolo_help/data/ tests/test_converter.py
git commit -m "feat: add data converter and validator"
```

---

## Task 3: ML Backend服务

**目标:** 实现Label Studio ML Backend服务，提供预标注功能

### Step 1: 创建ML Backend模型封装

**文件:** Create `yolo_help/ml_backend/model.py`

```python
"""ML Backend模型封装"""

import io
from pathlib import Path
from typing import Dict, List, Any
from PIL import Image
from ultralytics import YOLO
from loguru import logger


class YOLOModel:
    """YOLO模型封装"""
    
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25):
        """
        Args:
            model_path: 模型路径或名称
            conf_threshold: 置信度阈值
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model = None
        self.class_names = []
        
    def load(self):
        """加载模型"""
        if self.model is None:
            logger.info(f"加载模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.class_names = list(self.model.names.values())
            logger.info(f"模型加载完成，支持 {len(self.class_names)} 个类别")
        return self
    
    def predict(self, image_data: bytes, project_classes: List[str] = None) -> List[Dict]:
        """对图片进行预测
        
        Args:
            image_data: 图片二进制数据
            project_classes: 项目定义的类别列表（可选）
            
        Returns:
            Label Studio格式的预测结果列表
        """
        if self.model is None:
            self.load()
        
        # 加载图片
        image = Image.open(io.BytesIO(image_data))
        img_width, img_height = image.size
        
        # 执行推理
        results = self.model(image, conf=self.conf_threshold, verbose=False)
        result = results[0]
        
        # 转换为Label Studio格式
        predictions = []
        
        if result.boxes is None:
            return predictions
        
        for i, box in enumerate(result.boxes):
            # 获取类别
            class_id = int(box.cls)
            class_name = self.model.names[class_id]
            
            # 如果提供了项目类别，进行映射
            if project_classes and class_name not in project_classes:
                continue
            
            # 获取边界框坐标
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf)
            
            # 转换为Label Studio格式（百分比，左上角原点）
            x = (x1 / img_width) * 100
            y = (y1 / img_height) * 100
            width = ((x2 - x1) / img_width) * 100
            height = ((y2 - y1) / img_height) * 100
            
            prediction = {
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "value": {
                    "rectanglelabels": [class_name],
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "width": round(width, 2),
                    "height": round(height, 2)
                },
                "score": round(confidence, 4)
            }
            predictions.append(prediction)
        
        logger.debug(f"预测完成，发现 {len(predictions)} 个目标")
        return predictions
    
    def get_info(self) -> Dict[str, Any]:
        """获取模型信息
        
        Returns:
            模型信息字典
        """
        if self.model is None:
            self.load()
        
        return {
            "model": self.model_path,
            "type": "ultralytics-yolov8",
            "classes": self.class_names,
            "conf_threshold": self.conf_threshold
        }
```

### Step 2: 创建ML Backend服务器

**文件:** Create `yolo_help/ml_backend/server.py`

```python
"""Label Studio ML Backend服务器"""

import os
import json
import base64
from typing import Dict, Any, List
from flask import Flask, request, jsonify
from loguru import logger

from .model import YOLOModel


class MLBackendServer:
    """ML Backend服务器"""
    
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25):
        """
        Args:
            model_path: 模型路径
            conf_threshold: 置信度阈值
        """
        self.model = YOLOModel(model_path, conf_threshold)
        self.project_classes = []
        
    def setup(self, config: Dict[str, Any]):
        """初始化配置
        
        Args:
            config: 配置字典，包含项目标签等信息
        """
        logger.info(f"初始化ML Backend配置: {config}")
        
        # 提取项目定义的类别
        if 'label_config' in config:
            self.project_classes = self._parse_label_config(config['label_config'])
            logger.info(f"项目类别: {self.project_classes}")
    
    def _parse_label_config(self, label_config: str) -> List[str]:
        """解析Label Studio标签配置
        
        Args:
            label_config: XML格式的标签配置
            
        Returns:
            类别名称列表
        """
        import xml.etree.ElementTree as ET
        
        try:
            root = ET.fromstring(label_config)
            labels = []
            
            # 查找所有Label标签
            for label in root.iter('Label'):
                value = label.get('value')
                if value:
                    labels.append(value)
            
            return labels
        except Exception as e:
            logger.warning(f"解析标签配置失败: {e}")
            return []
    
    def predict(self, tasks: List[Dict[str, Any]], context: Dict[str, Any] = None) -> List[Dict]:
        """执行预测
        
        Args:
            tasks: Label Studio任务列表
            context: 上下文信息
            
        Returns:
            预测结果列表
        """
        predictions = []
        
        for task in tasks:
            # 获取图片数据
            image_data = self._get_image_data(task)
            if image_data is None:
                predictions.append({"result": []})
                continue
            
            # 执行预测
            try:
                results = self.model.predict(image_data, self.project_classes)
                predictions.append({
                    "result": results,
                    "score": sum(r.get("score", 0) for r in results) / max(len(results), 1)
                })
            except Exception as e:
                logger.error(f"预测失败: {e}")
                predictions.append({"result": []})
        
        return predictions
    
    def _get_image_data(self, task: Dict[str, Any]) -> bytes:
        """从任务中提取图片数据
        
        Args:
            task: Label Studio任务
            
        Returns:
            图片二进制数据
        """
        # 方式1: 从data.image获取URL或base64
        image_data = task.get('data', {}).get('image', '')
        
        if image_data.startswith('data:image'):
            # Base64编码的图片
            base64_data = image_data.split(',')[1]
            return base64.b64decode(base64_data)
        elif image_data.startswith('http'):
            # URL，需要下载
            import requests
            response = requests.get(image_data)
            return response.content
        else:
            # 假设是文件路径
            if os.path.exists(image_data):
                with open(image_data, 'rb') as f:
                    return f.read()
        
        return None
    
    def health(self) -> Dict[str, Any]:
        """健康检查
        
        Returns:
            健康状态
        """
        return {
            "status": "UP",
            "model": self.model.get_info()
        }


def create_app(model_path: str = "yolov8n.pt", conf_threshold: float = 0.25) -> Flask:
    """创建Flask应用
    
    Args:
        model_path: 模型路径
        conf_threshold: 置信度阈值
        
    Returns:
        Flask应用实例
    """
    app = Flask(__name__)
    server = MLBackendServer(model_path, conf_threshold)
    
    @app.route('/health', methods=['GET'])
    def health():
        """健康检查端点"""
        return jsonify(server.health())
    
    @app.route('/setup', methods=['POST'])
    def setup():
        """初始化端点"""
        data = request.get_json()
        server.setup(data)
        return jsonify({"status": "ok"})
    
    @app.route('/predict', methods=['POST'])
    def predict():
        """预测端点"""
        data = request.get_json()
        tasks = data.get('tasks', [])
        context = data.get('context', {})
        
        predictions = server.predict(tasks, context)
        return jsonify(predictions)
    
    @app.route('/', methods=['GET'])
    def index():
        """首页"""
        return jsonify({
            "service": "YOLO ML Backend",
            "version": "0.1.0",
            "endpoints": ["/health", "/setup", "/predict"]
        })
    
    # 启动时加载模型
    @app.before_request
    def load_model():
        if server.model.model is None:
            server.model.load()
    
    return app


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLO ML Backend Server')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='模型路径')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='置信度阈值')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='主机地址')
    parser.add_argument('--port', type=int, default=9090,
                       help='端口号')
    parser.add_argument('--debug', action='store_true',
                       help='调试模式')
    
    args = parser.parse_args()
    
    app = create_app(args.model, args.conf)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()
```

### Step 3: 编写测试

**文件:** Create `tests/test_ml_backend.py`

```python
"""测试ML Backend"""

import json
import base64
import io
from PIL import Image
import pytest
from yolo_help.ml_backend.server import MLBackendServer, create_app
from yolo_help.ml_backend.model import YOLOModel


class TestYOLOModel:
    """测试YOLO模型封装"""
    
    def test_load_model(self):
        """测试加载模型"""
        model = YOLOModel("yolov8n.pt")
        model.load()
        
        assert model.model is not None
        assert len(model.class_names) > 0
    
    def test_predict(self):
        """测试预测"""
        # 创建一个测试图片
        img = Image.new('RGB', (640, 480), color='red')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_data = img_bytes.getvalue()
        
        model = YOLOModel("yolov8n.pt")
        predictions = model.predict(img_data)
        
        # 纯红色图片应该没有检测
        assert isinstance(predictions, list)


class TestMLBackendServer:
    """测试ML Backend服务器"""
    
    @pytest.fixture
    def client(self):
        """创建测试客户端"""
        app = create_app("yolov8n.pt")
        app.config['TESTING'] = True
        return app.test_client()
    
    def test_health_endpoint(self, client):
        """测试健康检查端点"""
        response = client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'UP'
        assert 'model' in data
    
    def test_index_endpoint(self, client):
        """测试首页端点"""
        response = client.get('/')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'service' in data
        assert 'endpoints' in data
    
    def test_setup_endpoint(self, client):
        """测试初始化端点"""
        config = {
            "label_config": '<View><RectangleLabels name="label"><Label value="cat"/><Label value="dog"/></RectangleLabels></View>'
        }
        response = client.post('/setup',
                              data=json.dumps(config),
                              content_type='application/json')
        assert response.status_code == 200
    
    def test_predict_endpoint(self, client):
        """测试预测端点"""
        # 创建测试图片
        img = Image.new('RGB', (640, 480), color='blue')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_base64 = base64.b64encode(img_bytes.getvalue()).decode()
        
        data = {
            "tasks": [
                {
                    "data": {
                        "image": f"data:image/png;base64,{img_base64}"
                    }
                }
            ]
        }
        
        response = client.post('/predict',
                              data=json.dumps(data),
                              content_type='application/json')
        assert response.status_code == 200
        
        predictions = json.loads(response.data)
        assert isinstance(predictions, list)
        assert len(predictions) == 1
```

### Step 4: 运行测试

**运行:**
```bash
pytest tests/test_ml_backend.py -v
```

**预期输出:**
```
tests/test_ml_backend.py::TestYOLOModel::test_load_model PASSED
tests/test_ml_backend.py::TestYOLOModel::test_predict PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_health_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_index_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_setup_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_predict_endpoint PASSED
```

### Step 5: 提交

```bash
git add yolo_help/ml_backend/ tests/test_ml_backend.py
git commit -m "feat: add ML Backend server for pre-labeling"
```

---

## Task 4: 训练模块

**目标:** 实现YOLOv8训练封装

### Step 1: 创建训练配置

**文件:** Create `yolo_help/training/config.py`

```python
"""训练配置管理"""

from pathlib import Path
from typing import Dict, Any, Optional
import yaml
from loguru import logger


class TrainingConfig:
    """训练配置"""
    
    # 默认配置
    DEFAULT_CONFIG = {
        'model': {
            'base_model': 'yolov8n.pt',
            'imgsz': 640,
        },
        'train': {
            'epochs': 100,
            'batch': 16,
            'workers': 8,
            'patience': 50,
            'lr0': 0.01,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0,
            'auto_augment': 'randaugment',
            'erasing': 0.4,
            'crop_fraction': 1.0,
        },
        'output': {
            'project': 'runs/train',
            'name': 'exp',
            'exist_ok': False,
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Args:
            config_path: 配置文件路径
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path:
            self.load(config_path)
    
    def load(self, config_path: str):
        """加载配置文件
        
        Args:
            config_path: 配置文件路径
        """
        path = Path(config_path)
        if not path.exists():
            logger.warning(f"配置文件不存在: {config_path}")
            return
        
        with open(path, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f)
        
        # 合并配置
        self._merge_config(self.config, user_config)
        logger.info(f"加载配置: {config_path}")
    
    def _merge_config(self, base: Dict, override: Dict):
        """递归合并配置
        
        Args:
            base: 基础配置
            override: 覆盖配置
        """
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项
        
        Args:
            key: 配置键（支持点号分隔，如'train.epochs'）
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """设置配置项
        
        Args:
            key: 配置键
            value: 配置值
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典
        
        Returns:
            配置字典
        """
        return self.config.copy()
    
    def save(self, config_path: str):
        """保存配置到文件
        
        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)
        
        logger.info(f"保存配置: {config_path}")
    
    def get_training_args(self) -> Dict[str, Any]:
        """获取训练参数
        
        Returns:
            训练参数字典
        """
        args = {}
        
        # 训练参数
        train_config = self.config.get('train', {})
        args.update(train_config)
        
        # 输出参数
        output_config = self.config.get('output', {})
        args.update(output_config)
        
        return args
```

### Step 2: 创建训练器

**文件:** Create `yolo_help/training/trainer.py`

```python
"""YOLO训练器"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Callable
from ultralytics import YOLO
from loguru import logger

from .config import TrainingConfig


class YOLOTrainer:
    """YOLO训练器"""
    
    def __init__(self, config: Optional[TrainingConfig] = None):
        """
        Args:
            config: 训练配置
        """
        self.config = config or TrainingConfig()
        self.model = None
        self.results = None
        
    def load_model(self, model_path: str = "yolov8n.pt"):
        """加载基础模型
        
        Args:
            model_path: 模型路径或名称
        """
        logger.info(f"加载基础模型: {model_path}")
        self.model = YOLO(model_path)
        
        # 打印模型信息
        model_info = self.model.info()
        logger.info(f"模型信息: {model_info}")
        
    def train(self, data_path: str, **kwargs) -> Any:
        """开始训练
        
        Args:
            data_path: 数据配置文件路径(data.yaml)
            **kwargs: 额外训练参数（覆盖配置）
            
        Returns:
            训练结果
        """
        if self.model is None:
            base_model = self.config.get('model.base_model', 'yolov8n.pt')
            self.load_model(base_model)
        
        # 获取训练参数
        train_args = self.config.get_training_args()
        
        # 覆盖参数
        train_args.update(kwargs)
        train_args['data'] = data_path
        
        # 图片尺寸
        imgsz = self.config.get('model.imgsz', 640)
        train_args['imgsz'] = imgsz
        
        logger.info(f"开始训练...")
        logger.info(f"数据集: {data_path}")
        logger.info(f"训练参数: {train_args}")
        
        # 执行训练
        self.results = self.model.train(**train_args)
        
        logger.success("训练完成!")
        self._log_results()
        
        return self.results
    
    def _log_results(self):
        """记录训练结果"""
        if self.results is None:
            return
        
        # 获取最佳模型路径
        best_path = Path(self.results.best)
        logger.info(f"最佳模型: {best_path}")
        
        # 获取指标
        if hasattr(self.results, 'results_dict'):
            metrics = self.results.results_dict
            logger.info("训练指标:")
            for key, value in metrics.items():
                logger.info(f"  {key}: {value}")
    
    def validate(self, model_path: Optional[str] = None) -> Dict[str, Any]:
        """验证模型
        
        Args:
            model_path: 模型路径（默认使用最佳模型）
            
        Returns:
            验证结果
        """
        if model_path is None:
            if self.results is None:
                raise ValueError("还没有训练结果，请指定模型路径")
            model_path = self.results.best
        
        logger.info(f"验证模型: {model_path}")
        model = YOLO(model_path)
        
        metrics = model.val()
        
        results = {
            'mAP50': metrics.box.map50,
            'mAP50-95': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr,
        }
        
        logger.info("验证结果:")
        for key, value in results.items():
            logger.info(f"  {key}: {value:.4f}")
        
        return results
    
    def export(self, format: str = "onnx", model_path: Optional[str] = None) -> str:
        """导出模型
        
        Args:
            format: 导出格式 ('onnx', 'torchscript', 'openvino', etc.)
            model_path: 模型路径（默认使用最佳模型）
            
        Returns:
            导出文件路径
        """
        if model_path is None:
            if self.results is None:
                raise ValueError("还没有训练结果，请指定模型路径")
            model_path = self.results.best
        
        logger.info(f"导出模型: {model_path} -> {format}")
        model = YOLO(model_path)
        
        export_path = model.export(format=format)
        
        logger.success(f"导出完成: {export_path}")
        return str(export_path)
    
    def predict(self, source: str, model_path: Optional[str] = None, **kwargs) -> Any:
        """推理预测
        
        Args:
            source: 图片路径或目录
            model_path: 模型路径（默认使用最佳模型）
            **kwargs: 推理参数
            
        Returns:
            预测结果
        """
        if model_path is None:
            if self.results is None:
                raise ValueError("还没有训练结果，请指定模型路径")
            model_path = self.results.best
        
        logger.info(f"推理: {source}")
        model = YOLO(model_path)
        
        results = model(source, **kwargs)
        
        return results


def train_model(data_path: str, config_path: Optional[str] = None, **kwargs) -> YOLOTrainer:
    """便捷函数：训练模型
    
    Args:
        data_path: 数据配置文件路径
        config_path: 训练配置文件路径
        **kwargs: 额外训练参数
        
    Returns:
        训练器实例
    """
    config = TrainingConfig(config_path)
    trainer = YOLOTrainer(config)
    trainer.train(data_path, **kwargs)
    return trainer
```

### Step 3: 编写测试

**文件:** Create `tests/test_trainer.py`

```python
"""测试训练器"""

import tempfile
from pathlib import Path
import pytest
import yaml

from yolo_help.training.trainer import YOLOTrainer, TrainingConfig


class TestTrainingConfig:
    """测试训练配置"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = TrainingConfig()
        
        assert config.get('model.base_model') == 'yolov8n.pt'
        assert config.get('train.epochs') == 100
        assert config.get('train.batch') == 16
    
    def test_load_config(self):
        """测试加载配置"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'model': {
                    'base_model': 'yolov8s.pt',
                    'imgsz': 320
                },
                'train': {
                    'epochs': 50,
                    'batch': 8
                }
            }, f)
            config_path = f.name
        
        config = TrainingConfig(config_path)
        
        assert config.get('model.base_model') == 'yolov8s.pt'
        assert config.get('model.imgsz') == 320
        assert config.get('train.epochs') == 50
        assert config.get('train.batch') == 8
        
        Path(config_path).unlink()
    
    def test_get_set_config(self):
        """测试获取和设置配置"""
        config = TrainingConfig()
        
        # 获取
        assert config.get('train.epochs') == 100
        assert config.get('nonexistent.key', 'default') == 'default'
        
        # 设置
        config.set('train.epochs', 200)
        assert config.get('train.epochs') == 200
        
        # 设置新键
        config.set('custom.key', 'value')
        assert config.get('custom.key') == 'value'


class TestYOLOTrainer:
    """测试YOLO训练器"""
    
    def test_load_model(self):
        """测试加载模型"""
        trainer = YOLOTrainer()
        trainer.load_model('yolov8n.pt')
        
        assert trainer.model is not None
    
    def test_config_access(self):
        """测试配置访问"""
        config = TrainingConfig()
        trainer = YOLOTrainer(config)
        
        assert trainer.config.get('model.imgsz') == 640
```

### Step 4: 运行测试

**运行:**
```bash
pytest tests/test_trainer.py -v
```

**预期输出:**
```
tests/test_trainer.py::TestTrainingConfig::test_default_config PASSED
tests/test_trainer.py::TestTrainingConfig::test_load_config PASSED
tests/test_trainer.py::TestTrainingConfig::test_get_set_config PASSED
tests/test_trainer.py::TestYOLOTrainer::test_load_model PASSED
tests/test_trainer.py::TestYOLOTrainer::test_config_access PASSED
```

### Step 5: 提交

```bash
git add yolo_help/training/ tests/test_trainer.py
git commit -m "feat: add training module with config and trainer"
```

---

## Task 5: CLI工具

**目标:** 创建统一的命令行界面

### Step 1: 创建CLI入口

**文件:** Create `yolo_help/cli.py`

```python
"""YOLO训练工具CLI"""

from pathlib import Path
from typing import Optional
import typer
from loguru import logger

from yolo_help.data.converter import convert_ls_to_yolo
from yolo_help.data.validator import validate_dataset
from yolo_help.training.trainer import YOLOTrainer, TrainingConfig
from yolo_help.utils.logger import setup_logger

app = typer.Typer(help="YOLO自定义训练工具", rich_markup_mode="rich")


@app.callback()
def callback(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="详细输出"),
    log_dir: str = typer.Option("logs", "--log-dir", help="日志目录")
):
    """YOLO训练工具"""
    level = "DEBUG" if verbose else "INFO"
    setup_logger(log_dir, level)


@app.command()
def convert(
    input: str = typer.Argument(..., help="Label Studio JSON文件路径"),
    output: str = typer.Option("./dataset", "--output", "-o", help="输出目录"),
    split: float = typer.Option(0.8, "--split", "-s", help="训练集比例(0-1)", min=0.0, max=1.0),
    validate: bool = typer.Option(True, "--validate/--no-validate", help="转换后验证")
):
    """转换Label Studio数据到YOLO格式"""
    logger.info(f"开始转换: {input} -> {output}")
    
    # 检查输入文件
    input_path = Path(input)
    if not input_path.exists():
        logger.error(f"输入文件不存在: {input}")
        raise typer.Exit(1)
    
    # 转换
    try:
        convert_ls_to_yolo(input, output, split)
        logger.success("转换完成!")
    except Exception as e:
        logger.error(f"转换失败: {e}")
        raise typer.Exit(1)
    
    # 验证
    if validate:
        logger.info("验证数据集...")
        if validate_dataset(output):
            logger.success("数据集验证通过!")
        else:
            logger.warning("数据集验证发现问题，请检查")


@app.command()
def train(
    data: str = typer.Argument(..., help="数据配置文件路径(data.yaml)"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="训练配置文件路径"),
    model: str = typer.Option("yolov8n.pt", "--model", "-m", help="基础模型"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="训练轮数"),
    batch: int = typer.Option(16, "--batch", "-b", help="批次大小"),
    imgsz: int = typer.Option(640, "--imgsz", "-i", help="图片尺寸"),
    workers: int = typer.Option(8, "--workers", "-w", help="数据加载线程数"),
    patience: int = typer.Option(50, "--patience", "-p", help="早停耐心值"),
    device: Optional[str] = typer.Option(None, "--device", "-d", help="设备(cpu/cuda/mps)"),
    project: str = typer.Option("runs/train", "--project", help="输出项目目录"),
    name: str = typer.Option("exp", "--name", "-n", help="实验名称"),
):
    """训练YOLO模型"""
    # 检查数据文件
    data_path = Path(data)
    if not data_path.exists():
        logger.error(f"数据配置文件不存在: {data}")
        raise typer.Exit(1)
    
    # 加载配置
    train_config = TrainingConfig(config)
    train_config.set('model.base_model', model)
    train_config.set('model.imgsz', imgsz)
    train_config.set('train.epochs', epochs)
    train_config.set('train.batch', batch)
    train_config.set('train.workers', workers)
    train_config.set('train.patience', patience)
    train_config.set('output.project', project)
    train_config.set('output.name', name)
    
    if device:
        train_config.set('train.device', device)
    
    # 训练
    trainer = YOLOTrainer(train_config)
    
    try:
        trainer.train(str(data_path))
        
        # 验证
        logger.info("验证模型...")
        trainer.validate()
        
        logger.success(f"训练完成! 最佳模型: {trainer.results.best}")
        
    except Exception as e:
        logger.error(f"训练失败: {e}")
        raise typer.Exit(1)


@app.command()
def ml_backend(
    model: str = typer.Option("yolov8n.pt", "--model", "-m", help="模型路径"),
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="主机地址"),
    port: int = typer.Option(9090, "--port", "-p", help="端口号"),
    conf: float = typer.Option(0.25, "--conf", "-c", help="置信度阈值"),
    debug: bool = typer.Option(False, "--debug", help="调试模式"),
):
    """启动Label Studio ML Backend预标注服务"""
    from yolo_help.ml_backend.server import create_app
    
    logger.info(f"启动ML Backend服务...")
    logger.info(f"模型: {model}")
    logger.info(f"地址: http://{host}:{port}")
    
    try:
        app = create_app(model, conf)
        app.run(host=host, port=port, debug=debug)
    except Exception as e:
        logger.error(f"服务启动失败: {e}")
        raise typer.Exit(1)


@app.command()
def predict(
    model: str = typer.Argument(..., help="模型路径"),
    source: str = typer.Argument(..., help="图片路径或目录"),
    conf: float = typer.Option(0.25, "--conf", "-c", help="置信度阈值"),
    save: bool = typer.Option(True, "--save/--no-save", help="保存结果"),
    show: bool = typer.Option(False, "--show", "-s", help="显示结果"),
):
    """使用训练好的模型进行推理"""
    from ultralytics import YOLO
    from PIL import Image
    
    # 检查模型
    model_path = Path(model)
    if not model_path.exists():
        logger.error(f"模型不存在: {model}")
        raise typer.Exit(1)
    
    # 检查数据源
    source_path = Path(source)
    if not source_path.exists():
        logger.error(f"数据源不存在: {source}")
        raise typer.Exit(1)
    
    logger.info(f"加载模型: {model}")
    yolo_model = YOLO(model)
    
    logger.info(f"推理: {source}")
    results = yolo_model(source, conf=conf, save=save, show=show)
    
    # 输出结果
    for i, result in enumerate(results):
        boxes = result.boxes
        if boxes is not None:
            logger.info(f"图片 {i+1}: 检测到 {len(boxes)} 个目标")
            for j, box in enumerate(boxes):
                class_id = int(box.cls)
                class_name = result.names[class_id]
                confidence = float(box.conf)
                logger.info(f"  {j+1}. {class_name}: {confidence:.2%}")
        else:
            logger.info(f"图片 {i+1}: 未检测到目标")
    
    if save:
        logger.success(f"结果已保存到: {source_path.parent / 'predict'}")


@app.command()
def validate(
    dataset: str = typer.Argument(..., help="数据集目录路径")
):
    """验证YOLO数据集格式"""
    dataset_path = Path(dataset)
    if not dataset_path.exists():
        logger.error(f"数据集不存在: {dataset}")
        raise typer.Exit(1)
    
    logger.info(f"验证数据集: {dataset}")
    
    if validate_dataset(dataset):
        logger.success("数据集验证通过!")
    else:
        logger.error("数据集验证失败，请检查错误信息")
        raise typer.Exit(1)


def main():
    """主函数"""
    app()


if __name__ == "__main__":
    main()
```

### Step 2: 更新 __main__.py

**文件:** Create `yolo_help/__main__.py`

```python
"""入口模块"""

from yolo_help.cli import main

if __name__ == "__main__":
    main()
```

### Step 3: 运行测试

**测试CLI帮助:**
```bash
python -m yolo_help --help
```

**预期输出:**
```
Usage: python -m yolo_help [OPTIONS] COMMAND [ARGS]...

  YOLO训练工具

Options:
  -v, --verbose        详细输出
  --log-dir TEXT       日志目录  [default: logs]
  --help               Show this message and exit.

Commands:
  convert     转换Label Studio数据到YOLO格式
  ml-backend  启动Label Studio ML Backend预标注服务
  predict     使用训练好的模型进行推理
  train       训练YOLO模型
  validate    验证YOLO数据集格式
```

### Step 4: 提交

```bash
git add yolo_help/cli.py yolo_help/__main__.py
git commit -m "feat: add unified CLI interface"
```

---

## Task 6: 测试和验证

**目标:** 编写集成测试和示例配置

### Step 1: 创建示例配置

**文件:** Create `configs/training.yaml`

```yaml
# 模型配置
model:
  base_model: yolov8n.pt  # 可选: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
  imgsz: 640

# 训练参数
train:
  epochs: 100
  batch: 16
  workers: 8
  patience: 50
  
  # 学习率
  lr0: 0.01
  lrf: 0.01
  
  # 优化器
  momentum: 0.937
  weight_decay: 0.0005
  
  # 数据增强
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
  degrees: 0.0
  translate: 0.1
  scale: 0.5
  flipud: 0.0
  fliplr: 0.5

# 输出配置
output:
  project: runs/train
  name: exp
  exist_ok: false
```

**文件:** Create `configs/ml_backend.yaml`

```yaml
# ML Backend配置
model:
  path: yolov8n.pt
  confidence_threshold: 0.25

server:
  host: 0.0.0.0
  port: 9090
  debug: false
```

### Step 2: 创建集成测试

**文件:** Create `tests/test_integration.py`

```python
"""集成测试"""

import json
import tempfile
from pathlib import Path
import pytest
import yaml


class TestIntegration:
    """集成测试"""
    
    @pytest.fixture
    def sample_dataset(self):
        """创建示例数据集结构"""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = Path(tmpdir) / "dataset"
            
            # 创建目录结构
            for split in ['train', 'val']:
                (dataset_dir / 'images' / split).mkdir(parents=True)
                (dataset_dir / 'labels' / split).mkdir(parents=True)
            
            # 创建data.yaml
            data_config = {
                'path': str(dataset_dir),
                'train': 'images/train',
                'val': 'images/val',
                'nc': 2,
                'names': {0: 'cat', 1: 'dog'}
            }
            
            with open(dataset_dir / 'data.yaml', 'w') as f:
                yaml.dump(data_config, f)
            
            yield dataset_dir
    
    @pytest.fixture
    def sample_ls_annotations(self):
        """创建示例Label Studio标注"""
        return [
            {
                "data": {
                    "image": "/data/images/cat_001.jpg"
                },
                "annotations": [
                    {
                        "result": [
                            {
                                "type": "rectanglelabels",
                                "original_width": 640,
                                "original_height": 480,
                                "value": {
                                    "x": 10.0,
                                    "y": 20.0,
                                    "width": 30.0,
                                    "height": 40.0,
                                    "rectanglelabels": ["cat"]
                                }
                            }
                        ]
                    }
                ]
            }
        ]
    
    def test_convert_and_validate(self, sample_ls_annotations):
        """测试转换和验证流程"""
        from yolo_help.data.converter import convert_ls_to_yolo
        from yolo_help.data.validator import validate_dataset
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # 保存标注文件
            ls_path = Path(tmpdir) / "annotations.json"
            with open(ls_path, 'w') as f:
                json.dump(sample_ls_annotations, f)
            
            output_dir = Path(tmpdir) / "dataset"
            
            # 转换
            convert_ls_to_yolo(str(ls_path), str(output_dir))
            
            # 验证
            assert validate_dataset(str(output_dir))
    
    def test_ml_backend_server(self):
        """测试ML Backend服务"""
        from yolo_help.ml_backend.server import create_app
        
        app = create_app("yolov8n.pt")
        client = app.test_client()
        
        # 测试健康检查
        response = client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'UP'
```

### Step 3: 更新README

**文件:** Modify `README.md`

```markdown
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
pip install -e ".[dev]"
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
```

### Step 4: 运行所有测试

**运行:**
```bash
pytest tests/ -v
```

**预期输出:**
```
tests/test_converter.py::TestLabelStudioConverter::test_load_annotations PASSED
tests/test_converter.py::TestLabelStudioConverter::test_extract_class_names PASSED
tests/test_converter.py::TestLabelStudioConverter::test_convert_bbox PASSED
tests/test_converter.py::TestLabelStudioConverter::test_convert_item PASSED
tests/test_integration.py::TestIntegration::test_convert_and_validate PASSED
tests/test_integration.py::TestIntegration::test_ml_backend_server PASSED
tests/test_ml_backend.py::TestYOLOModel::test_load_model PASSED
tests/test_ml_backend.py::TestYOLOModel::test_predict PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_health_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_index_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_setup_endpoint PASSED
tests/test_ml_backend.py::TestMLBackendServer::test_predict_endpoint PASSED
tests/test_trainer.py::TestTrainingConfig::test_default_config PASSED
tests/test_trainer.py::TestTrainingConfig::test_load_config PASSED
tests/test_trainer.py::TestTrainingConfig::test_get_set_config PASSED
tests/test_trainer.py::TestYOLOTrainer::test_load_model PASSED
tests/test_trainer.py::TestYOLOTrainer::test_config_access PASSED
```

### Step 5: 最终提交

```bash
git add configs/ tests/ README.md
git commit -m "feat: add configs, integration tests and documentation"
```

---

## 后续任务（可选）

完成上述任务后，可以进一步优化：

1. **预标注改进**
   - 支持批量预标注
   - 添加置信度筛选
   - 支持多模型集成

2. **训练优化**
   - 添加学习率调度可视化
   - 支持断点续训
   - 添加TensorBoard支持

3. **部署支持**
   - Docker化部署
   - 模型量化导出
   - API服务封装

---

**计划完成！** 🎉

准备执行这个计划吗？我可以使用 **executing-plans** 子技能按任务逐步实现。
