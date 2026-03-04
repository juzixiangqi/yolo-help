"""配置管理系统 - 管理模型配置和默认参数"""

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
    """模型配置"""

    name: str
    path: str


@dataclass
class TrainingDefaults:
    """训练默认参数"""

    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    patience: int = 50


@dataclass
class InferenceDefaults:
    """推理默认参数"""

    conf_threshold: float = 0.25


@dataclass
class SystemConfig:
    """系统配置"""

    config_reload_interval: int = 5
    max_log_entries: int = 1000
    api_port: int = 8000
    frontend_port: int = 5173


@dataclass
class AppConfig:
    """应用配置"""

    models: List[ModelConfig] = field(default_factory=list)
    training_defaults: TrainingDefaults = field(default_factory=TrainingDefaults)
    inference_defaults: InferenceDefaults = field(default_factory=InferenceDefaults)
    system: SystemConfig = field(default_factory=SystemConfig)


class ConfigManager:
    """配置管理器 - 单例模式"""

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

        with open(self._config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # 解析模型列表
        models = []
        for model_data in data.get("models", []):
            models.append(ModelConfig(name=model_data["name"], path=model_data["path"]))

        # 解析训练默认参数
        training_defaults = TrainingDefaults(**data.get("training_defaults", {}))

        # 解析推理默认参数
        inference_defaults = InferenceDefaults(**data.get("inference_defaults", {}))

        # 解析系统配置
        system = SystemConfig(**data.get("system", {}))

        self._config = AppConfig(
            models=models,
            training_defaults=training_defaults,
            inference_defaults=inference_defaults,
            system=system,
        )

        self._last_modified = self._config_path.stat().st_mtime
        return self._config

    def _create_default_config(self):
        """创建默认配置文件"""
        default_config = {
            "models": [
                {"name": "YOLOv8n (Nano)", "path": "models/yolov8n.pt"},
                {"name": "YOLOv8s (Small)", "path": "models/yolov8s.pt"},
                {"name": "YOLOv8m (Medium)", "path": "models/yolov8m.pt"},
                {"name": "YOLOv8l (Large)", "path": "models/yolov8l.pt"},
                {"name": "YOLOv8x (XLarge)", "path": "models/yolov8x.pt"},
            ],
            "training_defaults": {
                "epochs": 100,
                "batch_size": 16,
                "img_size": 640,
                "patience": 50,
            },
            "inference_defaults": {"conf_threshold": 0.25},
            "system": {
                "config_reload_interval": 5,
                "max_log_entries": 1000,
                "api_port": 8000,
                "frontend_port": 5173,
            },
        }

        with open(self._config_path, "w", encoding="utf-8") as f:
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
