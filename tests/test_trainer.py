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

        assert config.get("model.base_model") == "yolov8n.pt"
        assert config.get("train.epochs") == 100
        assert config.get("train.batch") == 16

    def test_load_config(self):
        """测试加载配置"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "model": {"base_model": "yolov8s.pt", "imgsz": 320},
                    "train": {"epochs": 50, "batch": 8},
                },
                f,
            )
            config_path = f.name

        config = TrainingConfig(config_path)

        assert config.get("model.base_model") == "yolov8s.pt"
        assert config.get("model.imgsz") == 320
        assert config.get("train.epochs") == 50
        assert config.get("train.batch") == 8

        Path(config_path).unlink()

    def test_get_set_config(self):
        """测试获取和设置配置"""
        config = TrainingConfig()

        # 获取
        assert config.get("train.epochs") == 100
        assert config.get("nonexistent.key", "default") == "default"

        # 设置
        config.set("train.epochs", 200)
        assert config.get("train.epochs") == 200

        # 设置新键
        config.set("custom.key", "value")
        assert config.get("custom.key") == "value"


class TestYOLOTrainer:
    """测试YOLO训练器"""

    def test_load_model(self):
        """测试加载模型"""
        trainer = YOLOTrainer()
        trainer.load_model("yolov8n.pt")

        assert trainer.model is not None

    def test_config_access(self):
        """测试配置访问"""
        config = TrainingConfig()
        trainer = YOLOTrainer(config)

        assert trainer.config.get("model.imgsz") == 640
