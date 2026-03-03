"""训练配置管理"""

import copy
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
from loguru import logger


class TrainingConfig:
    """训练配置"""

    # 默认配置
    DEFAULT_CONFIG = {
        "model": {
            "base_model": "yolov8n.pt",
            "imgsz": 640,
        },
        "train": {
            "epochs": 100,
            "batch": 16,
            "workers": 8,
            "patience": 50,
            "lr0": 0.01,
            "lrf": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.1,
            "box": 7.5,
            "cls": 0.5,
            "dfl": 1.5,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "degrees": 0.0,
            "translate": 0.1,
            "scale": 0.5,
            "shear": 0.0,
            "perspective": 0.0,
            "flipud": 0.0,
            "fliplr": 0.5,
            "mosaic": 1.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "auto_augment": "randaugment",
            "erasing": 0.4,
            "crop_fraction": 1.0,
        },
        "output": {
            "project": "runs/train",
            "name": "exp",
            "exist_ok": False,
        },
    }

    def __init__(self, config_path: Optional[str] = None):
        """
        Args:
            config_path: 配置文件路径
        """
        self.config = copy.deepcopy(self.DEFAULT_CONFIG)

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

        with open(path, "r", encoding="utf-8") as f:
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
        keys = key.split(".")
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
        keys = key.split(".")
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
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)

        logger.info(f"保存配置: {config_path}")

    def get_training_args(self) -> Dict[str, Any]:
        """获取训练参数

        Returns:
            训练参数字典
        """
        args = {}

        # 训练参数
        train_config = self.config.get("train", {})
        args.update(train_config)

        # 输出参数
        output_config = self.config.get("output", {})
        args.update(output_config)

        return args
