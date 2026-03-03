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
            base_model = self.config.get("model.base_model", "yolov8n.pt")
            self.load_model(base_model)

        # 获取训练参数
        train_args = self.config.get_training_args()

        # 覆盖参数
        train_args.update(kwargs)
        train_args["data"] = data_path

        # 图片尺寸
        imgsz = self.config.get("model.imgsz", 640)
        train_args["imgsz"] = imgsz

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
        if hasattr(self.results, "results_dict"):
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
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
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


def train_model(
    data_path: str, config_path: Optional[str] = None, **kwargs
) -> YOLOTrainer:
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
