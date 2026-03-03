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

    def predict(
        self, image_data: bytes, project_classes: List[str] = None
    ) -> List[Dict]:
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
                    "height": round(height, 2),
                },
                "score": round(confidence, 4),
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
            "conf_threshold": self.conf_threshold,
        }
