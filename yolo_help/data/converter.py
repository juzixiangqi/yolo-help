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
        with open(json_path, "r", encoding="utf-8") as f:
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
            for annotation in item.get("annotations", []):
                for result in annotation.get("result", []):
                    if result.get("type") == "rectanglelabels":
                        labels = result.get("value", {}).get("rectanglelabels", [])
                        class_names.update(labels)

        self.class_names = sorted(list(class_names))
        logger.info(f"发现 {len(self.class_names)} 个类别: {self.class_names}")
        return self.class_names

    def convert_bbox(
        self, ls_bbox: Dict, img_width: int, img_height: int
    ) -> Tuple[float, ...]:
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
        x = ls_bbox["x"] / 100.0
        y = ls_bbox["y"] / 100.0
        width = ls_bbox["width"] / 100.0
        height = ls_bbox["height"] / 100.0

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
        img_path = item.get("data", {}).get("image", "")
        if not img_path:
            # 尝试从task_path获取
            img_path = item.get("task_path", "")

        img_name = Path(img_path).name

        # 解析图片尺寸
        img_width = (
            item.get("annotations", [{}])[0]
            .get("result", [{}])[0]
            .get("original_width", 1920)
        )
        img_height = (
            item.get("annotations", [{}])[0]
            .get("result", [{}])[0]
            .get("original_height", 1080)
        )

        yolo_lines = []

        for annotation in item.get("annotations", []):
            for result in annotation.get("result", []):
                if result.get("type") == "rectanglelabels":
                    # 获取标签
                    labels = result.get("value", {}).get("rectanglelabels", [])
                    if not labels:
                        continue

                    label = labels[0]
                    if label not in self.class_names:
                        continue

                    class_id = self.class_names.index(label)

                    # 转换边界框
                    bbox = result.get("value", {})
                    x_center, y_center, width, height = self.convert_bbox(
                        bbox, img_width, img_height
                    )

                    yolo_lines.append(
                        f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                    )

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
        images_dir = output_path / "images"
        labels_dir = output_path / "labels"

        for split in ["train", "val"]:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (labels_dir / split).mkdir(parents=True, exist_ok=True)

        # 转换所有标注
        total = len(annotations)
        train_count = int(total * split_ratio)

        for idx, item in enumerate(annotations):
            img_name, yolo_lines = self.convert_item(item)

            # 确定split
            split = "train" if idx < train_count else "val"

            # 保存YOLO格式标注
            label_name = Path(img_name).stem + ".txt"
            label_path = labels_dir / split / label_name

            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

            logger.debug(f"已转换: {img_name} -> {label_name}")

        # 生成data.yaml
        self._generate_data_yaml(output_path)

        logger.info(f"转换完成! 训练集: {train_count}, 验证集: {total - train_count}")

    def _generate_data_yaml(self, output_dir: Path):
        """生成YOLO数据配置文件"""
        data_config = {
            "path": str(output_dir.absolute()),
            "train": "images/train",
            "val": "images/val",
            "nc": len(self.class_names),
            "names": {i: name for i, name in enumerate(self.class_names)},
        }

        yaml_path = output_dir / "data.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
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
