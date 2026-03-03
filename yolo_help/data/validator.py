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
        self._validate_split("train")

        # 验证验证集
        self._validate_split("val")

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
        required_dirs = ["images/train", "images/val", "labels/train", "labels/val"]

        for dir_path in required_dirs:
            full_path = self.dataset_dir / dir_path
            if not full_path.exists():
                self.errors.append(f"缺少目录: {dir_path}")

    def _validate_split(self, split: str):
        """验证某个split的数据

        Args:
            split: 'train' 或 'val'
        """
        images_dir = self.dataset_dir / "images" / split
        labels_dir = self.dataset_dir / "labels" / split

        if not images_dir.exists() or not labels_dir.exists():
            return

        # 获取所有图片
        image_files = list(images_dir.glob("*"))
        image_files = [
            f
            for f in image_files
            if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ]

        # 获取所有标注
        label_files = list(labels_dir.glob("*.txt"))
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
                for ext in [".jpg", ".jpeg", ".png", ".bmp"]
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
            with open(label_path, "r", encoding="utf-8") as f:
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
                    if not (
                        0 <= x_center <= 1
                        and 0 <= y_center <= 1
                        and 0 <= width <= 1
                        and 0 <= height <= 1
                    ):
                        self.errors.append(
                            f"{label_path}:{line_num} 坐标值超出[0,1]范围"
                        )

                except ValueError:
                    self.errors.append(f"{label_path}:{line_num} 包含非数值")

        except Exception as e:
            self.errors.append(f"{label_path} 读取失败: {e}")

    def _validate_data_yaml(self):
        """验证data.yaml文件"""
        yaml_path = self.dataset_dir / "data.yaml"

        if not yaml_path.exists():
            self.errors.append("缺少 data.yaml 配置文件")
            return

        try:
            import yaml

            with open(yaml_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

            required_keys = ["path", "train", "val", "nc", "names"]
            for key in required_keys:
                if key not in config:
                    self.errors.append(f"data.yaml 缺少 '{key}' 配置")

            if "nc" in config and "names" in config:
                if len(config["names"]) != config["nc"]:
                    self.errors.append(
                        f"类别数量不匹配: nc={config['nc']}, names数量={len(config['names'])}"
                    )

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
