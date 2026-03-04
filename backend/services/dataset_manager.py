"""数据集管理服务"""

import os
import shutil
import json
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime
from dataclasses import dataclass, asdict, field


@dataclass
class DatasetInfo:
    """数据集信息"""

    id: str
    name: str
    path: str
    image_count: int = 0
    class_count: int = 0
    class_names: List[str] = field(default_factory=list)
    status: str = "uploaded"  # 'uploaded', 'converting', 'ready', 'error'
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""


class DatasetManager:
    """数据集管理器"""

    def __init__(self, base_dir: str = "datasets"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.metadata_file = self.base_dir / "metadata.json"
        self.datasets: Dict[str, DatasetInfo] = {}
        self._load_metadata()

    def _load_metadata(self):
        """加载元数据"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        # 处理旧数据格式
                        if "class_names" not in item:
                            item["class_names"] = []
                        dataset = DatasetInfo(**item)
                        self.datasets[dataset.id] = dataset
            except Exception as e:
                print(f"加载数据集元数据失败: {e}")

    def _save_metadata(self):
        """保存元数据"""
        try:
            data = [asdict(dataset) for dataset in self.datasets.values()]
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存数据集元数据失败: {e}")

    def create_dataset(self, name: str, source_file: Path) -> DatasetInfo:
        """创建新数据集"""
        dataset_id = (
            f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        dataset_dir = self.base_dir / dataset_id
        dataset_dir.mkdir(exist_ok=True)

        # 复制源文件
        dest_file = dataset_dir / "label_studio.json"
        shutil.copy(source_file, dest_file)

        # 解析数据集信息
        info = self._parse_dataset_info(dest_file)

        now = datetime.now().isoformat()
        dataset = DatasetInfo(
            id=dataset_id,
            name=name,
            path=str(dataset_dir),
            image_count=info.get("image_count", 0),
            class_count=info.get("class_count", 0),
            class_names=info.get("class_names", []),
            status="uploaded",
            error_message="",
            created_at=now,
            updated_at=now,
        )

        self.datasets[dataset_id] = dataset
        self._save_metadata()

        return dataset

    def _parse_dataset_info(self, json_file: Path) -> Dict[str, Any]:
        """解析数据集信息"""
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                image_count = len(data)
                # 提取所有类别
                classes = set()
                for item in data:
                    annotations = item.get("annotations", [])
                    for ann in annotations:
                        result = ann.get("result", [])
                        for r in result:
                            if "value" in r and "rectanglelabels" in r["value"]:
                                classes.update(r["value"]["rectanglelabels"])

                return {
                    "image_count": image_count,
                    "class_count": len(classes),
                    "class_names": sorted(list(classes)),
                }
        except Exception as e:
            print(f"解析数据集失败: {e}")

        return {"image_count": 0, "class_count": 0, "class_names": []}

    def get_all_datasets(self) -> List[DatasetInfo]:
        """获取所有数据集"""
        return list(self.datasets.values())

    def get_dataset(self, dataset_id: str) -> Optional[DatasetInfo]:
        """获取指定数据集"""
        return self.datasets.get(dataset_id)

    def update_status(self, dataset_id: str, status: str, error_message: str = ""):
        """更新数据集状态"""
        if dataset_id in self.datasets:
            self.datasets[dataset_id].status = status
            self.datasets[dataset_id].error_message = error_message
            self.datasets[dataset_id].updated_at = datetime.now().isoformat()
            self._save_metadata()

    def delete_dataset(self, dataset_id: str) -> bool:
        """删除数据集"""
        if dataset_id in self.datasets:
            try:
                dataset_dir = Path(self.datasets[dataset_id].path)
                if dataset_dir.exists():
                    shutil.rmtree(dataset_dir)
                del self.datasets[dataset_id]
                self._save_metadata()
                return True
            except Exception as e:
                print(f"删除数据集失败: {e}")
                return False
        return False

    def get_dataset_path(self, dataset_id: str) -> Optional[Path]:
        """获取数据集路径"""
        dataset = self.datasets.get(dataset_id)
        if dataset:
            return Path(dataset.path)
        return None


# 全局数据集管理器实例
dataset_manager = DatasetManager()
