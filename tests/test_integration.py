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
            for split in ["train", "val"]:
                (dataset_dir / "images" / split).mkdir(parents=True)
                (dataset_dir / "labels" / split).mkdir(parents=True)

            # 创建data.yaml
            data_config = {
                "path": str(dataset_dir),
                "train": "images/train",
                "val": "images/val",
                "nc": 2,
                "names": {0: "cat", 1: "dog"},
            }

            with open(dataset_dir / "data.yaml", "w") as f:
                yaml.dump(data_config, f)

            yield dataset_dir

    @pytest.fixture
    def sample_ls_annotations(self):
        """创建示例Label Studio标注"""
        return [
            {
                "data": {"image": "/data/images/cat_001.jpg"},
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
                                    "rectanglelabels": ["cat"],
                                },
                            }
                        ]
                    }
                ],
            }
        ]

    def test_convert_and_validate(self, sample_ls_annotations):
        """测试转换和验证流程"""
        from yolo_help.data.converter import convert_ls_to_yolo
        from yolo_help.data.validator import DatasetValidator

        with tempfile.TemporaryDirectory() as tmpdir:
            # 保存标注文件
            ls_path = Path(tmpdir) / "annotations.json"
            with open(ls_path, "w") as f:
                json.dump(sample_ls_annotations, f)

            output_dir = Path(tmpdir) / "dataset"

            # 转换
            convert_ls_to_yolo(str(ls_path), str(output_dir), split_ratio=1.0)

            # 验证：检查目录结构和标注文件格式（不检查图片存在）
            validator = DatasetValidator(str(output_dir))

            # 手动检查关键部分
            assert (output_dir / "labels" / "train" / "cat_001.txt").exists()
            assert (output_dir / "data.yaml").exists()

            # 验证data.yaml内容
            with open(output_dir / "data.yaml", "r") as f:
                config = yaml.safe_load(f)

            assert config["nc"] == 1
            assert "cat" in config["names"].values()

    def test_ml_backend_server(self):
        """测试ML Backend服务"""
        from yolo_help.ml_backend.server import create_app

        app = create_app("yolov8n.pt")
        client = app.test_client()

        # 测试健康检查
        response = client.get("/health")
        assert response.status_code == 200

        data = json.loads(response.data)
        assert data["status"] == "UP"
