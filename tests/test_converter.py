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
            },
            {
                "data": {"image": "/data/images/dog_001.jpg"},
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
                                    "rectanglelabels": ["dog"],
                                },
                            }
                        ]
                    }
                ],
            },
        ]

    def test_load_annotations(self, sample_annotations):
        """测试加载标注"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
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

        ls_bbox = {"x": 10.0, "y": 20.0, "width": 30.0, "height": 40.0}

        x_center, y_center, width, height = converter.convert_bbox(ls_bbox, 640, 480)

        # 验证转换结果
        assert x_center == 0.25  # 10 + 30/2 = 25% = 0.25
        assert y_center == 0.4  # 20 + 40/2 = 40% = 0.4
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
