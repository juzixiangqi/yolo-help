"""测试ML Backend"""

import json
import base64
import io
from PIL import Image
import pytest
from yolo_help.ml_backend.server import MLBackendServer, create_app
from yolo_help.ml_backend.model import YOLOModel


class TestYOLOModel:
    """测试YOLO模型封装"""

    def test_load_model(self):
        """测试加载模型"""
        model = YOLOModel("yolov8n.pt")
        model.load()

        assert model.model is not None
        assert len(model.class_names) > 0

    def test_predict(self):
        """测试预测"""
        # 创建一个测试图片
        img = Image.new("RGB", (640, 480), color="red")
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        img_data = img_bytes.getvalue()

        model = YOLOModel("yolov8n.pt")
        predictions = model.predict(img_data)

        # 纯红色图片应该没有检测
        assert isinstance(predictions, list)


class TestMLBackendServer:
    """测试ML Backend服务器"""

    @pytest.fixture
    def client(self):
        """创建测试客户端"""
        app = create_app("yolov8n.pt")
        app.config["TESTING"] = True
        return app.test_client()

    def test_health_endpoint(self, client):
        """测试健康检查端点"""
        response = client.get("/health")
        assert response.status_code == 200

        data = json.loads(response.data)
        assert data["status"] == "UP"
        assert "model" in data

    def test_index_endpoint(self, client):
        """测试首页端点"""
        response = client.get("/")
        assert response.status_code == 200

        data = json.loads(response.data)
        assert "service" in data
        assert "endpoints" in data

    def test_setup_endpoint(self, client):
        """测试初始化端点"""
        config = {
            "label_config": '<View><RectangleLabels name="label"><Label value="cat"/><Label value="dog"/></RectangleLabels></View>'
        }
        response = client.post(
            "/setup", data=json.dumps(config), content_type="application/json"
        )
        assert response.status_code == 200

    def test_predict_endpoint(self, client):
        """测试预测端点"""
        # 创建测试图片
        img = Image.new("RGB", (640, 480), color="blue")
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        img_base64 = base64.b64encode(img_bytes.getvalue()).decode()

        data = {"tasks": [{"data": {"image": f"data:image/png;base64,{img_base64}"}}]}

        response = client.post(
            "/predict", data=json.dumps(data), content_type="application/json"
        )
        assert response.status_code == 200

        predictions = json.loads(response.data)
        assert isinstance(predictions, list)
        assert len(predictions) == 1
