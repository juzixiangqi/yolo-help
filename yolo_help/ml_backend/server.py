"""Label Studio ML Backend服务器"""

import os
import json
import base64
from typing import Dict, Any, List
from flask import Flask, request, jsonify
from loguru import logger

from .model import YOLOModel


class MLBackendServer:
    """ML Backend服务器"""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25):
        """
        Args:
            model_path: 模型路径
            conf_threshold: 置信度阈值
        """
        self.model = YOLOModel(model_path, conf_threshold)
        self.project_classes = []

    def setup(self, config: Dict[str, Any]):
        """初始化配置

        Args:
            config: 配置字典，包含项目标签等信息
        """
        logger.info(f"初始化ML Backend配置: {config}")

        # 提取项目定义的类别
        if "label_config" in config:
            self.project_classes = self._parse_label_config(config["label_config"])
            logger.info(f"项目类别: {self.project_classes}")

    def _parse_label_config(self, label_config: str) -> List[str]:
        """解析Label Studio标签配置

        Args:
            label_config: XML格式的标签配置

        Returns:
            类别名称列表
        """
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(label_config)
            labels = []

            # 查找所有Label标签
            for label in root.iter("Label"):
                value = label.get("value")
                if value:
                    labels.append(value)

            return labels
        except Exception as e:
            logger.warning(f"解析标签配置失败: {e}")
            return []

    def predict(
        self, tasks: List[Dict[str, Any]], context: Dict[str, Any] = None
    ) -> List[Dict]:
        """执行预测

        Args:
            tasks: Label Studio任务列表
            context: 上下文信息

        Returns:
            预测结果列表
        """
        predictions = []

        for task in tasks:
            # 获取图片数据
            image_data = self._get_image_data(task)
            if image_data is None:
                predictions.append({"result": []})
                continue

            # 执行预测
            try:
                results = self.model.predict(image_data, self.project_classes)
                predictions.append(
                    {
                        "result": results,
                        "score": sum(r.get("score", 0) for r in results)
                        / max(len(results), 1),
                    }
                )
            except Exception as e:
                logger.error(f"预测失败: {e}")
                predictions.append({"result": []})

        return predictions

    def _get_image_data(self, task: Dict[str, Any]) -> bytes:
        """从任务中提取图片数据

        Args:
            task: Label Studio任务

        Returns:
            图片二进制数据
        """
        # 方式1: 从data.image获取URL或base64
        image_data = task.get("data", {}).get("image", "")

        if image_data.startswith("data:image"):
            # Base64编码的图片
            base64_data = image_data.split(",")[1]
            return base64.b64decode(base64_data)
        elif image_data.startswith("http"):
            # URL，需要下载
            import requests

            response = requests.get(image_data)
            return response.content
        else:
            # 假设是文件路径
            if os.path.exists(image_data):
                with open(image_data, "rb") as f:
                    return f.read()

        return None

    def health(self) -> Dict[str, Any]:
        """健康检查

        Returns:
            健康状态
        """
        return {"status": "UP", "model": self.model.get_info()}


def create_app(model_path: str = "yolov8n.pt", conf_threshold: float = 0.25) -> Flask:
    """创建Flask应用

    Args:
        model_path: 模型路径
        conf_threshold: 置信度阈值

    Returns:
        Flask应用实例
    """
    app = Flask(__name__)
    server = MLBackendServer(model_path, conf_threshold)

    @app.route("/health", methods=["GET"])
    def health():
        """健康检查端点"""
        return jsonify(server.health())

    @app.route("/setup", methods=["POST"])
    def setup():
        """初始化端点"""
        data = request.get_json()
        server.setup(data)
        return jsonify({"status": "ok"})

    @app.route("/predict", methods=["POST"])
    def predict():
        """预测端点"""
        data = request.get_json()
        tasks = data.get("tasks", [])
        context = data.get("context", {})

        predictions = server.predict(tasks, context)
        return jsonify(predictions)

    @app.route("/", methods=["GET"])
    def index():
        """首页"""
        return jsonify(
            {
                "service": "YOLO ML Backend",
                "version": "0.1.0",
                "endpoints": ["/health", "/setup", "/predict"],
            }
        )

    # 启动时加载模型
    @app.before_request
    def load_model():
        if server.model.model is None:
            server.model.load()

    return app


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="YOLO ML Backend Server")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="模型路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="主机地址")
    parser.add_argument("--port", type=int, default=9090, help="端口号")
    parser.add_argument("--debug", action="store_true", help="调试模式")

    args = parser.parse_args()

    app = create_app(args.model, args.conf)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
