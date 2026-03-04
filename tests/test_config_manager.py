"""配置管理器测试"""

import os
import pytest
import yaml
from pathlib import Path


class TestConfigManager:
    @pytest.fixture(autouse=True)
    def setup_teardown(self, tmp_path, monkeypatch):
        """测试前后的设置和清理"""
        # 保存原始工作目录
        self.original_cwd = os.getcwd()

        # 切换到临时目录
        os.chdir(tmp_path)

        # 导入并清除单例状态
        from backend.services.config_manager import ConfigManager

        monkeypatch.setattr(ConfigManager, "_instance", None)
        monkeypatch.setattr(ConfigManager, "_config", None)

        yield

        # 恢复原始工作目录
        os.chdir(self.original_cwd)

    def test_create_default_config(self):
        """测试自动创建默认配置"""
        from backend.services.config_manager import ConfigManager

        manager = ConfigManager()

        # 检查配置文件是否创建
        assert Path("config.yaml").exists()

        # 检查配置内容
        config = manager.get_config()
        assert len(config.models) == 5
        assert config.models[0].name == "YOLOv8n (Nano)"
        assert config.training_defaults.epochs == 100

    def test_load_existing_config(self):
        """测试加载已有配置"""
        # 创建自定义配置
        custom_config = {
            "models": [{"name": "自定义模型", "path": "custom/model.pt"}],
            "training_defaults": {"epochs": 50, "batch_size": 8},
            "inference_defaults": {"conf_threshold": 0.3},
            "system": {"api_port": 9000},
        }

        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(custom_config, f)

        from backend.services.config_manager import ConfigManager

        manager = ConfigManager()
        config = manager.get_config()

        assert len(config.models) == 1
        assert config.models[0].name == "自定义模型"
        assert config.training_defaults.epochs == 50
        assert config.system.api_port == 9000

    def test_get_models(self):
        """测试获取模型列表"""
        from backend.services.config_manager import ConfigManager, ModelConfig

        manager = ConfigManager()
        models = manager.get_models()

        assert isinstance(models, list)
        assert len(models) > 0
        assert isinstance(models[0], ModelConfig)

    def test_get_model_by_path(self):
        """测试根据路径获取模型"""
        from backend.services.config_manager import ConfigManager

        manager = ConfigManager()
        model = manager.get_model_by_path("models/yolov8n.pt")

        assert model is not None
        assert model.name == "YOLOv8n (Nano)"

    def test_reload_config(self):
        """测试重新加载配置"""
        from backend.services.config_manager import ConfigManager

        manager = ConfigManager()

        # 修改配置文件
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        config["models"].append({"name": "新模型", "path": "new/model.pt"})

        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f)

        # 重新加载
        manager.reload()
        new_config = manager.get_config()

        assert len(new_config.models) == 6
