"""配置管理API"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
from pydantic import BaseModel

from services.config_manager import config_manager, ModelConfig

router = APIRouter(prefix="/api/config", tags=["配置"])


class ModelResponse(BaseModel):
    """模型响应"""

    name: str
    path: str
    is_default: bool = False


class ConfigResponse(BaseModel):
    """配置响应"""

    models: List[ModelResponse]
    training_defaults: Dict[str, Any]
    inference_defaults: Dict[str, Any]


@router.get("/models", response_model=List[ModelResponse])
async def get_models():
    """获取模型列表"""
    models = config_manager.get_models()
    result = []

    for i, model in enumerate(models):
        result.append(
            ModelResponse(
                name=model.name,
                path=model.path,
                is_default=(i == 0),  # 第一个为默认
            )
        )

    return result


@router.post("/reload")
async def reload_config():
    """手动重新加载配置"""
    try:
        config_manager.reload()
        return {"message": "配置重新加载成功"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"配置加载失败: {str(e)}")


@router.get("/all", response_model=ConfigResponse)
async def get_all_config():
    """获取完整配置"""
    config = config_manager.get_config()

    models = []
    for i, model in enumerate(config.models):
        models.append(
            ModelResponse(name=model.name, path=model.path, is_default=(i == 0))
        )

    return ConfigResponse(
        models=models,
        training_defaults={
            "epochs": config.training_defaults.epochs,
            "batch_size": config.training_defaults.batch_size,
            "img_size": config.training_defaults.img_size,
            "patience": config.training_defaults.patience,
        },
        inference_defaults={"conf_threshold": config.inference_defaults.conf_threshold},
    )
