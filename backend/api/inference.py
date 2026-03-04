"""推理API"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from typing import List, Optional
from pydantic import BaseModel
from pathlib import Path
import shutil
import tempfile
from PIL import Image
import io
import base64

router = APIRouter(prefix="/api/inference", tags=["推理"])


class DetectionResult(BaseModel):
    """检测结果"""

    class_name: str
    confidence: float
    bbox: List[float]  # [x, y, width, height]


class InferenceResponse(BaseModel):
    """推理响应"""

    success: bool
    message: str
    detections: List[DetectionResult]
    image_base64: Optional[str] = None
    inference_time: float


@router.post("/predict", response_model=InferenceResponse)
async def predict(
    model_path: str = Form(...), conf: float = Form(0.25), file: UploadFile = File(...)
):
    """单图推理"""
    try:
        # 检查模型文件
        model_file = Path(model_path)
        if not model_file.exists():
            # 尝试在runs/train目录下查找
            runs_path = Path("runs/train")
            if runs_path.exists():
                for exp_dir in runs_path.glob("*/weights/best.pt"):
                    if exp_dir.exists():
                        model_file = exp_dir
                        break

        if not model_file.exists():
            raise HTTPException(status_code=404, detail=f"模型文件不存在: {model_path}")

        # 保存上传的图片
        temp_dir = Path(tempfile.mkdtemp())
        image_path = temp_dir / file.filename

        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 加载模型并进行推理
        from ultralytics import YOLO

        model = YOLO(str(model_file))
        results = model(str(image_path), conf=conf)

        # 解析结果
        detections = []
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    class_id = int(box.cls)
                    class_name = result.names[class_id]
                    confidence = float(box.conf)

                    # YOLO格式: [x_center, y_center, width, height] (归一化)
                    # 转换为: [x, y, width, height] (像素)
                    xywh = box.xywh[0].tolist()

                    detections.append(
                        DetectionResult(
                            class_name=class_name, confidence=confidence, bbox=xywh
                        )
                    )

        # 保存带标注的图片
        result_image_path = temp_dir / "result.jpg"
        result_plot = results[0].plot()
        Image.fromarray(result_plot).save(result_image_path)

        # 转换为base64
        with open(result_image_path, "rb") as img_file:
            image_base64 = base64.b64encode(img_file.read()).decode("utf-8")

        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)

        return InferenceResponse(
            success=True,
            message=f"检测到 {len(detections)} 个目标",
            detections=detections,
            image_base64=image_base64,
            inference_time=0.0,  # TODO: 添加实际推理时间
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")


@router.get("/models")
async def get_available_models():
    """获取可用的模型列表（包括训练输出的模型）"""
    models = []

    # 从config.yaml获取预训练模型
    from backend.services.config_manager import config_manager

    config_models = config_manager.get_models()
    for model in config_models:
        model_path = Path(model.path)
        if model_path.exists():
            models.append(
                {"name": model.name, "path": str(model.path), "type": "pretrained"}
            )

    # 扫描runs/train目录获取训练好的模型
    runs_dir = Path("runs/train")
    if runs_dir.exists():
        for exp_dir in runs_dir.iterdir():
            if exp_dir.is_dir():
                weights_dir = exp_dir / "weights"
                if weights_dir.exists():
                    best_pt = weights_dir / "best.pt"
                    if best_pt.exists():
                        models.append(
                            {
                                "name": f"训练模型: {exp_dir.name}",
                                "path": str(best_pt),
                                "type": "trained",
                            }
                        )

    return models
