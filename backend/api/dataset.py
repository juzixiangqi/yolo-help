"""数据集管理API"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from typing import List
from pydantic import BaseModel
import shutil
from pathlib import Path
import tempfile

from services.dataset_manager import dataset_manager

router = APIRouter(prefix="/api/datasets", tags=["数据集"])


class DatasetResponse(BaseModel):
    """数据集响应"""

    id: str
    name: str
    image_count: int
    class_count: int
    class_names: List[str]
    status: str
    created_at: str


class ConvertRequest(BaseModel):
    """转换请求"""

    dataset_id: str
    split: float = 0.8


class ConvertResponse(BaseModel):
    """转换响应"""

    message: str
    output_path: str
    train_count: int
    val_count: int


@router.get("", response_model=List[DatasetResponse])
async def get_datasets():
    """获取所有数据集"""
    datasets = dataset_manager.get_all_datasets()
    return [
        DatasetResponse(
            id=d.id,
            name=d.name,
            image_count=d.image_count,
            class_count=d.class_count,
            class_names=d.class_names,
            status=d.status,
            created_at=d.created_at,
        )
        for d in datasets
    ]


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """上传数据集文件"""
    try:
        # 检查文件类型
        if not file.filename.endswith(".json"):
            raise HTTPException(status_code=400, detail="仅支持JSON文件")

        # 创建临时文件
        temp_dir = Path(tempfile.mkdtemp())
        temp_path = temp_dir / file.filename

        # 保存上传的文件
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 提取数据集名称
        name = file.filename.replace(".json", "")

        # 创建数据集
        dataset = dataset_manager.create_dataset(name, temp_path)

        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)

        return {
            "message": "上传成功",
            "dataset": {
                "id": dataset.id,
                "name": dataset.name,
                "image_count": dataset.image_count,
                "class_count": dataset.class_count,
                "status": dataset.status,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")


@router.post("/convert", response_model=ConvertResponse)
async def convert_dataset(request: ConvertRequest):
    """转换Label Studio数据集为YOLO格式"""
    try:
        # 获取数据集
        dataset = dataset_manager.get_dataset(request.dataset_id)
        if not dataset:
            raise HTTPException(status_code=404, detail="数据集不存在")

        # 更新状态为转换中
        dataset_manager.update_status(request.dataset_id, "converting")

        # 获取输入文件路径
        input_path = Path(dataset.path) / "label_studio.json"
        output_path = Path(dataset.path) / "yolo"

        # 调用转换函数
        from yolo_help.data.converter import convert_ls_to_yolo

        convert_ls_to_yolo(str(input_path), str(output_path), request.split)

        # 统计转换后的文件数量
        train_images = list((output_path / "train" / "images").glob("*"))
        val_images = list((output_path / "val" / "images").glob("*"))

        # 更新状态为就绪
        dataset_manager.update_status(request.dataset_id, "ready")

        return ConvertResponse(
            message="转换成功",
            output_path=str(output_path),
            train_count=len(train_images),
            val_count=len(val_images),
        )
    except HTTPException:
        dataset_manager.update_status(request.dataset_id, "error", "转换请求处理失败")
        raise
    except Exception as e:
        dataset_manager.update_status(request.dataset_id, "error", str(e))
        raise HTTPException(status_code=500, detail=f"转换失败: {str(e)}")


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """删除数据集"""
    success = dataset_manager.delete_dataset(dataset_id)
    if success:
        return {"message": "删除成功"}
    else:
        raise HTTPException(status_code=404, detail="数据集不存在")


@router.get("/{dataset_id}")
async def get_dataset_detail(dataset_id: str):
    """获取数据集详情"""
    dataset = dataset_manager.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")

    return DatasetResponse(
        id=dataset.id,
        name=dataset.name,
        image_count=dataset.image_count,
        class_count=dataset.class_count,
        class_names=dataset.class_names,
        status=dataset.status,
        created_at=dataset.created_at,
    )
