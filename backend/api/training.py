"""训练任务API"""

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from typing import List, Optional
from pydantic import BaseModel

from services.training_manager import training_manager, TrainingStatus
from services.dataset_manager import dataset_manager

router = APIRouter(prefix="/api/training", tags=["训练"])


class TrainingConfigRequest(BaseModel):
    """训练配置请求"""

    model_path: str
    dataset_id: str
    epochs: int = 100
    batch: int = 16
    img_size: int = 640
    workers: int = 8
    patience: int = 50
    device: str = "auto"
    project: str = "runs/train"


class TrainingResponse(BaseModel):
    """训练响应"""

    id: str
    model_path: str
    dataset_id: str
    status: str
    metrics: dict
    created_at: str


class MetricsResponse(BaseModel):
    """指标响应"""

    epoch: int
    total_epochs: int
    box_loss: float
    cls_loss: float
    dfl_loss: float
    mAP50: float
    map50_95: float
    precision: float
    recall: float


@router.post("/start", response_model=TrainingResponse)
async def start_training(request: TrainingConfigRequest):
    """开始训练"""
    # 检查是否有正在运行的任务
    running_task = training_manager.get_running_task()
    if running_task:
        raise HTTPException(
            status_code=400, detail=f"已有正在运行的训练任务: {running_task.id}"
        )

    # 检查数据集是否存在
    dataset = dataset_manager.get_dataset(request.dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")

    # 检查数据集是否已转换
    if dataset.status != "ready":
        raise HTTPException(
            status_code=400, detail="数据集尚未转换为YOLO格式，请先执行转换"
        )

    # 创建训练任务
    config = {
        "epochs": request.epochs,
        "batch": request.batch,
        "img_size": request.img_size,
        "workers": request.workers,
        "patience": request.patience,
        "device": request.device,
        "project": request.project,
    }

    task = training_manager.create_task(
        model_path=request.model_path, dataset_id=request.dataset_id, config=config
    )

    # 开始训练
    success = training_manager.start_training(task.id)
    if not success:
        raise HTTPException(status_code=500, detail="启动训练失败")

    return TrainingResponse(
        id=task.id,
        model_path=task.model_path,
        dataset_id=task.dataset_id,
        status=task.status.value,
        metrics={},
        created_at=task.created_at,
    )


@router.post("/stop/{task_id}")
async def stop_training(task_id: str):
    """停止训练"""
    task = training_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    if task.status != TrainingStatus.RUNNING:
        raise HTTPException(status_code=400, detail="任务未在运行")

    success = training_manager.stop_training(task_id)
    if success:
        return {"message": "停止信号已发送"}
    else:
        raise HTTPException(status_code=500, detail="停止失败")


@router.get("/status/{task_id}")
async def get_training_status(task_id: str):
    """获取训练状态"""
    task = training_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    return {
        "id": task.id,
        "status": task.status.value,
        "metrics": {
            "epoch": task.metrics.epoch,
            "total_epochs": task.metrics.total_epochs,
            "box_loss": task.metrics.box_loss,
            "cls_loss": task.metrics.cls_loss,
            "dfl_loss": task.metrics.dfl_loss,
            "mAP50": task.metrics.mAP50,
            "map50_95": task.metrics.map50_95,
            "precision": task.metrics.precision,
            "recall": task.metrics.recall,
        },
        "error_message": task.error_message,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "completed_at": task.completed_at,
    }


@router.get("/tasks")
async def get_all_tasks():
    """获取所有训练任务"""
    tasks = training_manager.get_all_tasks()
    return [
        {
            "id": task.id,
            "model_path": task.model_path,
            "dataset_id": task.dataset_id,
            "status": task.status.value,
            "epoch": task.metrics.epoch,
            "total_epochs": task.metrics.total_epochs,
            "created_at": task.created_at,
            "completed_at": task.completed_at,
        }
        for task in tasks
    ]


@router.get("/running")
async def get_running_task():
    """获取正在运行的任务"""
    task = training_manager.get_running_task()
    if not task:
        return None

    return {
        "id": task.id,
        "status": task.status.value,
        "metrics": {
            "epoch": task.metrics.epoch,
            "total_epochs": task.metrics.total_epochs,
            "box_loss": task.metrics.box_loss,
            "cls_loss": task.metrics.cls_loss,
            "mAP50": task.metrics.mAP50,
            "map50_95": task.metrics.map50_95,
        },
    }


# WebSocket for real-time updates
@router.websocket("/ws/{task_id}")
async def training_websocket(websocket: WebSocket, task_id: str):
    """WebSocket实时训练数据"""
    await websocket.accept()

    task = training_manager.get_task(task_id)
    if not task:
        await websocket.close(code=4004, reason="任务不存在")
        return

    # 注册回调函数
    async def send_update(updated_task):
        if websocket.client_state.CONNECTED:
            await websocket.send_json(
                {
                    "type": "update",
                    "data": {
                        "id": updated_task.id,
                        "status": updated_task.status.value,
                        "metrics": {
                            "epoch": updated_task.metrics.epoch,
                            "total_epochs": updated_task.metrics.total_epochs,
                            "box_loss": updated_task.metrics.box_loss,
                            "cls_loss": updated_task.metrics.cls_loss,
                            "dfl_loss": updated_task.metrics.dfl_loss,
                            "mAP50": updated_task.metrics.mAP50,
                            "map50_95": updated_task.metrics.map50_95,
                            "precision": updated_task.metrics.precision,
                            "recall": updated_task.metrics.recall,
                        },
                    },
                }
            )

    training_manager.register_callback(task_id, send_update)

    try:
        # 发送初始数据
        await send_update(task)

        # 保持连接
        while True:
            # 接收客户端心跳
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket错误: {e}")
    finally:
        # 移除回调
        if task_id in training_manager.tasks:
            task = training_manager.tasks[task_id]
            if send_update in task._callbacks:
                task._callbacks.remove(send_update)
