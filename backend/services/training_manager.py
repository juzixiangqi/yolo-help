"""训练任务管理服务"""

import uuid
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import queue


class TrainingStatus(Enum):
    """训练状态"""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class TrainingMetrics:
    """训练指标"""

    epoch: int = 0
    total_epochs: int = 0
    box_loss: float = 0.0
    cls_loss: float = 0.0
    dfl_loss: float = 0.0
    mAP50: float = 0.0
    map50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0


@dataclass
class TrainingTask:
    """训练任务"""

    id: str
    model_path: str
    dataset_id: str
    config: Dict[str, Any]
    status: TrainingStatus = TrainingStatus.PENDING
    metrics: TrainingMetrics = field(default_factory=TrainingMetrics)
    logs: List[str] = field(default_factory=list)
    error_message: str = ""
    created_at: str = ""
    started_at: str = ""
    completed_at: str = ""
    _thread: Optional[threading.Thread] = None
    _stop_event: Optional[threading.Event] = None
    _callbacks: List[Callable] = field(default_factory=list)


class TrainingManager:
    """训练管理器"""

    def __init__(self):
        self.tasks: Dict[str, TrainingTask] = {}
        self._lock = threading.Lock()

    def create_task(
        self, model_path: str, dataset_id: str, config: Dict[str, Any]
    ) -> TrainingTask:
        """创建训练任务"""
        task_id = str(uuid.uuid4())

        task = TrainingTask(
            id=task_id,
            model_path=model_path,
            dataset_id=dataset_id,
            config=config,
            status=TrainingStatus.PENDING,
            created_at=datetime.now().isoformat(),
        )

        with self._lock:
            self.tasks[task_id] = task

        return task

    def start_training(self, task_id: str) -> bool:
        """开始训练"""
        task = self.tasks.get(task_id)
        if not task:
            return False

        if task.status not in [TrainingStatus.PENDING, TrainingStatus.PAUSED]:
            return False

        task.status = TrainingStatus.RUNNING
        task.started_at = datetime.now().isoformat()
        task._stop_event = threading.Event()

        # 创建训练线程
        def train_worker():
            try:
                self._run_training(task)
            except Exception as e:
                task.status = TrainingStatus.FAILED
                task.error_message = str(e)
                self._notify_callbacks(task)

        task._thread = threading.Thread(target=train_worker)
        task._thread.start()

        self._notify_callbacks(task)
        return True

    def _run_training(self, task: TrainingTask):
        """运行训练（简化版模拟）"""
        from yolo_help.training.trainer import YOLOTrainer, TrainingConfig
        from services.dataset_manager import dataset_manager

        try:
            # 获取数据集路径
            dataset_path = dataset_manager.get_dataset_path(task.dataset_id)
            if not dataset_path:
                raise ValueError("数据集不存在")

            # 检查数据集是否已转换
            yolo_path = dataset_path / "yolo" / "data.yaml"
            if not yolo_path.exists():
                raise ValueError("数据集尚未转换为YOLO格式，请先执行转换")

            # 创建训练配置
            train_config = TrainingConfig()
            train_config.set("model.base_model", task.model_path)
            train_config.set("model.imgsz", task.config.get("img_size", 640))
            train_config.set("train.epochs", task.config.get("epochs", 100))
            train_config.set("train.batch", task.config.get("batch", 16))
            train_config.set("train.workers", task.config.get("workers", 8))
            train_config.set("train.patience", task.config.get("patience", 50))
            train_config.set("train.device", task.config.get("device", "auto"))
            train_config.set("output.project", task.config.get("project", "runs/train"))
            train_config.set("output.name", f"exp_{task.id[:8]}")

            # 创建训练器
            trainer = YOLOTrainer(train_config)

            # 设置回调函数来更新指标
            original_callback = trainer.callbacks.get("on_train_epoch_end")

            def on_epoch_end(trainer_obj):
                # 更新指标
                if hasattr(trainer_obj, "metrics"):
                    metrics = trainer_obj.metrics
                    task.metrics.epoch = metrics.get("epoch", 0)
                    task.metrics.total_epochs = task.config.get("epochs", 100)
                    task.metrics.box_loss = metrics.get("box_loss", 0)
                    task.metrics.cls_loss = metrics.get("cls_loss", 0)
                    task.metrics.dfl_loss = metrics.get("dfl_loss", 0)
                    task.metrics.mAP50 = metrics.get("metrics/mAP50(B)", 0)
                    task.metrics.map50_95 = metrics.get("metrics/map50_95(B)", 0)
                    task.metrics.precision = metrics.get("metrics/precision(B)", 0)
                    task.metrics.recall = metrics.get("metrics/recall(B)", 0)

                # 检查停止信号
                if task._stop_event and task._stop_event.is_set():
                    raise InterruptedError("训练被用户停止")

                self._notify_callbacks(task)

                # 调用原始回调
                if original_callback:
                    original_callback(trainer_obj)

            trainer.callbacks["on_train_epoch_end"] = on_epoch_end

            # 开始训练
            trainer.train(str(yolo_path))

            # 训练完成
            task.status = TrainingStatus.COMPLETED
            task.completed_at = datetime.now().isoformat()

        except InterruptedError:
            task.status = TrainingStatus.STOPPED
            task.completed_at = datetime.now().isoformat()
        except Exception as e:
            task.status = TrainingStatus.FAILED
            task.error_message = str(e)
            task.completed_at = datetime.now().isoformat()

        self._notify_callbacks(task)

    def stop_training(self, task_id: str) -> bool:
        """停止训练"""
        task = self.tasks.get(task_id)
        if not task:
            return False

        if task.status != TrainingStatus.RUNNING:
            return False

        if task._stop_event:
            task._stop_event.set()

        return True

    def get_task(self, task_id: str) -> Optional[TrainingTask]:
        """获取任务"""
        return self.tasks.get(task_id)

    def get_all_tasks(self) -> List[TrainingTask]:
        """获取所有任务"""
        return list(self.tasks.values())

    def get_running_task(self) -> Optional[TrainingTask]:
        """获取正在运行的任务"""
        for task in self.tasks.values():
            if task.status == TrainingStatus.RUNNING:
                return task
        return None

    def register_callback(self, task_id: str, callback: Callable):
        """注册任务状态回调"""
        task = self.tasks.get(task_id)
        if task:
            task._callbacks.append(callback)

    def _notify_callbacks(self, task: TrainingTask):
        """通知所有回调"""
        for callback in task._callbacks:
            try:
                callback(task)
            except Exception as e:
                print(f"回调执行失败: {e}")


# 全局训练管理器实例
training_manager = TrainingManager()
