"""YOLO训练工具CLI"""

from pathlib import Path
from typing import Optional
import typer
from loguru import logger

from yolo_help.data.converter import convert_ls_to_yolo
from yolo_help.data.validator import validate_dataset
from yolo_help.training.trainer import YOLOTrainer, TrainingConfig
from yolo_help.utils.logger import setup_logger

app = typer.Typer(help="YOLO自定义训练工具", rich_markup_mode="rich")


@app.callback()
def callback(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="详细输出"),
    log_dir: str = typer.Option("logs", "--log-dir", help="日志目录"),
):
    """YOLO训练工具"""
    level = "DEBUG" if verbose else "INFO"
    setup_logger(log_dir, level)


@app.command()
def convert(
    input: str = typer.Argument(..., help="Label Studio JSON文件路径"),
    output: str = typer.Option("./dataset", "--output", "-o", help="输出目录"),
    split: float = typer.Option(
        0.8, "--split", "-s", help="训练集比例(0-1)", min=0.0, max=1.0
    ),
    validate: bool = typer.Option(True, "--validate/--no-validate", help="转换后验证"),
):
    """转换Label Studio数据到YOLO格式"""
    logger.info(f"开始转换: {input} -> {output}")

    # 检查输入文件
    input_path = Path(input)
    if not input_path.exists():
        logger.error(f"输入文件不存在: {input}")
        raise typer.Exit(1)

    # 转换
    try:
        convert_ls_to_yolo(input, output, split)
        logger.success("转换完成!")
    except Exception as e:
        logger.error(f"转换失败: {e}")
        raise typer.Exit(1)

    # 验证
    if validate:
        logger.info("验证数据集...")
        if validate_dataset(output):
            logger.success("数据集验证通过!")
        else:
            logger.warning("数据集验证发现问题，请检查")


@app.command()
def train(
    data: str = typer.Argument(..., help="数据配置文件路径(data.yaml)"),
    config: Optional[str] = typer.Option(
        None, "--config", "-c", help="训练配置文件路径"
    ),
    model: str = typer.Option("yolov8n.pt", "--model", "-m", help="基础模型"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="训练轮数"),
    batch: int = typer.Option(16, "--batch", "-b", help="批次大小"),
    imgsz: int = typer.Option(640, "--imgsz", "-i", help="图片尺寸"),
    workers: int = typer.Option(8, "--workers", "-w", help="数据加载线程数"),
    patience: int = typer.Option(50, "--patience", "-p", help="早停耐心值"),
    device: Optional[str] = typer.Option(
        None, "--device", "-d", help="设备(cpu/cuda/mps)"
    ),
    project: str = typer.Option("runs/train", "--project", help="输出项目目录"),
    name: str = typer.Option("exp", "--name", "-n", help="实验名称"),
):
    """训练YOLO模型"""
    # 检查数据文件
    data_path = Path(data)
    if not data_path.exists():
        logger.error(f"数据配置文件不存在: {data}")
        raise typer.Exit(1)

    # 加载配置
    train_config = TrainingConfig(config)
    train_config.set("model.base_model", model)
    train_config.set("model.imgsz", imgsz)
    train_config.set("train.epochs", epochs)
    train_config.set("train.batch", batch)
    train_config.set("train.workers", workers)
    train_config.set("train.patience", patience)
    train_config.set("output.project", project)
    train_config.set("output.name", name)

    if device:
        train_config.set("train.device", device)

    # 训练
    trainer = YOLOTrainer(train_config)

    try:
        trainer.train(str(data_path))

        # 验证
        logger.info("验证模型...")
        trainer.validate()

        logger.success(f"训练完成! 最佳模型: {trainer.results.best}")

    except Exception as e:
        logger.error(f"训练失败: {e}")
        raise typer.Exit(1)


@app.command()
def ml_backend(
    model: str = typer.Option("yolov8n.pt", "--model", "-m", help="模型路径"),
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="主机地址"),
    port: int = typer.Option(9090, "--port", "-p", help="端口号"),
    conf: float = typer.Option(0.25, "--conf", "-c", help="置信度阈值"),
    debug: bool = typer.Option(False, "--debug", help="调试模式"),
):
    """启动Label Studio ML Backend预标注服务"""
    from yolo_help.ml_backend.server import create_app

    logger.info(f"启动ML Backend服务...")
    logger.info(f"模型: {model}")
    logger.info(f"地址: http://{host}:{port}")

    try:
        flask_app = create_app(model, conf)
        flask_app.run(host=host, port=port, debug=debug)
    except Exception as e:
        logger.error(f"服务启动失败: {e}")
        raise typer.Exit(1)


@app.command()
def predict(
    model: str = typer.Argument(..., help="模型路径"),
    source: str = typer.Argument(..., help="图片路径或目录"),
    conf: float = typer.Option(0.25, "--conf", "-c", help="置信度阈值"),
    save: bool = typer.Option(True, "--save/--no-save", help="保存结果"),
    show: bool = typer.Option(False, "--show", "-s", help="显示结果"),
):
    """使用训练好的模型进行推理"""
    from ultralytics import YOLO
    from PIL import Image

    # 检查模型
    model_path = Path(model)
    if not model_path.exists():
        logger.error(f"模型不存在: {model}")
        raise typer.Exit(1)

    # 检查数据源
    source_path = Path(source)
    if not source_path.exists():
        logger.error(f"数据源不存在: {source}")
        raise typer.Exit(1)

    logger.info(f"加载模型: {model}")
    yolo_model = YOLO(model)

    logger.info(f"推理: {source}")
    results = yolo_model(source, conf=conf, save=save, show=show)

    # 输出结果
    for i, result in enumerate(results):
        boxes = result.boxes
        if boxes is not None:
            logger.info(f"图片 {i + 1}: 检测到 {len(boxes)} 个目标")
            for j, box in enumerate(boxes):
                class_id = int(box.cls)
                class_name = result.names[class_id]
                confidence = float(box.conf)
                logger.info(f"  {j + 1}. {class_name}: {confidence:.2%}")
        else:
            logger.info(f"图片 {i + 1}: 未检测到目标")

    if save:
        logger.success(f"结果已保存到: {source_path.parent / 'predict'}")


@app.command()
def validate(dataset: str = typer.Argument(..., help="数据集目录路径")):
    """验证YOLO数据集格式"""
    dataset_path = Path(dataset)
    if not dataset_path.exists():
        logger.error(f"数据集不存在: {dataset}")
        raise typer.Exit(1)

    logger.info(f"验证数据集: {dataset}")

    if validate_dataset(dataset):
        logger.success("数据集验证通过!")
    else:
        logger.error("数据集验证失败，请检查错误信息")
        raise typer.Exit(1)


def main():
    """主函数"""
    app()


if __name__ == "__main__":
    main()
