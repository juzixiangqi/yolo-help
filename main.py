import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt


def detect_image(image_path, model_path="yolov8n.pt", save_result=True):
    """
    对单张图片进行目标检测

    Args:
        image_path: 图片路径
        model_path: YOLO模型路径，默认使用yolov8n（nano轻量级）
        save_result: 是否保存结果图片
    """
    # 加载模型
    print(f"正在加载模型: {model_path}")
    model = YOLO(model_path)

    # 进行检测
    print(f"正在检测图片: {image_path}")
    results = model(image_path)

    # 显示结果
    result = results[0]

    # 打印检测到的物体
    print(f"\n检测到 {len(result.boxes)} 个目标:")
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls)
        class_name = result.names[class_id]
        confidence = float(box.conf)
        print(f"  {i + 1}. {class_name}: {confidence:.2%}")

    # 保存结果
    if save_result:
        output_path = Path(image_path).stem + "_result.jpg"
        result.save(filename=output_path)
        print(f"\n结果已保存到: {output_path}")

    # 使用matplotlib显示（不依赖cv2.imshow）
    plt.figure(figsize=(12, 8))
    plt.imshow(result.plot())
    plt.axis("off")
    plt.title("检测结果")
    plt.tight_layout()
    plt.show()

    return result


def detect_camera(model_path="yolov8n.pt", camera_id=0):
    """
    使用摄像头进行实时目标检测

    Args:
        model_path: YOLO模型路径
        camera_id: 摄像头ID，默认0
    """
    # 加载模型
    print(f"正在加载模型: {model_path}")
    model = YOLO(model_path)

    # 打开摄像头
    print(f"正在打开摄像头 {camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    print("按 'q' 键退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("错误：无法读取帧")
            break

        # 进行检测
        results = model(frame, verbose=False)
        result = results[0]

        # 绘制结果
        annotated_frame = result.plot()

        # 显示
        cv2.imshow("YOLO Detection", annotated_frame)

        # 按q退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("摄像头已关闭")


def main():
    parser = argparse.ArgumentParser(description="YOLO目标检测工具")
    parser.add_argument(
        "--mode",
        choices=["image", "camera"],
        default="image",
        help="检测模式：image（图片）或 camera（摄像头）",
    )
    parser.add_argument("--source", type=str, help="图片路径（image模式时使用）")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLO模型，可选：yolov8n.pt(轻量), yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt(精确)",
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="摄像头ID（camera模式时使用）"
    )

    args = parser.parse_args()

    if args.mode == "image":
        if not args.source:
            # 如果没有提供图片，创建一个示例
            print("未提供图片路径，准备创建示例...")
            print("提示：可以使用 --source 参数指定图片路径")
            print("\n示例命令:")
            print("  python main.py --mode image --source your_image.jpg")
            print("  python main.py --mode camera")
            return
        detect_image(args.source, args.model)
    else:
        detect_camera(args.model, args.camera)


if __name__ == "__main__":
    main()
