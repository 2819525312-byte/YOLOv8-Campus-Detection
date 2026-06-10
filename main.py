"""
YOLOv8 校园道路目标检测 — 统一入口

用法:
  python main.py train         — 训练模型
  python main.py detect        — 图片/视频检测
  python main.py export        — 导出 ONNX
  python main.py benchmark     — 性能基准测试
  python main.py ui            — 启动 Gradio 界面
  python main.py webcam        — 摄像头实时检测
"""

import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("main")


def cmd_train():
    from train import train
    train()


def cmd_detect():
    from detect import ObjectDetector
    import cv2

    if len(sys.argv) > 2:
        image_path = sys.argv[2]
        detector = ObjectDetector()
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"无法读取图片: {image_path}")
            return
        detections = detector.detect_image(img)
        result = detector.draw_detections(img, detections)
        cv2.imshow("Detection", result)
        cv2.waitKey(0)

        for d in detections:
            logger.info(f"  {d['class']}: {d['confidence']:.2f} @ ({d['x1']},{d['y1']})-({d['x2']},{d['y2']})")
    else:
        logger.info("用法: python main.py detect <image_path>")


def cmd_export():
    from onnx_export import export_to_onnx, benchmark_comparison
    export_to_onnx()
    benchmark_comparison()


def cmd_benchmark():
    from detect import ObjectDetector
    pytorch = ObjectDetector(use_onnx=False)
    pytorch.benchmark()
    onnx = ObjectDetector(use_onnx=True)
    onnx.benchmark()


def cmd_ui():
    from ui import create_ui
    import config
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=config.GRADIO_PORT)


def cmd_webcam():
    from detect import webcam_demo
    webcam_demo()


USAGE = """
YOLOv8 校园道路目标检测系统

用法:
  python main.py train         — 训练模型
  python main.py detect <img>  — 图片检测
  python main.py export        — 导出 ONNX
  python main.py benchmark     — 性能基准测试
  python main.py ui            — Gradio 界面
  python main.py webcam        — 摄像头实时检测
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE)
    else:
        {
            "train": cmd_train,
            "detect": cmd_detect,
            "export": cmd_export,
            "benchmark": cmd_benchmark,
            "ui": cmd_ui,
            "webcam": cmd_webcam,
        }.get(sys.argv[1], lambda: print(f"未知命令\n{USAGE}"))()
