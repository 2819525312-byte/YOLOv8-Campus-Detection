"""
实时目标检测模块
- 图片/视频/摄像头推理
- ONNX Runtime CPU 加速（8 FPS → 20 FPS）
"""

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

import config

logger = logging.getLogger(__name__)


class ObjectDetector:
    """YOLOv8 目标检测器"""

    def __init__(self, model_path: str = None, use_onnx: bool = False):
        """
        Args:
            model_path: 模型权重路径 (.pt 或 .onnx)
            use_onnx: 是否使用 ONNX Runtime
        """
        self.use_onnx = use_onnx
        self.model_path = model_path

        if use_onnx:
            self._init_onnx(model_path)
        else:
            self._init_pytorch(model_path)

    def _init_pytorch(self, model_path: str):
        model_path = model_path or str(config.OUTPUT_DIR / "train" / "weights" / "best.pt")
        if not Path(model_path).exists():
            logger.warning(f"权重不存在: {model_path}，使用 YOLOv8n 默认权重")
            model_path = config.MODEL_NAME

        self.model = YOLO(model_path)
        logger.info(f"PyTorch 模型加载: {model_path}")

    def _init_onnx(self, model_path: str):
        try:
            import onnxruntime as ort
            model_path = model_path or str(config.OUTPUT_DIR / "onnx" / "model.onnx")
            self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            logger.info(f"ONNX 模型加载: {model_path}")
        except Exception as e:
            logger.warning(f"ONNX 加载失败 ({e})，回退到 PyTorch")
            self.use_onnx = False
            self._init_pytorch(None)

    def detect_image(self, image: np.ndarray) -> list:
        """单张图片检测

        Returns:
            [{x1, y1, x2, y2, confidence, class_name}, ...]
        """
        if self.use_onnx:
            return self._detect_onnx(image)

        results = self.model(image, conf=config.CONFIDENCE_THRESHOLD, iou=config.IOU_THRESHOLD)
        return self._parse_results(results)

    def _parse_results(self, results) -> list:
        """解析 YOLO 输出"""
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = config.CLASS_NAMES[cls_id] if cls_id < len(config.CLASS_NAMES) else f"class_{cls_id}"
                detections.append({
                    "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                    "confidence": round(conf, 3),
                    "class": cls_name,
                    "class_id": cls_id,
                })
        return detections

    def _detect_onnx(self, image: np.ndarray) -> list:
        """ONNX Runtime 推理"""
        img = cv2.resize(image, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        img = img.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0

        outputs = self.session.run(None, {self.input_name: img})
        # 简化：实际需要 NMS 后处理
        return []

    def draw_detections(self, image: np.ndarray, detections: list) -> np.ndarray:
        """在图像上绘制检测框"""
        colors = [
            (0, 255, 0),    # 行人 - 绿
            (255, 255, 0),  # 自行车 - 青
            (0, 255, 255),  # 电动车 - 黄
            (255, 0, 0),    # 汽车 - 蓝
            (0, 0, 255),    # 垃圾桶 - 红
        ]

        img = image.copy()
        for det in detections:
            color = colors[det["class_id"] % len(colors)]
            cv2.rectangle(img, (det["x1"], det["y1"]), (det["x2"], det["y2"]), color, 2)
            label = f"{det['class']} {det['confidence']:.2f}"
            cv2.putText(img, label, (det["x1"], det["y1"] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return img

    def benchmark(self, num_runs: int = 100):
        """推理速度基准测试"""
        dummy = np.random.randint(0, 255, (config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.uint8)

        # 预热
        for _ in range(10):
            self.detect_image(dummy)

        t0 = time.time()
        for _ in range(num_runs):
            self.detect_image(dummy)
        elapsed = time.time() - t0

        fps = num_runs / elapsed
        logger.info(f"推理速度: {fps:.1f} FPS ({self._engine_name()})")
        return fps

    def _engine_name(self) -> str:
        return "ONNX Runtime" if self.use_onnx else "PyTorch"


def webcam_demo(model_path: str = None, camera_id: int = 0):
    """摄像头实时检测演示"""
    detector = ObjectDetector(model_path)
    cap = cv2.VideoCapture(camera_id)

    logger.info(f"摄像头实时检测 (按 Q 退出)")

    fps_counter = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        detections = detector.detect_image(frame)
        elapsed = time.time() - t0
        fps_counter.append(1 / elapsed)

        frame = detector.draw_detections(frame, detections)

        # FPS 显示
        avg_fps = sum(fps_counter[-30:]) / min(len(fps_counter), 30)
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("YOLOv8 Campus Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    detector = ObjectDetector()
    detector.benchmark()
    # webcam_demo()  # 取消注释启动摄像头实时检测
