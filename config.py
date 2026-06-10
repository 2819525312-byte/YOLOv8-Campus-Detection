"""
YOLOv8 校园道路目标检测 — 全局配置
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ========== 数据集配置 ==========
DATASET_YAML = "dataset.yaml"
IMAGE_SIZE = 640
BATCH_SIZE = 16
NUM_WORKERS = 4

# ========== 5 类目标 ==========
CLASS_NAMES = [
    "pedestrian",    # 行人
    "bicycle",       # 自行车
    "motorcycle",    # 电动车
    "car",           # 汽车
    "trash_can",     # 垃圾桶
]
NUM_CLASSES = len(CLASS_NAMES)

# ========== 数据增强 ==========
AUGMENT_CONFIG = {
    "hsv_h": 0.015,        # HSV 色调扰动
    "hsv_s": 0.7,          # HSV 饱和度
    "hsv_v": 0.4,          # HSV 明度
    "degrees": 10.0,       # 旋转角度
    "translate": 0.1,      # 平移
    "scale": 0.5,          # 缩放
    "shear": 2.0,          # 剪切
    "perspective": 0.0,    # 透视变换
    "flipud": 0.0,         # 上下翻转
    "fliplr": 0.5,         # 左右翻转 (50%)
    "mosaic": 1.0,         # Mosaic 拼接 (100%)
    "mixup": 0.1,          # MixUp 混合 (10%)
}

# ========== 训练参数 ==========
MODEL_NAME = "yolov8n.pt"  # 预训练权重
EPOCHS = 100
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.0005
MOMENTUM = 0.937
WARMUP_EPOCHS = 3.0
PATIENCE = 50              # 早停轮数

# ========== 推理 & ONNX ==========
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45
ONNX_OPSET = 12
ONNX_SIMPLIFY = True

# ========== Gradio ==========
GRADIO_PORT = 7860
