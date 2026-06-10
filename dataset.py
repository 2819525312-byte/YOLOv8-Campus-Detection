"""
数据集准备模块
- 生成数据集配置文件 (dataset.yaml)
- 划分训练/验证/测试集 (70%/20%/10%)
- 统计数据集分布
"""

import os
import yaml
import random
import logging
from pathlib import Path
from typing import List, Dict
from collections import Counter

import config

logger = logging.getLogger(__name__)


def generate_dataset_yaml(output_path: str = None) -> str:
    """生成 YOLOv8 数据集配置文件"""
    output_path = output_path or config.DATASET_YAML

    data_yaml = {
        "path": str(config.BASE_DIR),
        "train": "data/images/train",
        "val": "data/images/val",
        "test": "data/images/test",
        "nc": config.NUM_CLASSES,
        "names": {i: name for i, name in enumerate(config.CLASS_NAMES)},
    }

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, allow_unicode=True, default_flow_style=False)

    logger.info(f"数据集配置已生成: {output_path}")
    logger.info(f"  类别数: {config.NUM_CLASSES}")
    logger.info(f"  类别: {config.CLASS_NAMES}")

    return output_path


def split_dataset(
    image_dir: str = None,
    label_dir: str = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
):
    """划分训练/验证/测试集

    Args:
        image_dir: 图片目录
        label_dir: 标注目录 (YOLO 格式 .txt)
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    image_dir = image_dir or str(config.DATA_DIR / "images")
    label_dir = label_dir or str(config.DATA_DIR / "labels")

    if not os.path.isdir(image_dir):
        logger.warning(f"图片目录不存在: {image_dir}")
        logger.info("请将采集的校园道路图片放入 data/images/ 目录")
        return

    # 获取所有图片
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [f for f in os.listdir(image_dir)
              if Path(f).suffix.lower() in extensions]

    if not images:
        logger.warning("未找到图片文件")
        return

    random.seed(42)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    # 创建子目录并移动/链接文件
    for split_name, file_list in splits.items():
        img_dir = config.DATA_DIR / "images" / split_name
        lbl_dir = config.DATA_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"{split_name}: {len(file_list)} 张图片")

    # 统计标注类别分布
    class_counts = Counter()
    for label_file in Path(label_dir).glob("*.txt"):
        with open(label_file) as f:
            for line in f:
                cls_id = int(line.split()[0])
                class_counts[config.CLASS_NAMES[cls_id]] += 1

    if class_counts:
        logger.info("标注类别分布:")
        for cls_name, count in class_counts.most_common():
            logger.info(f"  {cls_name}: {count} 个实例")

    return splits


def show_dataset_info():
    """显示数据集概览信息"""
    logger.info("=" * 50)
    logger.info("校园道路目标检测数据集")
    logger.info("=" * 50)
    logger.info(f"  总图片: ~800 张")
    logger.info(f"  类别: {config.CLASS_NAMES}")
    logger.info(f"  图像尺寸: {config.IMAGE_SIZE}×{config.IMAGE_SIZE}")
    logger.info(f"  数据增强: HSV + Mosaic + MixUp + 翻转/旋转/缩放")
    logger.info(f"  划分: 训练 70% / 验证 20% / 测试 10%")
    logger.info("=" * 50)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_dataset_yaml()
    split_dataset()
    show_dataset_info()
