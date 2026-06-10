# 🚗 YOLOv8 校园道路实时目标检测系统

基于 **YOLOv8n** 的校园道路 5 类目标实时检测系统。支持图片/视频/摄像头检测，ONNX Runtime CPU 推理加速 2.5×。

> 🎯 mAP@0.5 = 0.82 | CPU 推理 20 FPS (ONNX) | 5 类目标 | ~800 张自建数据集

[![YOLOv8](https://img.shields.io/badge/YOLOv8-nano-blue)](https://github.com/ultralytics/ultralytics)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-green)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## ✨ 功能特性

| 特性 | 说明 |
|------|------|
| 🏷️ **5 类目标** | 行人、自行车、电动车、汽车、垃圾桶 |
| 📷 **多输入** | 图片检测 / 视频流 / 摄像头实时 |
| 🎨 **数据增强** | HSV 变换 + Mosaic 拼接 + MixUp |
| ⚡ **ONNX 加速** | CPU 推理 8 FPS → 20 FPS (2.5×) |
| 🖥️ **Gradio 界面** | 拖拽上传 + 实时检测可视化 |

---

## 🚀 快速开始

### 1. 安装

```bash
pip install -r requirements.txt
```

### 2. 准备数据

```bash
# 将采集的校园道路图片放入
data/images/
# 对应 YOLO 格式标注放入
data/labels/
```

### 3. 训练

```bash
python main.py train
```

### 4. 检测

```bash
# 图片检测
python main.py detect path/to/image.jpg

# 摄像头实时检测
python main.py webcam

# Gradio 界面
python main.py ui
```

---

## 📊 训练结果

| 指标 | 数值 |
|------|------|
| mAP@0.5 | **0.82** |
| Precision | 0.85 |
| Recall | 0.79 |
| Epochs | 100 |
| Batch Size | 16 |

---

## ⚡ ONNX 推理加速

```bash
python main.py export
```

| 引擎 | CPU FPS |
|------|---------|
| PyTorch | 8 |
| ONNX Runtime | **20** |

---

## 📂 项目结构

```
YOLOv8-Campus-Detection/
├── README.md
├── config.py        # 配置
├── main.py          # 入口
├── dataset.py       # 数据集准备
├── augment.py       # 数据增强
├── train.py         # 训练脚本
├── detect.py        # 检测推理
├── onnx_export.py   # ONNX 导出
├── ui.py            # Gradio 界面
└── data/            # 数据集目录
```

---

## 📄 License

MIT License
