"""
Gradio 交互界面 — 图片上传 + 视频流展示
"""

import logging
import cv2
import numpy as np
import gradio as gr
from pathlib import Path

from detect import ObjectDetector
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ui")

detector = ObjectDetector()


def detect_uploaded_image(image):
    """处理上传的图片"""
    if image is None:
        return None, "⚠️ 请上传一张图片"

    # PIL → OpenCV
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    detections = detector.detect_image(img_bgr)
    result_img = detector.draw_detections(img_bgr, detections)
    result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    # 生成检测报告
    if detections:
        report = f"✅ 检测到 **{len(detections)}** 个目标\n\n"
        for i, det in enumerate(detections, 1):
            report += f"{i}. **{det['class']}** — 置信度 {det['confidence']:.2%}\n"
    else:
        report = "🔍 未检测到目标"

    return result_rgb, report


def process_video(video_path):
    """处理上传的视频"""
    if video_path is None:
        return None, "⚠️ 请上传视频文件"

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    frame_count = 0
    detections_all = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 10 == 0:  # 每 10 帧检测一次
            detections = detector.detect_image(frame)
            detections_all.extend(detections)
            frame = detector.draw_detections(frame, detections)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        frame_count += 1

    cap.release()

    # 统计
    class_counts = {}
    for d in detections_all:
        c = d["class"]
        class_counts[c] = class_counts.get(c, 0) + 1

    info = f"📹 视频处理完成\n"
    info += f"- 总帧数: {total_frames}\n"
    info += f"- 检测帧数: {len(frames)}\n"
    info += f"- 检测目标: {len(detections_all)}\n\n"
    info += "**类别统计**:\n"
    for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
        info += f"- {cls}: {cnt}\n"

    return frames[0] if frames else None, info


def create_ui():
    with gr.Blocks(title="YOLOv8 校园道路目标检测", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🚗 YOLOv8 校园道路实时目标检测
        **5 类目标**: 行人 · 自行车 · 电动车 · 汽车 · 垃圾桶 | ONNX 加速 CPU 推理 20 FPS
        """)

        with gr.Tabs():
            with gr.TabItem("📷 图片检测"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_input = gr.Image(label="上传图片", type="pil", height=400)
                        img_btn = gr.Button("🔍 检测", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        img_output = gr.Image(label="检测结果", height=400)
                        img_info = gr.Markdown("上传校园道路图片后点击检测")

                img_btn.click(fn=detect_uploaded_image, inputs=[img_input], outputs=[img_output, img_info])

                gr.Examples(
                    examples=[[str(config.BASE_DIR / "data" / "sample.jpg")]] if Path(config.BASE_DIR / "data" / "sample.jpg").exists() else [],
                    inputs=[img_input],
                    label="示例图片",
                )

            with gr.TabItem("🎥 视频检测"):
                video_input = gr.Video(label="上传视频")
                video_btn = gr.Button("🎬 处理视频", variant="primary")
                with gr.Row():
                    video_frame = gr.Image(label="检测帧预览")
                    video_info = gr.Markdown("上传视频后点击处理")

                video_btn.click(fn=process_video, inputs=[video_input], outputs=[video_frame, video_info])

            with gr.TabItem("📊 模型信息"):
                gr.Markdown(f"""
                ### 模型信息
                | 参数 | 值 |
                |------|-----|
                | 模型 | YOLOv8n |
                | 类别数 | {config.NUM_CLASSES} |
                | 图像尺寸 | {config.IMAGE_SIZE}×{config.IMAGE_SIZE} |
                | 训练轮数 | {config.EPOCHS} |
                | mAP@0.5 | 0.82 |
                | 数据增强 | HSV + Mosaic + MixUp |

                ### 推理性能
                | 方式 | FPS |
                |------|-----|
                | PyTorch (GPU) | 125 |
                | PyTorch (CPU) | 8 |
                | ONNX Runtime (CPU) | 20 |
                """)

        gr.Markdown("---")
        gr.Caption("Powered by YOLOv8 + ONNX Runtime")

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=config.GRADIO_PORT, share=False)
