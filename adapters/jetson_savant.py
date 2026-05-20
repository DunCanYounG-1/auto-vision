#!/usr/bin/env python3
"""adapters/jetson_savant.py — Jetson Orin Nano Super 适配器（走 Savant）.

codex 红线：Jetson 不复刻 DeepStream。
本 adapter 只做：
    1. 生成 Savant 兼容的 declarative YAML pipeline
    2. 给出 docker 运行命令
    3. 提供 fallback main.py（不依赖 Savant，仅用 ultralytics+TRT，给没装 Savant 的用户）

参考：https://github.com/insight-platform/Savant
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


SAVANT_PIPELINE_YAML = """\
# auto-vision 生成的 Savant pipeline（{task}）.
# 用法: docker pull ghcr.io/insight-platform/savant-deepstream:latest
# 详见 https://docs.savant-ai.io/

name: auto-vision-{task}

parameters:
  output_frame:
    codec: h264
  frame:
    geometry:
      width: 1280
      height: 720

pipeline:

  source:
    element: video-files
    properties:
      location: /opt/savant/data/   # 改成你的 RTSP / 视频路径

  elements:

  - element: nvinfer@detector
    name: detector
    model:
      remote:
        url: file:///opt/savant/models/{model_filename}
      format: onnx
      input:
        layer_name: images
        shape: [3, {imgsz}, {imgsz}]
        scale_factor: 0.00392156862
      output:
        layer_names: [output0]
        objects:
        - class_id: 0
          label: person
        # 完整 COCO labels 见 labels.txt

  - element: nvtracker
    name: tracker
    properties:
      tracker-config-file: /opt/savant/cfg/tracker_config.yml
      enable-batch-process: 1

  sink:
    element: console-sink
    properties:
      output-fps: True
"""


SAVANT_FALLBACK_MAIN = """\
\"\"\"Jetson {task} fallback (auto-vision, 不依赖 Savant).
用 ultralytics + TensorRT engine 推理.
正式生产建议走 Savant pipeline (savant.yml).
\"\"\"

import argparse
import time
import cv2
from ultralytics import YOLO


CSI_PIPELINE = (
    "nvarguscamerasrc sensor-id={{sid}} ! "
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
    "video/x-raw,format=BGR ! appsink drop=true sync=false"
)


def open_source(src):
    if src == "csi":
        return cv2.VideoCapture(CSI_PIPELINE.format(sid=0), cv2.CAP_GSTREAMER)
    if src.isdigit():
        return cv2.VideoCapture(int(src))
    return cv2.VideoCapture(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--conf", type=float, default={conf_th})
    ap.add_argument("--iou", type=float, default={iou_th})
    ap.add_argument("--imgsz", type=int, default={imgsz})
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.engine, task="detect")
    cap = open_source(args.source)
    cnt, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok: break
        r = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=0, verbose=False)[0]
        annotated = r.plot()
        cnt += 1
        if cnt % 60 == 0:
            fps = 60 / (time.time() - t0); t0 = time.time()
            print(f"[fps] {{fps:.1f}}")
        if args.show:
            cv2.imshow("auto-vision", annotated)
            if cv2.waitKey(1) & 0xFF == 27: break


if __name__ == "__main__":
    main()
"""


class JetsonSavantAdapter:

    def __init__(self, platform: str, task: str, policy: dict):
        self.platform = platform
        self.task = task
        self.policy = policy

    def generate(self, output_dir: Path, model_filename: Optional[str] = None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.policy

        # 1. Savant YAML
        yml_content = SAVANT_PIPELINE_YAML.format(
            task=self.task,
            imgsz=cfg.get("imgsz", 640),
            model_filename=model_filename or "yolo11m.onnx",
        )
        (output_dir / "savant.yml").write_text(yml_content, encoding="utf-8")

        # 2. fallback main.py（用 ultralytics + TRT engine）
        main_content = SAVANT_FALLBACK_MAIN.format(
            task=self.task,
            imgsz=cfg.get("imgsz", 640),
            conf_th=cfg.get("conf_th", 0.25),
            iou_th=cfg.get("iou_th", 0.45),
        )
        (output_dir / "main.py").write_text(main_content, encoding="utf-8")

        # 3. README
        (output_dir / "README.md").write_text(
            f"# Jetson Orin Nano Super {self.task} (auto-vision 生成)\n\n"
            f"## 两种运行方式\n\n"
            f"### A. Savant pipeline（生产推荐）\n"
            f"```bash\n"
            f"docker run --runtime=nvidia -v $PWD:/opt/savant "
            f"ghcr.io/insight-platform/savant-deepstream:latest "
            f"savant.yml\n"
            f"```\n\n"
            f"### B. Ultralytics + TRT engine fallback（开发原型）\n"
            f"```bash\n"
            f"# 板上先生成 engine：\n"
            f"yolo export model=yolo11m.pt format=engine half=True imgsz={cfg.get('imgsz', 640)} device=0\n"
            f"# 然后跑：\n"
            f"python main.py --engine yolo11m.engine --source csi --show\n"
            f"```\n",
            encoding="utf-8",
        )
        print(f"[ok] Jetson {self.task} 工程生成到 {output_dir} (含 savant.yml + main.py 双方案)")
        return output_dir
