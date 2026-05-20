#!/usr/bin/env python3
"""adapters/rk3588_gst.py — RK3588 三线程 cv2/GStreamer pipeline.

R3 决策：非 NVIDIA 平台没有 Savant 等价物，必须自实现轻量 pipeline。
不是重写 DeepStream，仅做最小 capture/infer/render 三线程。

输出：生成可直接跑的 main.py + config.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


RK3588_MAIN_TEMPLATE = """\
\"\"\"RK3588 {task} pipeline (auto-vision 自动生成).
三线程 capture / infer / render，rknn-toolkit-lite2 推理.
\"\"\"

import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite

# 同目录后处理（可从 templates/rk3588_yolo/postprocess.py 复制）
from postprocess import yolo11_decode, draw_boxes


CORE_MASK = {{
    "0_1_2": RKNNLite.NPU_CORE_0_1_2,
    "0_1": RKNNLite.NPU_CORE_0_1,
    "0": RKNNLite.NPU_CORE_0,
    "auto": RKNNLite.NPU_CORE_AUTO,
}}


def letterbox(img, new_shape={imgsz}):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(h * r), int(w * r)
    img_r = cv2.resize(img, (nw, nh))
    canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    top = (new_shape - nh) // 2
    left = (new_shape - nw) // 2
    canvas[top:top+nh, left:left+nw] = img_r
    return canvas, r, (left, top)


def capture_worker(cap, q_in, stop):
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            stop.set(); break
        if q_in.full():
            try: q_in.get_nowait()
            except queue.Empty: pass
        q_in.put(frame)


def infer_worker(rknn, q_in, q_out, stop, conf, iou, labels):
    while not stop.is_set():
        try:
            frame = q_in.get(timeout=0.1)
        except queue.Empty:
            continue
        img_in, ratio, (pad_l, pad_t) = letterbox(frame, {imgsz})
        img_rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
        outputs = rknn.inference(inputs=[img_rgb])
        boxes = yolo11_decode(outputs, {imgsz}, conf, iou, ratio, pad_l, pad_t, len(labels))
        q_out.put((frame, boxes))


def render_worker(q_out, labels, stop, show):
    cnt, t0 = 0, time.time()
    while not stop.is_set():
        try:
            frame, boxes = q_out.get(timeout=0.5)
        except queue.Empty:
            continue
        draw_boxes(frame, boxes, labels)
        cnt += 1
        if cnt % 30 == 0:
            fps = 30 / (time.time() - t0); t0 = time.time()
            print(f"[fps] {{fps:.1f}}")
        if show:
            cv2.imshow("auto-vision", frame); cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--labels", default="labels.txt")
    ap.add_argument("--cores", default="{cores}")
    ap.add_argument("--conf", type=float, default={conf_th})
    ap.add_argument("--iou", type=float, default={iou_th})
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    labels = Path(args.labels).read_text().splitlines()
    rknn = RKNNLite()
    assert rknn.load_rknn(args.model) == 0
    assert rknn.init_runtime(core_mask=CORE_MASK[args.cores]) == 0

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    q_in, q_out = queue.Queue(maxsize=2), queue.Queue(maxsize=4)
    stop = threading.Event()
    threads = [
        threading.Thread(target=capture_worker, args=(cap, q_in, stop), daemon=True),
        threading.Thread(target=infer_worker, args=(rknn, q_in, q_out, stop, args.conf, args.iou, labels), daemon=True),
        threading.Thread(target=render_worker, args=(q_out, labels, stop, args.show), daemon=True),
    ]
    for t in threads: t.start()
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
    cap.release(); rknn.release()


if __name__ == "__main__":
    main()
"""


class RK3588GstAdapter:
    """RK3588 / RK3576 / RK3568 通用"""

    def __init__(self, platform: str, task: str, policy: dict):
        self.platform = platform
        self.task = task
        self.policy = policy

    def generate(self, output_dir: Path, model_filename: Optional[str] = None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cfg = self.policy
        content = RK3588_MAIN_TEMPLATE.format(
            task=self.task,
            imgsz=cfg.get("imgsz", 640),
            conf_th=cfg.get("conf_th", 0.25),
            iou_th=cfg.get("iou_th", 0.45),
            cores=cfg.get("npu_core_mask", "0_1_2").replace("NPU_CORE_", ""),
        )
        (output_dir / "main.py").write_text(content, encoding="utf-8")

        # 复制现成的 postprocess（来自 templates/rk3588_yolo/）
        from shutil import copyfile
        src_pp = Path(__file__).resolve().parents[1] / "templates" / "rk3588_yolo" / "postprocess.py"
        if src_pp.exists():
            copyfile(src_pp, output_dir / "postprocess.py")
        # labels.txt
        src_labels = Path(__file__).resolve().parents[1] / "templates" / "rk3588_yolo" / "coco_labels.txt"
        if src_labels.exists():
            copyfile(src_labels, output_dir / "labels.txt")

        (output_dir / "README.md").write_text(
            f"# RK3588 {self.task} (auto-vision 生成)\n\n"
            f"## 运行\n```bash\npython main.py --model your.rknn --source 11 --show\n```\n",
            encoding="utf-8",
        )
        print(f"[ok] RK3588 {self.task} 工程生成到 {output_dir}")
        return output_dir
