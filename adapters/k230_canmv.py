#!/usr/bin/env python3
"""adapters/k230_canmv.py — K230 CanMV (MicroPython) 适配器.

特点：
    - CanMV 是 MicroPython 子集，部分 numpy 用 ulab
    - 用 nncase_runtime + media.camera + media.display API
    - 不能跑 BoxMOT（依赖 lap/scipy），tracker 走 ROICentroidTracker
"""

from __future__ import annotations

from pathlib import Path

from .maix_base import MaixBaseAdapter


CANMV_MAIN_TEMPLATE = """\
\"\"\"K230 CanMV {task} (auto-vision 自动生成).
target: {target_fps} FPS @ {imgsz}x{imgsz}
\"\"\"

import time
import nncase_runtime as nn
import ulab.numpy as np
from media.sensor import *
from media.display import *
from media.media import *

KMODEL_PATH = "/sdcard/{model_filename}"
IMG_SIZE = {imgsz}
CONF_TH = {conf_th}
IOU_TH = {iou_th}
TARGET_FPS = {target_fps}

def init_camera():
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    sensor.set_framesize(width=640, height=480)
    sensor.run()


def init_kpu():
    kpu = nn.kpu()
    kpu.load_kmodel(KMODEL_PATH)
    return kpu


def preprocess(img, in_w, in_h):
    img_r = img.resize(in_w, in_h)
    data = img_r.to_numpy_ref()
    return data.transpose((2, 0, 1)).reshape((1, 3, in_h, in_w)).astype(np.uint8)


def main():
    init_camera()
    Display.init(Display.LT9611, to_ide=True)
    kpu = init_kpu()
    frame_cnt = 0
    t_start = time.ticks_ms()

    # 简化的 ROI Centroid tracker（不依赖 lap/scipy）
    tracks = {{}}   # id -> (xyxy, lost)
    next_id = 1
    iou_th = {iou_th}

    while True:
        img = sensor.snapshot()
        data = preprocess(img, IMG_SIZE, IMG_SIZE)
        kpu.set_input_tensor(0, nn.from_numpy(data))
        kpu.run()
        # 后处理在 postprocess.py（用户补全或拷贝 templates/k230_canmv_yolo/postprocess.py）
        # outputs = [kpu.get_output_tensor(i) for i in range(kpu.outputs_size())]
        # boxes = postprocess(outputs)

        Display.show_image(img)
        frame_cnt += 1
        if frame_cnt % 30 == 0:
            now = time.ticks_ms()
            fps = 30 * 1000 / (now - t_start)
            t_start = now
            print("FPS:", fps)


if __name__ == "__main__":
    main()
"""


class K230CanMVAdapter(MaixBaseAdapter):

    def _model_format(self):
        return "kmodel"

    def _template_dir(self):
        return Path(__file__).resolve().parents[1] / "templates" / "k230_canmv_yolo"

    def render_main_py(self, output_dir: Path):
        cfg = self.policy
        content = CANMV_MAIN_TEMPLATE.format(
            task=self.task,
            target_fps=cfg.get("target_fps", 15),
            imgsz=cfg.get("imgsz", 320),
            model_filename=cfg.get("model_filename", "yolo11n.kmodel"),
            conf_th=cfg.get("conf_th", 0.4),
            iou_th=cfg.get("iou_th", 0.45),
        )
        (output_dir / "main.py").write_text(content, encoding="utf-8")
