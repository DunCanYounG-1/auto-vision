"""K230 CanMV YOLO11n 摄像头实时检测（MicroPython 脚手架）.

板端运行：把整个目录复制到 SD /sdcard/，K230 自动加载 main.py。
注意：CanMV 是 MicroPython 子集，部分 numpy 用 ulab，不可直接用 PC 端 numpy 习惯。

参考：https://www.kendryte.com/k230_canmv/en/main/example/ai/YOLO_Battle.html
"""

import time
import os
import nncase_runtime as nn
import ulab.numpy as np

from media.sensor import *
from media.display import *
from media.media import *

from postprocess import yolo11_postprocess, draw_boxes


# ---------------- 配置 ----------------
KMODEL_PATH = "/sdcard/yolo11n.kmodel"
LABELS_PATH = "/sdcard/labels.txt"
IMG_SIZE = 320
CONF_TH = 0.4
IOU_TH = 0.45

# 显示尺寸（可与模型 imgsz 不同）
DISP_W, DISP_H = 640, 480


# ---------------- 初始化 ----------------
def load_labels(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def init_camera():
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    sensor.set_framesize(width=DISP_W, height=DISP_H)
    sensor.run()


def init_display():
    Display.init(Display.LT9611, to_ide=True)


def init_kpu():
    kpu = nn.kpu()
    kpu.load_kmodel(KMODEL_PATH)
    return kpu


# ---------------- 预处理 ----------------
def preprocess(img, in_w, in_h):
    """RGB565 → RGB888 → letterbox → CHW uint8 (KPU 接受 uint8 直接喂)"""
    # CanMV 的 img.resize() 内置 letterbox
    img_resized = img.resize(in_w, in_h)
    data = img_resized.to_numpy_ref()       # H, W, 3 uint8
    # HWC -> CHW
    data = data.transpose((2, 0, 1)).reshape((1, 3, in_h, in_w))
    return data.astype(np.uint8)


# ---------------- 主循环 ----------------
def main():
    labels = load_labels(LABELS_PATH)
    print(f"[init] {len(labels)} classes")

    init_camera()
    init_display()
    kpu = init_kpu()
    print("[init] KPU loaded")

    frame_cnt = 0
    t_start = time.ticks_ms()

    while True:
        img = sensor.snapshot()
        data = preprocess(img, IMG_SIZE, IMG_SIZE)
        kpu.set_input_tensor(0, nn.from_numpy(data))
        kpu.run()
        outputs = [kpu.get_output_tensor(i) for i in range(kpu.outputs_size())]
        # 后处理（CPU 跑）
        boxes = yolo11_postprocess(
            outputs, IMG_SIZE, DISP_W, DISP_H, CONF_TH, IOU_TH, len(labels)
        )
        draw_boxes(img, boxes, labels)

        # FPS
        frame_cnt += 1
        if frame_cnt % 30 == 0:
            t_now = time.ticks_ms()
            fps = 30 * 1000 / (t_now - t_start)
            t_start = t_now
            print(f"[fps] {fps:.1f}")

        Display.show_image(img)


if __name__ == "__main__":
    main()
