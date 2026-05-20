"""RK3588 RKNN YOLO11 实时检测.

依赖：python3-rknnlite2、opencv-python-headless
板端跑：python3 main.py --model model/yolo11n.rknn --source 0
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite

from postprocess import yolo11_decode, draw_boxes


CORE_MASK = {
    "0":     RKNNLite.NPU_CORE_0,
    "1":     RKNNLite.NPU_CORE_1,
    "2":     RKNNLite.NPU_CORE_2,
    "0_1":   RKNNLite.NPU_CORE_0_1,
    "0_1_2": RKNNLite.NPU_CORE_0_1_2,
    "auto":  RKNNLite.NPU_CORE_AUTO,
}


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(h * r), int(w * r)
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_shape[0] - nh) // 2
    bottom = new_shape[0] - nh - top
    left = (new_shape[1] - nw) // 2
    right = new_shape[1] - nw - left
    out = cv2.copyMakeBorder(img_r, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def load_labels(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0", help="video index 或 文件路径")
    ap.add_argument("--labels", default="coco_labels.txt")
    ap.add_argument("--cores", default="0_1_2", choices=list(CORE_MASK))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--save", default=None, help="保存输出视频路径")
    args = ap.parse_args()

    labels = load_labels(args.labels)
    print(f"[init] {len(labels)} classes")

    rknn = RKNNLite(verbose=False)
    assert rknn.load_rknn(args.model) == 0, "load_rknn failed"
    assert rknn.init_runtime(core_mask=CORE_MASK[args.cores]) == 0, "init_runtime failed"
    print(f"[init] SDK: {rknn.get_sdk_version()}")

    # 数据源
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    assert cap.isOpened(), f"open {args.source} failed"

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, fourcc, fps_src, (w, h))

    frame_cnt, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img_in, ratio, (pad_l, pad_t) = letterbox(frame, (args.imgsz, args.imgsz))
        img_in_rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
        outputs = rknn.inference(inputs=[img_in_rgb])
        boxes = yolo11_decode(outputs, args.imgsz, args.conf, args.iou,
                              ratio, pad_l, pad_t, n_classes=len(labels))
        draw_boxes(frame, boxes, labels)

        frame_cnt += 1
        if frame_cnt % 30 == 0:
            fps = 30 / (time.time() - t0)
            t0 = time.time()
            print(f"[fps] {fps:.1f}")
        cv2.putText(frame, f"FPS: {frame_cnt}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if writer is not None:
            writer.write(frame)
        # 板端默认无显示，注释 imshow
        # cv2.imshow("yolo", frame); cv2.waitKey(1)

    cap.release()
    if writer:
        writer.release()
    rknn.release()


if __name__ == "__main__":
    main()
