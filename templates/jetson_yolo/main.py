"""Jetson Orin Nano Super 上跑 YOLO11 - Ultralytics 高层 API.

依赖：pip install ultralytics
板端运行：
    python3 main.py --engine yolo11n.engine --source 0        # USB UVC
    python3 main.py --engine yolo11n.engine --source csi      # MIPI-CSI
    python3 main.py --engine yolo11n.engine --source rtsp://...
"""

import argparse
import time
import cv2
from ultralytics import YOLO


CSI_PIPELINE = (
    "nvarguscamerasrc sensor-id={sid} ! "
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
    "video/x-raw,format=BGR ! appsink drop=true sync=false"
)


def open_source(src: str):
    if src == "csi":
        return cv2.VideoCapture(CSI_PIPELINE.format(sid=0), cv2.CAP_GSTREAMER)
    if src.isdigit():
        return cv2.VideoCapture(int(src))
    return cv2.VideoCapture(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--save", default=None, help="保存输出视频")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.engine, task="detect")    # 自动识别 .engine

    cap = open_source(args.source)
    assert cap.isOpened(), f"open {args.source} failed"

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, fourcc, 30, (w, h))

    frame_cnt, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Ultralytics predict 已包含预处理 + 后处理 + 画框
        result = model.predict(frame, conf=args.conf, iou=args.iou,
                               imgsz=args.imgsz, verbose=False, device=0)[0]
        annotated = result.plot()

        frame_cnt += 1
        if frame_cnt % 60 == 0:
            fps = 60 / (time.time() - t0)
            t0 = time.time()
            print(f"[fps] {fps:.1f}")

        if writer:
            writer.write(annotated)
        if args.show:
            cv2.imshow("yolo", annotated)
            if cv2.waitKey(1) & 0xFF == 27:    # ESC 退出
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
