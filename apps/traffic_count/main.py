#!/usr/bin/env python3
"""traffic_count — 车流统计完整 app（验证 auto-vision 框架闭环）.

使用：
    python main.py --platform pc --source video.mp4 --model yolo11n.pt
    python main.py --platform rk3588 --source 11 --model /home/rock/yolo11s.rknn

闭环验证（codex R3 验收）：
    algo.Detector + algo.Tracker + sv.LineZone（计数）+ runtime.AdaptiveScheduler
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# 把 skill 根目录加进 sys.path，便于 from algo / from runtime 等绝对导入
SKILL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL_ROOT))

from algo.detection import Detector                       # noqa: E402
from algo.tracking import Tracker                          # noqa: E402
from runtime.scheduler import AdaptiveScheduler            # noqa: E402

try:
    import supervision as sv
    HAS_SV = True
except ImportError:
    HAS_SV = False


def open_source(src: str):
    if src.isdigit():
        return cv2.VideoCapture(int(src))
    if src == "csi":
        return cv2.VideoCapture(
            "nvarguscamerasrc sensor-id=0 ! "
            "'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' ! "
            "nvvidconv ! videoconvert ! video/x-raw,format=BGR ! appsink",
            cv2.CAP_GSTREAMER,
        )
    return cv2.VideoCapture(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="pc",
                    choices=["pc", "rk3588", "jetson_orin_nano_super",
                              "maixcam", "maixcam2", "k230"])
    ap.add_argument("--source", default="0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--target-fps", type=int, default=30)
    ap.add_argument("--line", default="0.0,0.55,1.0,0.55",
                    help="计数线 4 个归一化坐标 'x1,y1,x2,y2'")
    ap.add_argument("--classes", default="2,3,5,7", help="过滤类 id")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-log", default=None)
    args = ap.parse_args()

    classes_of_interest = [int(c) for c in args.classes.split(",")]

    # ============ 三件套 ============
    detector = Detector(platform=args.platform,
                        config={"imgsz": 640, "model": "yolo11n"},
                        model_path=args.model)
    tracker = Tracker(platform=args.platform,
                       config={"tracker": "bytetrack" if args.platform != "k230" else "roi_centroid"})
    scheduler = AdaptiveScheduler(target_fps=args.target_fps,
                                    imgsz_steps=(640, 480, 320))

    # ============ 数据源 ============
    cap = open_source(args.source)
    if not cap.isOpened():
        print(f"[fatal] open {args.source} fail", file=sys.stderr)
        return 1

    # ============ 计数线（supervision LineZone）============
    line_zone = None
    crossed_ids = set()
    count_up, count_down = 0, 0
    log_fp = open(args.save_log, "w", encoding="utf-8") if args.save_log else None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 跳帧策略：跳帧只推进 count，不污染 FPS
        if scheduler.should_skip():
            scheduler.report_frame_skipped()
            continue

        # 推理
        dets = detector.predict(frame, conf=args.conf, iou=args.iou)

        # 类别过滤
        if hasattr(dets, "class_id") and dets.class_id is not None:
            mask = np.isin(dets.class_id, classes_of_interest)
            if HAS_SV and isinstance(dets, sv.Detections):
                dets = dets[mask]
            else:
                # 兼容简化
                dets.xyxy = dets.xyxy[mask]
                if dets.confidence is not None: dets.confidence = dets.confidence[mask]
                if dets.class_id is not None: dets.class_id = dets.class_id[mask]

        # tracker
        tracked = tracker.update(dets, frame=frame)

        # LineZone 计数（用 supervision 现成功能）
        if HAS_SV and isinstance(tracked, sv.Detections):
            if line_zone is None:
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = [float(v) for v in args.line.split(",")]
                line_zone = sv.LineZone(
                    start=sv.Point(int(x1 * w), int(y1 * h)),
                    end=sv.Point(int(x2 * w), int(y2 * h)),
                )
            line_zone.trigger(tracked)
            count_up = line_zone.in_count
            count_down = line_zone.out_count

        # 可视化
        if args.show:
            if HAS_SV and isinstance(tracked, sv.Detections):
                ann = sv.BoxAnnotator(thickness=2)
                lab = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
                annotated = ann.annotate(scene=frame.copy(), detections=tracked)
                labels = [f"#{tid} cls={cls}" for tid, cls in zip(
                    tracked.tracker_id if tracked.tracker_id is not None else [-1]*len(tracked),
                    tracked.class_id if tracked.class_id is not None else [-1]*len(tracked),
                )]
                annotated = lab.annotate(scene=annotated, detections=tracked, labels=labels)
                if line_zone is not None:
                    cv2.line(annotated,
                              (line_zone.vector.start.x, line_zone.vector.start.y),
                              (line_zone.vector.end.x, line_zone.vector.end.y),
                              (0, 255, 255), 3)
                cv2.putText(annotated, f"UP {count_up}  DOWN {count_down}",
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                annotated = frame
            cv2.imshow("traffic_count", annotated)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # log
        if log_fp:
            log_fp.write(json.dumps({
                "frame": scheduler.state.frame_count,
                "fps_ewma": scheduler.state.fps_ewma,
                "count_up": count_up,
                "count_down": count_down,
                "imgsz": scheduler.state.imgsz,
            }) + "\n")

        scheduler.report_frame_done()
        if scheduler.state.frame_count % 30 == 0:
            print(f"[stat] {scheduler.snapshot()}  UP={count_up} DOWN={count_down}")

    if log_fp:
        log_fp.close()
    cap.release()
    cv2.destroyAllWindows()
    if hasattr(detector, "close"):
        detector.close()
    print(f"\n[final] UP={count_up} DOWN={count_down}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
