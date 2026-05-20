#!/usr/bin/env python3
"""ocr_meter — OCR 读表 demo (两阶段 pipeline 闭环验证).

阶段1: YOLO detect 找 ROI（可选，提速）
阶段2: PP-OCR det+rec 读字
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SKILL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL_ROOT))

from algo.detection import Detector              # noqa
from algo.ocr import OCRPipeline                  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="pc")
    ap.add_argument("--source", required=True, help="image / video / 0")
    ap.add_argument("--roi-detector", default=None, help="先用 YOLO 找 ROI 再 OCR")
    ap.add_argument("--save-log", default=None)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    # 单图 / 视频
    if Path(args.source).exists() and not args.source.endswith((".mp4", ".avi", ".mov")):
        # 单图
        frames = [cv2.imread(args.source)]
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok: break
            frames.append(f)
        cap.release()

    ocr = OCRPipeline(platform=args.platform, config={"lang": "ch"})

    roi_det = None
    if args.roi_detector:
        roi_det = Detector(platform=args.platform,
                            config={"imgsz": 640, "model": "yolo11n"},
                            model_path=args.roi_detector)

    log_fp = open(args.save_log, "w", encoding="utf-8") if args.save_log else None

    for i, frame in enumerate(frames):
        # 可选 ROI 提速
        if roi_det is not None:
            dets = roi_det.predict(frame, conf=0.3)
            if len(dets.xyxy) > 0:
                # 取最大置信度的 ROI
                idx = np.argmax(dets.confidence) if dets.confidence is not None else 0
                x1, y1, x2, y2 = map(int, dets.xyxy[idx])
                roi = frame[y1:y2, x1:x2]
                result = ocr.predict(roi)
            else:
                result = ocr.predict(frame)
        else:
            result = ocr.predict(frame)

        texts = result.data.get("text", []) if result.data else []
        for j, text in enumerate(texts):
            print(f"[frame {i}] text #{j}: {text}")

        if log_fp:
            log_fp.write(json.dumps({"frame": i, "texts": texts}) + "\n")

        if args.show:
            for j, (xy, txt) in enumerate(zip(result.xyxy, texts)):
                x1, y1, x2, y2 = map(int, xy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, txt, (x1, max(0, y1 - 5)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.imshow("ocr_meter", frame)
            if cv2.waitKey(0 if len(frames) == 1 else 1) & 0xFF == 27:
                break

    if log_fp:
        log_fp.close()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
