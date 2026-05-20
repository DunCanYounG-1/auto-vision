#!/usr/bin/env python3
"""face_gate — 人脸门禁完整 demo (P1-6).

闭环:
    1. 从摄像头/视频读帧
    2. FacePipeline.predict 检测 + 识别
    3. 命中 DB 内人 → log allow + 触发 relay
    4. 未命中 → log deny
    5. 同人 debounce_seconds 内不重复

用法:
    # 注册：用 enroll.py 提前把人脸 enroll 到 face_db.npz
    python apps/face_gate/enroll.py --name Alice --image alice.jpg --db face_db.npz

    # 跑门禁
    python apps/face_gate/main.py --source 0 --db face_db.npz --show
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SKILL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL_ROOT))

from algo.face_pipeline import FacePipeline, FaceDatabase    # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="pc",
                    choices=["pc", "rk3588", "jetson_orin_nano_super",
                              "maixcam", "maixcam2", "k230"])
    ap.add_argument("--source", default="0")
    ap.add_argument("--db", default="face_db.npz")
    ap.add_argument("--detect-conf", type=float, default=0.5)
    ap.add_argument("--rec-th", type=float, default=0.4)
    ap.add_argument("--debounce-s", type=float, default=3.0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    # 加载 DB
    db = FaceDatabase()
    if Path(args.db).exists():
        db.load(args.db)
        print(f"[init] 加载 {len(db.identities)} 个身份 from {args.db}")
    else:
        print(f"[warn] DB 不存在；只检测不识别。请先用 enroll.py 注册")

    pipe = FacePipeline(platform=args.platform, db=db,
                         config={"imgsz": 640})

    # 视频源
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[fatal] 无法打开 {args.source}", file=sys.stderr)
        return 1

    log_fp = open(args.log, "w", encoding="utf-8") if args.log else None
    last_seen = {}     # name -> 上次识别 timestamp

    frame_count = 0
    while True:
        ok, frame = cap.read()
        if not ok: break

        dets = pipe.predict(frame, recognize=(len(db.identities) > 0))
        names = (dets.data.get("identity", []) if hasattr(dets, "data") and dets.data else [])

        now = time.time()
        for i, name in enumerate(names):
            # debounce
            if name in last_seen and (now - last_seen[name]) < args.debounce_s:
                continue
            last_seen[name] = now

            event = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "frame": frame_count,
                "name": name,
                "decision": "ALLOW" if name != "unknown" else "DENY",
                "bbox": dets.xyxy[i].tolist() if i < len(dets.xyxy) else None,
                "conf": float(dets.confidence[i]) if dets.confidence is not None and i < len(dets.confidence) else None,
            }
            print(f"[{event['ts']}] {event['decision']:5s} {name} "
                  f"conf={event['conf']:.2f}" if event['conf'] else event['name'])
            if log_fp:
                log_fp.write(json.dumps(event) + "\n")
                log_fp.flush()

        # 可视化
        if args.show:
            out = frame.copy()
            for i in range(len(dets.xyxy)):
                x1, y1, x2, y2 = dets.xyxy[i].astype(int)
                name = names[i] if i < len(names) else "?"
                color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                cv2.putText(out, name, (x1, max(0, y1 - 5)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("face_gate", out)
            if cv2.waitKey(1) & 0xFF == 27: break

        frame_count += 1

    cap.release()
    if log_fp: log_fp.close()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
