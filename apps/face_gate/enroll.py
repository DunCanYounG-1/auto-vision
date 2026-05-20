#!/usr/bin/env python3
"""enroll.py — 注册新人脸到 face_db.npz."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

SKILL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL_ROOT))

from algo.face_pipeline import FacePipeline, FaceDatabase    # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="姓名/ID")
    ap.add_argument("--image", required=True, help="人脸照片（清晰正脸）")
    ap.add_argument("--db", default="face_db.npz")
    ap.add_argument("--platform", default="pc")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"[fatal] 无法读 {args.image}", file=sys.stderr)
        return 1

    db = FaceDatabase()
    if Path(args.db).exists():
        db.load(args.db)
    print(f"[init] DB 已有 {len(db.identities)} 个身份")

    pipe = FacePipeline(platform=args.platform, db=db, config={"imgsz": 640})
    new_id = pipe.register(args.name, img)
    if new_id is None:
        print("[fail] 注册失败：可能未装 insightface 或帧内无人脸")
        return 1

    db.save(args.db)
    print(f"[ok] 注册 {args.name} (id={new_id})；DB 共 {len(db.identities)} 个身份 → {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
