#!/usr/bin/env python3
"""eval/eval_detection.py — 检测模型精度评测（COCO mAP）.

复用 ultralytics 的内置 val 跑 COCO mAP，确保数据一致.
对量化后模型：通过 sv.Detections 输入到 supervision 的 mAP API.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def eval_with_ultralytics(model_path: str, data_yaml: str = "coco128.yaml") -> dict:
    """直接调 ultralytics YOLO.val()"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[fatal] pip install ultralytics", file=sys.stderr)
        return {}
    m = YOLO(model_path)
    metrics = m.val(data=data_yaml, verbose=False)
    return {
        "model": model_path,
        "data": data_yaml,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }


def eval_supervision_mAP(predictions, ground_truth) -> dict:
    """用 supervision.MeanAveragePrecision 跑 mAP（适合量化模型对照 FP32 baseline）"""
    try:
        import supervision as sv
    except ImportError:
        print("[warn] pip install supervision; skip", file=sys.stderr)
        return {}
    mAP = sv.MeanAveragePrecision.from_detections(
        predictions=predictions, targets=ground_truth
    )
    return {
        "mAP50_95": float(mAP.map50_95),
        "mAP50": float(mAP.map50),
        "mAP75": float(mAP.map75),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to .pt / .onnx / .engine etc.")
    ap.add_argument("--data", default="coco128.yaml")
    ap.add_argument("--output", help="JSON report path")
    args = ap.parse_args()

    result = eval_with_ultralytics(args.model, args.data)
    if not result:
        return 1
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
