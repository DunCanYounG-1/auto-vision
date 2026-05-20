#!/usr/bin/env python3
"""eval/eval_mot.py — 多目标跟踪评测 (MOTA / IDF1).

codex R2 红线：py-motmetrics 必须 optional；缺则降级 warning + 返回 mAP only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def eval_mot(gt_path: str, pred_path: str) -> dict:
    """跑 py-motmetrics MOTA/IDF1.
    格式遵从 MOT Challenge: frame,id,x,y,w,h,conf,...
    """
    try:
        import motmetrics as mm
    except ImportError:
        print("[warn] pip install motmetrics (optional)", file=sys.stderr)
        return {
            "status": "missing_dependency",
            "missing": "motmetrics",
            "hint": "pip install motmetrics",
            "fallback": "mAP only (use eval_detection.py)",
        }

    try:
        import pandas as pd
    except ImportError:
        return {"status": "missing_dependency", "missing": "pandas"}

    cols = ["FrameId", "Id", "X", "Y", "Width", "Height", "Confidence", "x_", "y_", "z_"]
    gt = pd.read_csv(gt_path, header=None, names=cols[:6], usecols=range(6))
    pred = pd.read_csv(pred_path, header=None, names=cols, usecols=range(7))

    acc = mm.MOTAccumulator(auto_id=True)
    for frame_id in sorted(set(gt["FrameId"]) | set(pred["FrameId"])):
        g = gt[gt["FrameId"] == frame_id]
        p = pred[pred["FrameId"] == frame_id]
        g_boxes = g[["X", "Y", "Width", "Height"]].values
        p_boxes = p[["X", "Y", "Width", "Height"]].values
        dists = mm.distances.iou_matrix(g_boxes, p_boxes, max_iou=0.5)
        acc.update(g["Id"].values, p["Id"].values, dists)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["mota", "motp", "idf1", "num_switches", "num_misses",
                                        "num_false_positives", "precision", "recall"],
                          name="overall")
    return {
        "status": "ok",
        "MOTA": float(summary["mota"].iloc[0]),
        "MOTP": float(summary["motp"].iloc[0]),
        "IDF1": float(summary["idf1"].iloc[0]),
        "id_switches": int(summary["num_switches"].iloc[0]),
        "misses": int(summary["num_misses"].iloc[0]),
        "false_positives": int(summary["num_false_positives"].iloc[0]),
        "precision": float(summary["precision"].iloc[0]),
        "recall": float(summary["recall"].iloc[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="MOT-style GT CSV")
    ap.add_argument("--pred", required=True, help="MOT-style prediction CSV")
    ap.add_argument("--output", help="JSON report path")
    args = ap.parse_args()

    res = eval_mot(args.gt, args.pred)
    print(json.dumps(res, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
