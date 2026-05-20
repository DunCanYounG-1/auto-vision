#!/usr/bin/env python3
"""tools/budget_pruner.py — benchmark candidate 剪枝.

codex 红线：候选数理论 ≤ 18，启发式 + early-stop 实际 ≤ 6.

剪枝维度：
    - models ≤ 3（按 device cap.models 截取）
    - imgsz ≤ 3（max + 2 档降级，必须 32 的倍数）
    - quant = 1（device.preferred_quant，不暴搜）
    - tracker ≤ 2（device cap.backends 前两个）
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

try:
    import yaml
except ImportError:
    print("[fatal] pip install pyyaml", file=sys.stderr); sys.exit(2)


# 检测模型族（小→大）
MODEL_FAMILY = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"]


@dataclass
class Candidate:
    """一个待测候选"""
    model: str
    imgsz: int
    quant: str
    tracker: str
    explanation: str = ""

    def key(self) -> str:
        return f"{self.model}_{self.imgsz}_{self.quant}_{self.tracker}"


@dataclass
class BudgetPruneResult:
    candidates: List[Candidate] = field(default_factory=list)
    theoretical_max: int = 0
    pruned_to: int = 0
    rationale: str = ""


def prune_candidates(device_profile: dict, task: str = "detection") -> BudgetPruneResult:
    """根据 device_profile 剪枝候选

    Args:
        device_profile: profiles/<platform> 的子 dict，含 max_imgsz / preferred_quant / etc.
        task: detection / tracking / ocr

    Returns:
        BudgetPruneResult 含候选列表 + 理论数 + 实际数 + 解释
    """
    max_imgsz = int(device_profile.get("max_imgsz", 640))
    preferred_quant = device_profile.get("preferred_quant", "int8")
    backend = device_profile.get("backend", "")
    npu_tops = float(device_profile.get("npu_tops", 1.0))

    # --- 模型族剪枝 ---
    if npu_tops < 2:
        models = ["yolo11n"]                          # 1 个
    elif npu_tops < 10:
        models = ["yolo11n", "yolo11s"]              # 2 个
    elif npu_tops < 30:
        models = ["yolo11n", "yolo11s", "yolo11m"]   # 3 个
    else:
        models = ["yolo11s", "yolo11m", "yolo11l"]   # 3 个（最大 NPU 不必跑 nano）

    # --- imgsz 剪枝（必须 32 的倍数，下限 160）---
    imgszs = []
    seen = set()
    for delta in (0, 128, 256):
        sz = max_imgsz - delta
        sz = (sz // 32) * 32
        if sz >= 160 and sz not in seen:
            imgszs.append(sz)
            seen.add(sz)
    if not imgszs:                # max_imgsz < 160 兜底
        imgszs = [max(160, (max_imgsz // 32) * 32)]

    # --- quant ---
    quants = [preferred_quant]

    # --- tracker ---
    if backend in ("nncase",):
        trackers = ["roi_centroid"]
    elif backend in ("tpu_mlir",):
        trackers = ["roi_centroid"]                  # MaixCAM 单纯
    elif backend in ("pulsar2",):
        trackers = ["bytetrack", "roi_centroid"]
    elif backend in ("rknn",):
        trackers = ["bytetrack", "botsort"]
    elif backend in ("tensorrt",):
        trackers = ["botsort_reid", "bytetrack"]
    else:
        trackers = ["bytetrack"]

    # 笛卡尔积
    theoretical = len(models) * len(imgszs) * len(quants) * len(trackers)
    cands = []
    for m in models:
        for sz in imgszs:
            for q in quants:
                for tr in trackers:
                    cands.append(Candidate(
                        model=m, imgsz=sz, quant=q, tracker=tr,
                        explanation=(
                            f"NPU {npu_tops} TOPS → model {m} | "
                            f"max_imgsz {max_imgsz} → {sz} | "
                            f"preferred_quant {preferred_quant} | "
                            f"backend {backend} → tracker {tr}"
                        ),
                    ))

    # ============ 启发式排序：先跑最强 + early-stop 友好 ============
    # 大模型 + 大 imgsz 优先（如果跑得动就停）
    cands.sort(key=lambda c: (MODEL_FAMILY.index(c.model) if c.model in MODEL_FAMILY else 99,
                                -c.imgsz),
                reverse=True)

    return BudgetPruneResult(
        candidates=cands,
        theoretical_max=theoretical,
        pruned_to=len(cands),
        rationale=(
            f"NPU={npu_tops} TOPS, max_imgsz={max_imgsz}, "
            f"backend={backend}, quant={preferred_quant}; "
            f"剪枝模型族={models}, imgsz={imgszs}, tracker={trackers}"
        ),
    )


def _cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, help="path to policies/device_profile.yaml")
    ap.add_argument("--platform", required=True)
    ap.add_argument("--task", default="detection")
    args = ap.parse_args()

    with open(args.profile, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    dp = full.get("profiles", {}).get(args.platform)
    if not dp:
        print(f"[fatal] platform {args.platform} 不在 profiles 内", file=sys.stderr); return 1

    result = prune_candidates(dp, task=args.task)
    print(f"[platform] {args.platform} ({args.task})")
    print(f"[rationale] {result.rationale}")
    print(f"[theoretical max] {result.theoretical_max}")
    print(f"[pruned to] {result.pruned_to}")
    print(f"[candidates]")
    for i, c in enumerate(result.candidates):
        print(f"  #{i+1:2d} {c.key():40s}  ← {c.explanation}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
