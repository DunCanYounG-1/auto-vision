#!/usr/bin/env python3
"""schema/pipeline_config.py — 极简 dataclass + YAML 校验.

codex R2 要求：保留 schema，但不做 DSL。只校验 6 字段：
    platform / task / model / imgsz / adapter / budget

用法:
    python schema/pipeline_config.py --validate policies/task_policy.yaml
    python schema/pipeline_config.py --validate policies/<device_id>_auto_tuned.yaml
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

try:
    import yaml
except ImportError:
    print("[fatal] pip install pyyaml", file=sys.stderr)
    sys.exit(2)


# codex G3.1：从单一权威源（platform_registry）拉，schema 接受 canonical + 全部别名
try:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from platform_registry import all_known_names as _all_known
    PLATFORMS = tuple(_all_known())
except ImportError:
    PLATFORMS = ("k230", "maixcam", "maixcam_pro", "maixcam2", "rk3588", "rk3576",
                 "jetson_orin_nano_super", "pc")
TASKS = ("detection", "tracking", "ocr", "image_quality")
QUANTS = ("int8", "fp16", "fp32")


@dataclass
class TaskConfig:
    """每平台每任务的核心字段（6 字段守约）"""
    platform: str
    task: str
    model: str
    imgsz: int
    quant: str
    tracker: Optional[str] = None
    target_fps: int = 30
    extras: dict = field(default_factory=dict)

    def validate(self) -> List[str]:
        errors = []
        if self.platform not in PLATFORMS:
            errors.append(f"unknown platform: {self.platform}")
        if self.task not in TASKS:
            errors.append(f"unknown task: {self.task}")
        if self.quant not in QUANTS:
            errors.append(f"unknown quant: {self.quant} (use {QUANTS})")
        if self.imgsz % 32 != 0:
            errors.append(f"imgsz {self.imgsz} must be multiple of 32 (YOLO 系列)")
        if self.imgsz <= 0 or self.imgsz > 1920:
            errors.append(f"imgsz {self.imgsz} out of range (1, 1920]")
        if self.target_fps <= 0 or self.target_fps > 240:
            errors.append(f"target_fps {self.target_fps} out of range")
        return errors


def load_policy(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_to_task_configs(policy: dict) -> List[TaskConfig]:
    """把 task_policy.yaml 结构展平为 (task, platform) 笛卡尔列表"""
    out = []
    skip_keys = {"_meta"}
    for task, plat_map in policy.items():
        if task in skip_keys or not isinstance(plat_map, dict):
            continue
        for plat, cfg in plat_map.items():
            if not isinstance(cfg, dict):
                continue
            tc = TaskConfig(
                platform=plat,
                task=task,
                model=cfg.get("model", "?"),
                imgsz=int(cfg.get("imgsz", 640)),
                quant=cfg.get("quant", "int8"),
                tracker=cfg.get("tracker"),
                target_fps=int(cfg.get("target_fps", 30)),
                extras={k: v for k, v in cfg.items()
                        if k not in ("model", "imgsz", "quant", "tracker", "target_fps")},
            )
            out.append(tc)
    return out


def validate_policy_file(path: Path) -> tuple[int, List[str]]:
    policy = load_policy(path)
    configs = parse_to_task_configs(policy)
    all_errors = []
    for tc in configs:
        errors = tc.validate()
        if errors:
            for e in errors:
                all_errors.append(f"  [{tc.task}.{tc.platform}] {e}")
    return len(configs), all_errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", required=True, help="policy YAML path")
    args = ap.parse_args()

    path = Path(args.validate)
    print(f"=== Validating {path} ===")
    try:
        count, errors = validate_policy_file(path)
    except Exception as e:
        print(f"[fatal] {e}", file=sys.stderr)
        return 2

    print(f"[stats] {count} (task, platform) configs found")
    if errors:
        print(f"[fail] {len(errors)} validation errors:")
        for e in errors:
            print(e)
        return 1
    print("[ok] all configs valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
