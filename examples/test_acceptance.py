#!/usr/bin/env python3
"""examples/test_acceptance.py — 可执行验收测试（codex G3.1 必修）.

把 acceptance_report.md 的文字验收转成 pytest 风格断言，
让 CI / 回归可自动跑.

用法:
    python examples/test_acceptance.py
    # 或
    pytest examples/test_acceptance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT))

import numpy as np


# ============ Test 1: platform_registry 单一事实源 ============
def test_platform_registry_canonical():
    from platform_registry import (
        CANONICAL_PLATFORMS, PLATFORM_ALIASES, normalize_platform, is_supported_platform
    )
    # 主键全识别
    for p in CANONICAL_PLATFORMS:
        assert normalize_platform(p) == p
        assert is_supported_platform(p)

    # 别名解析
    assert normalize_platform("maixcam_pro") == "maixcam"
    assert normalize_platform("rk3576") == "rk3588"
    assert normalize_platform("jetson_legacy") == "jetson_orin_nano_super"
    assert normalize_platform("jetson") == "jetson_orin_nano_super"

    # 大小写容忍
    assert normalize_platform("K230") == "k230"
    assert normalize_platform("MaixCAM") == "maixcam"

    # 不识别返 None
    assert normalize_platform("foobar") is None
    print("[T1] platform_registry: PASS")


# ============ Test 2: adapter 别名解析 ============
def test_adapter_alias_resolution():
    from adapters import make_adapter
    import tempfile, os
    # 别名 maixcam_pro 应该被解析到 MaixCAM
    a = make_adapter("maixcam_pro", "detection", {"imgsz": 320})
    assert a.platform == "maixcam"   # canonical
    # rk3576 → rk3588
    a2 = make_adapter("rk3576", "detection", {"imgsz": 640})
    assert a2.platform == "rk3588"
    print("[T2] adapter alias: PASS")


# ============ Test 3: schema 接受 canonical + 别名 ============
def test_schema_alias():
    from schema.pipeline_config import PLATFORMS, TaskConfig
    # 所有 canonical
    for p in ("k230", "maixcam", "rk3588", "jetson_orin_nano_super", "pc"):
        tc = TaskConfig(platform=p, task="detection", model="yolo11n",
                          imgsz=640, quant="int8")
        assert not tc.validate(), f"canonical {p} 不应报错"
    # 别名
    for p in ("maixcam_pro", "rk3576"):
        tc = TaskConfig(platform=p, task="detection", model="yolo11n",
                          imgsz=640, quant="int8")
        assert not tc.validate(), f"别名 {p} 应通过校验: {tc.validate()}"
    print("[T3] schema 含别名: PASS")


# ============ Test 4: cv_classical capability_gate 在别名上也生效 ============
def test_capability_gate_with_alias():
    from algo.cv_classical import motion
    import warnings as W
    prev = (np.random.rand(480, 640) * 255).astype(np.uint8)
    cur = (np.random.rand(480, 640) * 255).astype(np.uint8)

    # 用别名 maixcam_pro 跑 farneback（heavy）应被 gate
    with W.catch_warnings(record=True) as recs:
        W.simplefilter("always")
        result = motion.farneback_flow(prev, cur, platform="maixcam_pro")
    assert result is None, "maixcam_pro 应触发 heavy_motion gate"
    assert any("disabled" in str(r.message) or "feature" in str(r.message) for r in recs)
    print("[T4] capability_gate 别名: PASS")


# ============ Test 5: make_result 固定 6 字段 ============
def test_make_result_schema():
    from algo.cv_classical._utils import make_result
    r = make_result(False, error="test fail")
    required = {"ok", "result", "meta", "warnings", "fallback", "error"}
    assert required.issubset(set(r.keys())), f"缺字段: {required - set(r.keys())}"

    # 实测 registration/markers/stitching 都用 error 而非 warning
    from algo.cv_classical import registration, markers, stitching
    r1 = registration.register_ecc(
        np.random.randint(0, 255, (50, 50), np.uint8),
        np.zeros((50, 50), np.uint8))
    assert "warning" not in r1 and "error" in r1
    r2 = markers.detect_aruco(np.random.rand(100, 100, 3).astype(np.uint8), "INVALID")
    assert "warning" not in r2 and "error" in r2
    print("[T5] make_result schema: PASS")


# ============ Test 6: scheduler 跳帧不污染 FPS ============
def test_scheduler_skip_does_not_pollute_fps():
    from runtime.scheduler import AdaptiveScheduler
    import time
    s = AdaptiveScheduler(target_fps=30)
    initial_fps = s.state.fps_ewma

    # 跳 100 帧（极短间隔），如果 report_frame_done 会污染 FPS
    # 我们用 report_frame_skipped 应该完全不影响
    for _ in range(100):
        s.report_frame_skipped()
    assert s.state.fps_ewma == initial_fps, f"FPS 被污染: {initial_fps} → {s.state.fps_ewma}"
    assert s.state.frame_count == 100
    print("[T6] scheduler skip 不污染 FPS: PASS")


# ============ Test 7: detect.py 平台归一 ============
def test_detect_no_legacy():
    content = (SKILL_ROOT / "scripts/detect.py").read_text(encoding="utf-8")
    assert "jetson_legacy" not in content, "detect 不应再返 jetson_legacy"
    assert "jetson_orin_nano_super" in content
    print("[T7] detect 平台归一: PASS")


# ============ Test 8: SKILL.md 文档同步 ============
def test_skill_md_mentions_cv_classical():
    content = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert "cv_classical" in content, "SKILL.md 缺 cv_classical 章节"
    assert "IPM" in content or "逆透视" in content
    print("[T8] SKILL.md 含 cv_classical: PASS")


# ============ Test 9: 同 task_policy 在不同平台生成不同 adapter ============
def test_adapter_differentiation():
    from adapters import make_adapter
    import tempfile, os
    tmp = tempfile.mkdtemp()
    outputs = {}
    for plat in ["k230", "rk3588", "jetson_orin_nano_super"]:
        a = make_adapter(plat, "detection", {"imgsz": 320 if plat == "k230" else 640})
        a.generate(os.path.join(tmp, plat), "model.bin")
        outputs[plat] = sorted(os.listdir(os.path.join(tmp, plat)))
    # K230/RK3588/Jetson 产物应不同
    assert outputs["k230"] != outputs["rk3588"]
    assert outputs["rk3588"] != outputs["jetson_orin_nano_super"]
    print("[T9] adapter 差异化: PASS")


# ============ Test 10: 经典 CV IPM 端到端 ============
def test_cv_classical_ipm():
    from algo.cv_classical import geometry, lane
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    import cv2
    cv2.line(img, (320, 0), (320, 479), (255, 255, 255), 3)
    cv2.line(img, (160, 479), (260, 0), (255, 255, 255), 5)
    cv2.line(img, (480, 479), (380, 0), (255, 255, 255), 5)

    quad = geometry.ipm_default_road_quad(img.shape)
    bird, M = geometry.ipm_bird_eye(img, quad, (320, 480))
    assert bird.shape == (480, 320, 3) and M.shape == (3, 3)

    res = lane.detect_lane(img, platform="rk3588")
    assert res.bird_eye is not None and res.left_fit is not None
    print("[T10] cv_classical IPM/lane: PASS")


# ============ Test 11: P1 算法模块全部 import OK ============
def test_p1_modules_importable():
    from algo import (
        PoseEstimator, Segmenter, Classifier, ClassificationResult,
        FacePipeline, FaceDatabase, FaceIdentity,
    )
    # 不需要真跑（需要模型文件），只验证类存在 + capability dict
    assert hasattr(PoseEstimator, "PLATFORM_CAPABILITY")
    assert hasattr(Segmenter, "PLATFORM_CAPABILITY")
    assert hasattr(Classifier, "PLATFORM_CAPABILITY")
    assert hasattr(FacePipeline, "PLATFORM_CAPABILITY")
    # FaceDatabase 基本操作
    db = FaceDatabase()
    import numpy as np
    emb = np.random.randn(512).astype(np.float32)
    new_id = db.add("test_user", emb)
    assert new_id == 1 and len(db.identities) == 1
    # 搜索
    hit = db.search(emb, threshold=0.9)
    assert hit is not None and hit[0].name == "test_user"
    print("[T11] P1 modules (pose/seg/cls/face): PASS")


# ============ Test 12: face_gate app 能 --help ============
def test_face_gate_help():
    import subprocess
    r = subprocess.run([sys.executable,
                          str(SKILL_ROOT / "apps/face_gate/main.py"), "--help"],
                         capture_output=True, text=True, cwd=str(SKILL_ROOT))
    assert r.returncode == 0, f"face_gate --help failed: {r.stderr[:200]}"
    print("[T12] face_gate app: PASS")


if __name__ == "__main__":
    tests = [
        test_platform_registry_canonical,
        test_adapter_alias_resolution,
        test_schema_alias,
        test_capability_gate_with_alias,
        test_make_result_schema,
        test_scheduler_skip_does_not_pollute_fps,
        test_detect_no_legacy,
        test_skill_md_mentions_cv_classical,
        test_adapter_differentiation,
        test_cv_classical_ipm,
        # P1 新增
        test_p1_modules_importable,
        test_face_gate_help,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            failed += 1
            print(f"[FAIL] {t.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"[ERROR] {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n=== {passed}/{len(tests)} tests PASS ===")
    sys.exit(0 if failed == 0 else 1)
