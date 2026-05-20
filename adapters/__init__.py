"""adapters/ — 平台 pipeline 适配器.

每个 adapter 负责把通用 task_policy 翻译成平台特定的执行：
- maix_base.py / k230_canmv.py / maixcam_maixpy.py: 生成模板代码（板端 native）
- rk3588_gst.py: 自实现 GStreamer/cv2 三线程异步 pipeline
- jetson_savant.py: 生成 Savant YAML 配置 + 调 docker（不重写 pipeline）

工厂:
    from adapters import make_adapter
    a = make_adapter("rk3588", task="detection", policy=...)
    a.generate(output_dir="./run/")
"""

from .maix_base import MaixBaseAdapter
from .k230_canmv import K230CanMVAdapter
from .maixcam_maixpy import MaixCAMAdapter
from .rk3588_gst import RK3588GstAdapter
from .jetson_savant import JetsonSavantAdapter


# 只用 canonical 平台名，别名通过 normalize_platform 解析
_REGISTRY = {
    "k230": K230CanMVAdapter,
    "maixcam": MaixCAMAdapter,
    "maixcam2": MaixCAMAdapter,
    "rk3588": RK3588GstAdapter,
    "jetson_orin_nano_super": JetsonSavantAdapter,
}


def make_adapter(platform: str, task: str, policy: dict):
    """根据 platform 派发. codex G3.1：先 normalize_platform 解析别名"""
    import sys, os
    sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from platform_registry import normalize_platform
    canonical = normalize_platform(platform)
    if canonical is None:
        raise ValueError(f"unknown platform: {platform}; available: {list(_REGISTRY)}")
    cls = _REGISTRY.get(canonical)
    if cls is None:
        raise ValueError(f"no adapter for canonical {canonical}")
    # 用 canonical 名传给 adapter（不污染用户原 platform 字符串）
    return cls(platform=canonical, task=task, policy=policy)


__all__ = [
    "MaixBaseAdapter", "K230CanMVAdapter", "MaixCAMAdapter",
    "RK3588GstAdapter", "JetsonSavantAdapter", "make_adapter",
]
