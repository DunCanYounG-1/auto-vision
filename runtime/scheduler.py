#!/usr/bin/env python3
"""runtime/scheduler.py — 运行时自适应调度器.

codex R3 红线：只做 FPS / ROI / frame_skip 三件事，不过度设计.

监控指标:
    - FPS (EWMA 加权)
    - 温度（如可读）
    - 队列积压
反馈动作:
    - imgsz step（降一档/升一档）
    - frame_skip 增减
    - ROI inference（有 active tracker 时只跑 ROI）
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class SchedulerState:
    """运行时状态快照（可序列化输出，便于调试）"""
    fps_ewma: float = 30.0
    temp_c: Optional[float] = None
    queue_len: int = 0
    imgsz: int = 640
    skip_n: int = 0
    use_roi: bool = False
    frame_count: int = 0


class AdaptiveScheduler:
    """三动作自适应调度器"""

    def __init__(self,
                 target_fps: int = 30,
                 imgsz_steps: tuple = (640, 480, 320, 256),
                 max_skip: int = 3,
                 ewma_alpha: float = 0.2,
                 temp_threshold_c: float = 75.0):
        self.target_fps = target_fps
        self.imgsz_steps = tuple(sorted(imgsz_steps, reverse=True))  # 大→小
        self.imgsz_idx = 0
        self.max_skip = max_skip
        self.alpha = ewma_alpha
        self.temp_threshold = temp_threshold_c

        self.state = SchedulerState(
            fps_ewma=float(target_fps),
            imgsz=self.imgsz_steps[0],
        )
        self._last_t = time.time()
        self._fps_history = deque(maxlen=30)

    def report_frame_skipped(self):
        """跳帧时调用：仅推进 frame_count，不更新 FPS（避免失真）.
        codex/self-review #8 修复
        """
        self.state.frame_count += 1

    def report_frame_done(self, queue_len: int = 0, temp_c: Optional[float] = None):
        """每帧推理完成后调用，更新内部状态"""
        now = time.time()
        inst_fps = 1.0 / max(now - self._last_t, 1e-6)
        self._last_t = now
        self._fps_history.append(inst_fps)

        # EWMA
        self.state.fps_ewma = (self.alpha * inst_fps +
                                (1 - self.alpha) * self.state.fps_ewma)
        self.state.queue_len = queue_len
        if temp_c is not None:
            self.state.temp_c = temp_c
        self.state.frame_count += 1

        # 每 10 帧做一次决策（避免抖动）
        if self.state.frame_count % 10 == 0:
            self._decide()

    def _decide(self):
        """三动作决策"""
        st = self.state
        target = self.target_fps

        # 1. FPS 严重不足 → 降 imgsz / 加跳帧
        if st.fps_ewma < target * 0.7:
            if self.imgsz_idx < len(self.imgsz_steps) - 1:
                self.imgsz_idx += 1
                st.imgsz = self.imgsz_steps[self.imgsz_idx]
            elif st.skip_n < self.max_skip:
                st.skip_n += 1

        # 2. FPS 充裕 + 温度 OK → 升 imgsz / 减跳帧
        elif st.fps_ewma > target * 1.2:
            if st.temp_c is None or st.temp_c < self.temp_threshold:
                if st.skip_n > 0:
                    st.skip_n -= 1
                elif self.imgsz_idx > 0:
                    self.imgsz_idx -= 1
                    st.imgsz = self.imgsz_steps[self.imgsz_idx]

        # 3. 温度过高 → 强制降 imgsz
        if st.temp_c is not None and st.temp_c > self.temp_threshold:
            if self.imgsz_idx < len(self.imgsz_steps) - 1:
                self.imgsz_idx += 1
                st.imgsz = self.imgsz_steps[self.imgsz_idx]

    def should_skip(self) -> bool:
        """是否跳过当前帧（每 skip_n+1 帧跑 1 帧）"""
        if self.state.skip_n == 0:
            return False
        return (self.state.frame_count % (self.state.skip_n + 1)) != 0

    def enable_roi(self, active_targets: int):
        """有 active tracker 目标时启用 ROI 推理"""
        self.state.use_roi = (active_targets > 0)

    def snapshot(self) -> dict:
        """导出状态（便于 benchmark 或日志）"""
        return {
            "fps_ewma": round(self.state.fps_ewma, 2),
            "temp_c": self.state.temp_c,
            "queue_len": self.state.queue_len,
            "imgsz": self.state.imgsz,
            "skip_n": self.state.skip_n,
            "use_roi": self.state.use_roi,
            "frame_count": self.state.frame_count,
        }
