#!/usr/bin/env python3
"""algo/ocr.py — OCR 两阶段 pipeline.

R3 决策：用 PP-OCR (PaddleOCR / 鸟脸算丰移植) 作 P0 OCR 实现。
两阶段：det（找文本框 quadrilateral） → rec（识别字符）

平台覆盖：
    PC：直接用 paddleocr Python 包
    K230 / MaixCAM：MaixHub 已有 PPOCR-K230 现成模型（仅生成配置/模板，不在 PC 推理）
    RK3588：rknn_model_zoo 有 PPOCR 完整 example
    Jetson：paddleocr + TRT 或直接 PP-OCR engine

输出 sv.Detections，文字在 data['text']。
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import OCRBase, make_detections

logger = logging.getLogger("auto_vision.algo.ocr")


class OCRPipeline(OCRBase):
    """OCR 统一入口（两阶段 det+rec）"""

    PLATFORM_CAPABILITY = {
        "k230":     {"models": ["ppocr_v4_mobile"], "format": "kmodel", "max_imgsz": 320},
        "maixcam":  {"models": ["ppocr_v4_mobile"], "format": "cvimodel", "max_imgsz": 320},
        "maixcam2": {"models": ["ppocr_v4_mobile"], "format": "axmodel", "max_imgsz": 640},
        "rk3588":   {"models": ["ppocr_v4_server", "ppocr_v4_mobile"], "format": "rknn", "max_imgsz": 960},
        "jetson_orin_nano_super": {"models": ["ppocr_v4_server"], "format": "engine", "max_imgsz": 960},
        "pc":       {"models": ["*"], "format": "paddleocr", "max_imgsz": 1920},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None):
        super().__init__(platform, config or {})
        self._det = None
        self._rec = None
        self._paddle = None
        self._load()

    def _load(self):
        if self.platform in ("jetson_orin_nano_super", "pc"):
            try:
                from paddleocr import PaddleOCR
                lang = self.config.get("lang", "ch")
                self._paddle = PaddleOCR(
                    use_angle_cls=self.config.get("use_angle_cls", True),
                    lang=lang,
                    use_gpu=(self.platform == "jetson_orin_nano_super"),
                    show_log=False,
                )
                logger.info(f"[OCR/{self.platform}] PaddleOCR loaded (lang={lang})")
            except ImportError:
                warnings.warn("pip install paddleocr （optional）; OCR will return empty")
        elif self.platform == "rk3588":
            # 用 rknn_model_zoo PPOCR example（PC 测试时可 fallback 到 paddleocr）
            try:
                from paddleocr import PaddleOCR
                self._paddle = PaddleOCR(use_angle_cls=False, lang="ch", use_gpu=False, show_log=False)
                logger.info("[OCR/rk3588] using PaddleOCR fallback for PC debug")
            except ImportError:
                warnings.warn("PC 调试请安装 paddleocr；板端用 rknn_model_zoo PPOCR")
        else:
            # K230 / MaixCAM 系列：PC 侧不推理
            logger.info(f"[OCR/{self.platform}] PC 侧不能推理，仅生成模板（用 adapters/maix_*.py）")

    def detect_text(self, frame: np.ndarray):
        """文本检测：返回 quadrilateral boxes（N, 4）转 xyxy"""
        if self._paddle is None:
            return None
        result = self._paddle.ocr(frame, cls=False, rec=False)
        if not result or not result[0]:
            return None
        boxes_quad = result[0]  # list of [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        # 转 xyxy bbox
        xyxy_list = []
        for quad in boxes_quad:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            xyxy_list.append([min(xs), min(ys), max(xs), max(ys)])
        return xyxy_list

    def recognize(self, crops: List[np.ndarray]) -> List[str]:
        """字符识别"""
        if self._paddle is None:
            return [""] * len(crops)
        texts = []
        for crop in crops:
            try:
                r = self._paddle.ocr(crop, cls=False, det=False)
                if r and r[0]:
                    texts.append(r[0][0][0])
                else:
                    texts.append("")
            except Exception:
                texts.append("")
        return texts

    def predict(self, frame: np.ndarray, **kwargs):
        """一次完成 det + rec。返回 Detections，text 在 data['text']"""
        if self._paddle is None:
            warnings.warn(f"OCR backend not loaded for {self.platform}")
            return make_detections(xyxy=np.zeros((0, 4)))
        # PaddleOCR 一步式调用更高效
        result = self._paddle.ocr(frame, cls=True)
        if not result or not result[0]:
            return make_detections(xyxy=np.zeros((0, 4)))

        boxes_quad = []
        texts = []
        confs = []
        for line in result[0]:
            quad = line[0]
            txt, conf = line[1]
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes_quad.append([min(xs), min(ys), max(xs), max(ys)])
            texts.append(txt)
            confs.append(conf)

        return make_detections(
            xyxy=np.array(boxes_quad, dtype=float),
            confidence=np.array(confs, dtype=float),
            class_id=np.zeros(len(texts), dtype=int),
            data={"text": texts},
        )
