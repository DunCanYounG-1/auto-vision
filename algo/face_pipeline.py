#!/usr/bin/env python3
"""algo/face_pipeline.py — 人脸两阶段 pipeline (P1-1).

阶段:
    1. 检测 — RetinaFace / YuNet / InsightFace SCRFD（默认走 SCRFD）
    2. 对齐 — 5 关键点仿射
    3. 编码 — ArcFace / MobileFaceNet embedding (512-D)
    4. 比对 — 余弦相似度 vs DB

DB:
    - 默认内存 list；可序列化为 .npz
    - 每条记录: {id, name, embedding(512), meta}

参考:
    - InsightFace https://github.com/deepinsight/insightface
    - SCRFD detector
    - ArcFace recognizer
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .base import AlgoBase, make_detections

logger = logging.getLogger("auto_vision.algo.face")


# ============ Identity DB ============
@dataclass
class FaceIdentity:
    id: int
    name: str
    embedding: np.ndarray              # (512,)
    meta: dict = field(default_factory=dict)


class FaceDatabase:
    """简易人脸库：内存 list + npz 持久化"""

    def __init__(self):
        self.identities: List[FaceIdentity] = []
        self._next_id = 1

    def add(self, name: str, embedding: np.ndarray, meta: Optional[dict] = None) -> int:
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        fi = FaceIdentity(id=self._next_id, name=name,
                          embedding=embedding.astype(np.float32),
                          meta=meta or {})
        self.identities.append(fi)
        self._next_id += 1
        return fi.id

    def search(self, query_emb: np.ndarray, threshold: float = 0.4
                ) -> Optional[Tuple[FaceIdentity, float]]:
        """余弦相似度 top1；阈值默认 0.4（ArcFace 推荐 0.4-0.6）"""
        if not self.identities:
            return None
        q = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        embs = np.stack([fi.embedding for fi in self.identities])  # (N, 512)
        sims = embs @ q                                              # (N,)
        idx = int(sims.argmax())
        if sims[idx] >= threshold:
            return self.identities[idx], float(sims[idx])
        return None

    def save(self, path: str):
        if not self.identities:
            return
        np.savez(path,
                  embeddings=np.stack([fi.embedding for fi in self.identities]),
                  names=np.array([fi.name for fi in self.identities]),
                  ids=np.array([fi.id for fi in self.identities]),
                  metas=np.array([json.dumps(fi.meta) for fi in self.identities]))

    def load(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.identities.clear()
        for i in range(len(d["ids"])):
            self.identities.append(FaceIdentity(
                id=int(d["ids"][i]),
                name=str(d["names"][i]),
                embedding=d["embeddings"][i],
                meta=json.loads(str(d["metas"][i])) if "metas" in d.files else {},
            ))
        self._next_id = max([fi.id for fi in self.identities], default=0) + 1


# ============ 主 Pipeline ============
class FacePipeline(AlgoBase):
    """人脸完整 pipeline (detect + align + encode + search)"""

    PLATFORM_CAPABILITY = {
        "k230":     {"max_imgsz": 320, "detector": "yunet", "recognizer": None,        "format": "kmodel"},
        "maixcam":  {"max_imgsz": 320, "detector": "yunet", "recognizer": None,        "format": "cvimodel"},
        "maixcam2": {"max_imgsz": 640, "detector": "scrfd", "recognizer": "mbf",       "format": "axmodel"},
        "rk3588":   {"max_imgsz": 640, "detector": "scrfd", "recognizer": "arcface",   "format": "rknn"},
        "jetson_orin_nano_super": {"max_imgsz": 1280, "detector": "scrfd", "recognizer": "arcface_r100", "format": "engine"},
        "pc":       {"max_imgsz": 1920, "detector": "*", "recognizer": "*", "format": "*"},
    }

    def __init__(self, platform: str = "pc", config: Optional[dict] = None,
                 detector_path: Optional[str] = None,
                 recognizer_path: Optional[str] = None,
                 db: Optional[FaceDatabase] = None):
        cfg = config or {}
        super().__init__(platform, cfg)
        self.db = db or FaceDatabase()
        self._detector = None
        self._recognizer = None
        self._backend = None
        self._load(detector_path, recognizer_path)

    def _load(self, det_path, rec_path):
        if self.platform in ("pc", "jetson_orin_nano_super"):
            try:
                # InsightFace 是最成熟的开源方案
                from insightface.app import FaceAnalysis
                self._engine = FaceAnalysis(name=self.config.get("model_pack", "buffalo_l"),
                                              providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                                                          if self.platform == "jetson_orin_nano_super"
                                                          else ["CPUExecutionProvider"])
                self._engine.prepare(ctx_id=0 if self.platform == "jetson_orin_nano_super" else -1,
                                       det_size=(self.config.get("imgsz", 640),) * 2)
                self._backend = "insightface"
                logger.info(f"[face/{self.platform}] InsightFace loaded")
            except ImportError:
                warnings.warn("pip install insightface (optional); face_pipeline 退化为 detection only")
                self._try_yunet()
        else:
            # 板端：仅生成模板，PC 不能跑 rknn/cvimodel
            warnings.warn(f"[face/{self.platform}] PC 端不能推理；用 adapter 生成模板")

    def _try_yunet(self):
        """Fallback：用 OpenCV YuNet 检测（无 recognizer）"""
        try:
            import cv2
            yunet_model = self.config.get("yunet_path", "face_detection_yunet_2023mar.onnx")
            self._detector = cv2.FaceDetectorYN.create(yunet_model, "", (320, 320), 0.7, 0.3, 5000)
            self._backend = "yunet"
            logger.info("[face] YuNet detector loaded (no recognizer)")
        except Exception as e:
            logger.warning(f"YuNet fallback fail: {e}")

    def predict(self, frame: np.ndarray, recognize: bool = True, **kwargs):
        """检测 + （可选）识别. 返回 sv.Detections，data['identity'] 为 list."""
        if self._backend == "insightface":
            return self._predict_insightface(frame, recognize)
        if self._backend == "yunet":
            return self._predict_yunet(frame)
        warnings.warn(f"face backend not loaded on {self.platform}")
        return make_detections(xyxy=np.zeros((0, 4)))

    def _predict_insightface(self, frame, recognize):
        faces = self._engine.get(frame)
        if not faces:
            return make_detections(xyxy=np.zeros((0, 4)))
        xyxy, confs, ids, names = [], [], [], []
        for f in faces:
            xyxy.append(f.bbox.tolist())
            confs.append(float(f.det_score))
            ids.append(0)   # 类别都是 face
            if recognize:
                hit = self.db.search(f.embedding)
                names.append(hit[0].name if hit else "unknown")
            else:
                names.append("unknown")
        import numpy as np
        return make_detections(
            xyxy=np.array(xyxy, dtype=float),
            confidence=np.array(confs, dtype=float),
            class_id=np.array(ids, dtype=int),
            data={"identity": names, "n_faces": len(faces)},
        )

    def _predict_yunet(self, frame):
        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(frame)
        if faces is None:
            return make_detections(xyxy=np.zeros((0, 4)))
        xyxy = []
        for f in faces:
            x, y, fw, fh = f[:4]
            xyxy.append([x, y, x + fw, y + fh])
        return make_detections(
            xyxy=np.array(xyxy, dtype=float),
            confidence=faces[:, 14].astype(float) if faces.shape[1] >= 15 else None,
            class_id=np.zeros(len(faces), dtype=int),
            data={"identity": ["unknown"] * len(faces)},
        )

    def register(self, name: str, frame: np.ndarray) -> Optional[int]:
        """从单张图注册一个新身份"""
        if self._backend != "insightface":
            warnings.warn("注册需要 insightface (recognizer)")
            return None
        faces = self._engine.get(frame)
        if not faces:
            warnings.warn("帧内无人脸")
            return None
        # 用置信度最高的脸
        f = max(faces, key=lambda x: x.det_score)
        return self.db.add(name, f.embedding)
