"""algo/cv_classical/barcode.py — 条码 / 二维码 / DataMatrix 识别.

优先级（按可用性自动降级）:
    QR:     cv2.wechat_qrcode (最强) > cv2.QRCodeDetector > pyzbar
    Barcode: cv2.barcode.BarcodeDetector > pyzbar
    DataMatrix: pylibdmtx
全部 optional 依赖，缺失时返回 make_result(ok=False).
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from ._utils import validate_image, has_cv_feature, make_result


# ============ 二维码 QR ============
def detect_qr(img: np.ndarray, prefer: str = "auto") -> dict:
    """检测 + 解码 QR. 返回 {ok, result:[{data, points}], ...}"""
    img = validate_image(img)

    # 方案1: wechat_qrcode（最鲁棒，含超分）
    if prefer in ("auto", "wechat"):
        try:
            detector = cv2.wechat_qrcode.WeChatQRCode()
            texts, points = detector.detectAndDecode(img)
            if texts:
                return make_result(True, result=[
                    {"data": t, "points": p.tolist() if p is not None else None}
                    for t, p in zip(texts, points)
                ], backend="wechat_qrcode")
        except Exception:
            pass

    # 方案2: OpenCV 内置 QRCodeDetector
    try:
        det = cv2.QRCodeDetector()
        ok_multi, texts, pts, _ = det.detectAndDecodeMulti(img)
        if ok_multi and any(texts):
            return make_result(True, result=[
                {"data": t, "points": pts[i].tolist() if pts is not None else None}
                for i, t in enumerate(texts) if t
            ], backend="QRCodeDetector")
    except Exception:
        pass

    # 方案3: pyzbar
    try:
        from pyzbar.pyzbar import decode, ZBarSymbol
        results = decode(img, symbols=[ZBarSymbol.QRCODE])
        if results:
            return make_result(True, result=[
                {"data": r.data.decode("utf-8", "ignore"),
                 "points": [(p.x, p.y) for p in r.polygon]}
                for r in results
            ], backend="pyzbar")
    except ImportError:
        pass

    return make_result(False, result=[], error="no QR found or no backend")


# ============ 一维条码 ============
def detect_barcode(img: np.ndarray) -> dict:
    """一维码 EAN/Code128/UPC 等"""
    img = validate_image(img)

    # 方案1: OpenCV barcode (4.5.4+)
    try:
        bd = cv2.barcode.BarcodeDetector()
        ok, decoded, types, points = bd.detectAndDecode(img)
        if ok and any(decoded):
            return make_result(True, result=[
                {"data": d, "type": t}
                for d, t in zip(decoded, types) if d
            ], backend="cv2.barcode")
    except Exception:
        pass

    # 方案2: pyzbar
    try:
        from pyzbar.pyzbar import decode
        results = decode(img)
        bars = [r for r in results if r.type != "QRCODE"]
        if bars:
            return make_result(True, result=[
                {"data": r.data.decode("utf-8", "ignore"), "type": r.type,
                 "rect": (r.rect.left, r.rect.top, r.rect.width, r.rect.height)}
                for r in bars
            ], backend="pyzbar")
    except ImportError:
        pass

    return make_result(False, result=[], error="no barcode or no backend (pip install pyzbar)")


# ============ DataMatrix ============
def detect_datamatrix(img: np.ndarray, timeout_ms: int = 2000) -> dict:
    """DataMatrix（工业小码）"""
    img = validate_image(img)
    try:
        from pylibdmtx.pylibdmtx import decode
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results = decode(gray, timeout=timeout_ms)
        if results:
            return make_result(True, result=[
                {"data": r.data.decode("utf-8", "ignore"),
                 "rect": (r.rect.left, r.rect.top, r.rect.width, r.rect.height)}
                for r in results
            ], backend="pylibdmtx")
    except ImportError:
        return make_result(False, result=[], error="pip install pylibdmtx")
    return make_result(False, result=[], error="no datamatrix found")


# ============ 统一入口 ============
def detect_all_codes(img: np.ndarray) -> dict:
    """一次性试 QR + barcode + datamatrix"""
    out = {"qr": detect_qr(img), "barcode": detect_barcode(img),
           "datamatrix": detect_datamatrix(img)}
    found = []
    for kind, r in out.items():
        if r["ok"]:
            for item in r["result"]:
                found.append({"kind": kind, **item})
    return make_result(bool(found), result=found, detail=out)


def draw_codes(img: np.ndarray, result: dict) -> np.ndarray:
    """绘制识别到的码"""
    out = img.copy()
    for item in result.get("result", []):
        pts = item.get("points")
        rect = item.get("rect")
        if pts:
            pts_arr = np.array(pts, dtype=np.int32)
            cv2.polylines(out, [pts_arr], True, (0, 255, 0), 2)
            tl = tuple(pts_arr[0])
        elif rect:
            x, y, w, h = rect
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            tl = (x, y)
        else:
            continue
        cv2.putText(out, str(item.get("data", ""))[:20], (tl[0], tl[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out
