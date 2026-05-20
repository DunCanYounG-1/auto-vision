"""YOLO11 / YOLOv8 后处理（对应 rknn_model_zoo 优化版输出: 三尺度 box+conf+sum_conf）.

原始参考: https://github.com/airockchip/rknn_model_zoo/blob/main/examples/yolo11/python/yolo11.py
本实现保持与原版兼容，支持 box/conf 分离的 9-tensor 输出（YOLO11 推荐量化版）.
"""

import cv2
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dfl(x):
    """Distribution Focal Loss 解码.
    x: (1, 4*reg_max, H, W) → (1, 4, H*W) 表示距离 left/top/right/bottom
    """
    n, c, h, w = x.shape
    reg_max = c // 4
    x = x.reshape(n, 4, reg_max, h * w).transpose(0, 1, 3, 2)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    x = x / x.sum(axis=-1, keepdims=True)
    proj = np.arange(reg_max, dtype=np.float32)
    return (x * proj).sum(axis=-1)


def yolo11_decode(outputs, in_size, conf_th, iou_th, ratio, pad_l, pad_t,
                  n_classes=80):
    """outputs（rknn_model_zoo YOLO11 优化版）:
        9 个 tensor，3 个 scale (stride 8/16/32)，每个 scale 3 个：
        [box(1,64,H,W), conf(1,n_classes,H,W), sum_conf(1,1,H,W)]
    """
    boxes_all = []
    strides = [8, 16, 32]

    for i, stride in enumerate(strides):
        if i * 3 + 1 >= len(outputs):
            continue
        box = outputs[i * 3].astype(np.float32)
        conf = outputs[i * 3 + 1].astype(np.float32)

        _, _, h, w = box.shape
        ltrb = dfl(box)                    # (1, 4, H*W)
        l, t, r, b = ltrb[0]

        gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        gx_flat = gx.ravel().astype(np.float32) + 0.5
        gy_flat = gy.ravel().astype(np.float32) + 0.5

        x1 = (gx_flat - l) * stride
        y1 = (gy_flat - t) * stride
        x2 = (gx_flat + r) * stride
        y2 = (gy_flat + b) * stride

        conf_flat = sigmoid(conf[0].reshape(n_classes, -1))
        cls_id = conf_flat.argmax(axis=0)
        cls_score = conf_flat.max(axis=0)

        keep = cls_score >= conf_th
        if not np.any(keep):
            continue
        idx = np.where(keep)[0]
        for j in idx:
            boxes_all.append([x1[j], y1[j], x2[j], y2[j],
                              float(cls_score[j]), int(cls_id[j])])

    if not boxes_all:
        return []
    arr = np.array(boxes_all, dtype=np.float32)

    # NMS via OpenCV (xywh)
    xywh = arr[:, :4].copy()
    xywh[:, 2] -= xywh[:, 0]
    xywh[:, 3] -= xywh[:, 1]
    idx = cv2.dnn.NMSBoxes(
        bboxes=xywh.tolist(),
        scores=arr[:, 4].tolist(),
        score_threshold=float(conf_th),
        nms_threshold=float(iou_th),
    )
    if idx is None or len(idx) == 0:
        return []
    idx = idx.flatten() if hasattr(idx, "flatten") else np.array(idx).flatten()
    kept = arr[idx]

    # 反 letterbox
    kept[:, [0, 2]] = (kept[:, [0, 2]] - pad_l) / ratio
    kept[:, [1, 3]] = (kept[:, [1, 3]] - pad_t) / ratio
    return kept.tolist()


def draw_boxes(img, boxes, labels):
    for x1, y1, x2, y2, score, cls in boxes:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        txt = f"{labels[int(cls)]}:{score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), (0, 0, 255), -1)
        cv2.putText(img, txt, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
