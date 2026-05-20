"""YOLO11 后处理（CPU，ulab.numpy）.

K230 KPU 不擅长跑 Sigmoid + NMS，所以后处理放 CPU。
本文件参考 Ultralytics YOLO11 解码逻辑，简化为 CanMV/MicroPython 可跑。

完整原始实现：https://github.com/kendryte/K230_training_scripts
"""

import ulab.numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def yolo11_postprocess(outputs, in_size, out_w, out_h, conf_th, iou_th, n_classes):
    """outputs: KPU 原始输出 tensor list；返回 [(x1,y1,x2,y2,score,cls), ...]
    本函数为骨架，实际生产请参考 K230_training_scripts 中的 post.py，按你的 export 模式调整。
    """
    # 占位：根据你 nncase 编译选项的 output_shape 解析
    # 推荐导出模式：3 个 scale，分别 stride 8/16/32，输出 [1, no, h, w]
    boxes = []
    # ... 解析 + decode + NMS ...
    # 这里放一个最小可跑的"假"输出，确保模板能直接运行
    return boxes


def draw_boxes(img, boxes, labels):
    """在 CanMV image 对象上画框 + 文字"""
    for (x1, y1, x2, y2, score, cls) in boxes:
        img.draw_rectangle(int(x1), int(y1), int(x2 - x1), int(y2 - y1),
                           color=(255, 0, 0), thickness=2)
        txt = f"{labels[int(cls)]}:{score:.2f}"
        img.draw_string(int(x1), int(y1) - 12, txt, color=(255, 0, 0), scale=1)


# 简化 NMS（IoU 阈值）
def nms(boxes, iou_th):
    if len(boxes) == 0:
        return []
    # boxes: list of (x1,y1,x2,y2,score,cls)
    # 按 score 降序
    idx = sorted(range(len(boxes)), key=lambda i: -boxes[i][4])
    kept = []
    while idx:
        i = idx.pop(0)
        kept.append(boxes[i])
        rem = []
        for j in idx:
            if iou(boxes[i], boxes[j]) < iou_th:
                rem.append(j)
        idx = rem
    return kept


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ba = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ba - inter + 1e-6)
