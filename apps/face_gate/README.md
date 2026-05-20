# face_gate — 人脸门禁 demo (P1-6)

> 闭环：detect + align + ArcFace embedding + DB 搜索 + debounce log

## 安装可选依赖

```bash
pip install insightface onnxruntime          # PC / Jetson
pip install insightface onnxruntime-gpu      # Jetson 启 CUDA
```

板端（K230 / MaixCAM）走 RetinaFace+MobileFaceNet RKNN/cvimodel，参考 adapters 生成模板。

## 1. 注册身份

```bash
# 每张清晰正脸照片一次
python apps/face_gate/enroll.py --name Alice --image alice.jpg --db face_db.npz
python apps/face_gate/enroll.py --name Bob   --image bob.jpg   --db face_db.npz
```

## 2. 跑门禁

```bash
# 摄像头
python apps/face_gate/main.py --source 0 --db face_db.npz --show --log gate.jsonl

# RTSP
python apps/face_gate/main.py --source rtsp://... --db face_db.npz --log gate.jsonl

# 上板（RK3588）
python apps/face_gate/main.py --platform rk3588 --source 11 --db face_db.npz --show
```

## 输出

终端：
```
[2026-05-20T11:23:45] ALLOW Alice conf=0.98
[2026-05-20T11:24:01] DENY  unknown conf=0.85
```

`gate.jsonl` 每行 JSON：
```json
{"ts": "2026-05-20T11:23:45", "frame": 234, "name": "Alice",
 "decision": "ALLOW", "bbox": [120, 80, 280, 240], "conf": 0.98}
```

## 阈值经验

- ArcFace 余弦相似度 `recognize_threshold`：0.4-0.6
  - 0.4：宽松，假阳率高（陌生人误识为已知）
  - 0.6：严格，假阴率高（已知人识别不出）

## 安全增强（P2 路线）

- 活体检测（双目深度 / 反射 / 眨眼）
- 戴口罩兼容（FaceX-Zoo / RFB-MFR）
- 防 deepfake 视频回放
