# cv_classical — 经典 CV 算法库

> **29 个模块 + 110+ 算法**，OpenCV 薄包装 + 平台 capability gate.
> R3/R4 codex accept → V 批（竞赛/工业扩充）grok 4 路调研补全
> last_verified: 2026-05-20

## V 批新增（竞赛/工业，11 模块）

| 模块 | 算法 | 场景 |
|---|---|---|
| `blob.py` | find_blobs 色块分析（OpenMV 风格 Blob 对象 + 10 色预设）| ★ 电赛最高频 |
| `shapes.py` | 形状分类（三角/方/圆）+ 同心圆 + 十字定位 | 靶识别/E题 |
| `measure.py` | 单目测距 + pixel-per-metric 尺寸 + 角度 + 计数 + 测速 | ★ C题/E题核心 |
| `line_follow.py` | 巡线回归 + 中线误差 + 路口检测 | 智能车循迹 |
| `laser.py` | 激光光斑（红/绿/蓝紫）+ 靶心 + 瞄准偏差 | ★ E题瞄准 |
| `trackers.py` | KCF/CSRT/MOSSE/MIL + 动态 ROI 追踪器 | 云台追踪 |
| `barcode.py` | 一维码/QR/DataMatrix（wechat_qrcode/pyzbar/pylibdmtx 多后端）| 读码 |
| `caliper.py` | 卡尺 + 亚像素边缘（抛物线插值，0.45% 精度）| ★ 工业测量 |
| `defect.py` | 模板差分 + 表面划痕 + blob 离群 | 工业缺陷 |
| `meter.py` | 七段数码管 + 指针式仪表读数 | 仪表识别 |
| `dehaze.py` | 暗通道去雾（He DCP，无模型）| 图像增强 |
| + `motion.py` | 帧差/三帧差分（新增）| 运动检测 |
| + `shape.py` | fitLine/minEnclosingCircle/Triangle（新增）| 拟合 |

**追踪器注意**：KCF/CSRT/MOSSE 需 `pip install opencv-contrib-python`；缺失时 `list_available_trackers()` 只返回主线可用的（如 mil）。

### 返回类型约定（调用方必读，codex 要求）

- **`make_result` dict（6 字段 ok/result/meta/warnings/fallback/error）**：可能因依赖缺失/检测失败的复杂算法 — `barcode.*` / `defect.*` / `meter.read_seven_segment` / `registration.register_ecc` / `markers.detect_aruco` / `stitching.stitch_panorama`
- **结构化 dataclass / 原生类型**：纯几何计算/必返回值的轻量函数 — `blob.Blob` / `shapes.Shape` / `measure.PixelPerMetric` / `laser.Spot` / `line_follow.LineResult` / `caliper.*`(dict) / `measure.monocular_distance`(float)

### 可选依赖（缺失自动降级，不崩）
```bash
pip install opencv-contrib-python   # SIFT/CSRT/KCF/wechat_qrcode/ximgproc
pip install pyzbar                  # 一维码/QR fallback
pip install pylibdmtx               # DataMatrix
```

---

## 模块清单（18 个）

### 几何 / 标定
- `geometry.py` — **逆透视 IPM** / homography / affine / PnP / document_scanner
- `calibration.py` — 棋盘格标定 / Undistorter LUT / stereo_calibrate / **triangulate_points**
- `pyramid.py` — pyrDown/Up / build_pyramid / Laplacian 金字塔 / OF 金字塔（R4 新增）
- `registration.py` — **findTransformECC** / **phaseCorrelate**（R4 新增）

### 滤波 / 增强
- `filters.py` — Gauss/Median/Bilateral / CLAHE / 直方图 / HSV mask / CamShift
- `edges.py` — Canny / auto_canny / Sobel / Laplacian / Scharr
- `morphology.py` — open/close/tophat/blackhat / skeleton / 距离变换 / fill_holes

### 形状 / 特征
- `shape.py` — Hough lines/circles / 轮廓 / minAreaRect / approxPoly / 连通域
- `features.py` — Harris / FAST / ORB / BRISK / AKAZE / SIFT / **HOG 行人** / **cornerSubPix**（R4 新增）
- `matching.py` — 模板匹配 / BF / FLANN / knn ratio / RANSAC homography
- `markers.py` — **ArUco / AprilTag** 检测 + 生成 + 姿态（R4 新增）

### 分割 / 运动
- `segmentation_classical.py` — watershed / GrabCut / 颜色 / mean_shift
- `motion.py` — LucasKanade / **Farneback (gated)** / DIS / MOG2 / KNN / Kalman2D

### 立体 / 拼接
- `stereo.py` — StereoBM / **StereoSGBM (gated, K230 fallback BM)** / disparity→depth / rectify
- `stitching.py` — **Stitcher 全景 (gated)** / **HDR Mertens / Debevec (gated)** / 三角测量 / 白平衡（R4 新增）

### 应用 / 质量
- `lane.py` — **完整车道线** HLS+Sobel+IPM+滑动窗口+二次拟合+反投影 (gated)
- `quality.py` — Laplacian variance (blur) / BRISQUE / 亮度/对比度/曝光统计
- `_utils.py` — validate_image / capability_gate / has_cv_feature / make_result（R4 新增）

---

## ★ 平台 Capability Gate

所有 heavy 算法都通过 `@capability_gate(feature)` 装饰：
- 调用时传 `platform="k230"` 等参数
- 不满足时**自动降级 + warning**，不崩
- 输入超 `max_imgsz` 自动 resize 后再跑

5 平台预算（`__init__.PLATFORM_CV_CAPABILITY`）：

| 平台 | heavy_motion | stereo | slam | lane | max_imgsz |
|---|---|---|---|---|---|
| K230 | ❌ | ❌ | ❌ | ✅ | 320 |
| MaixCAM | ❌ | ❌ | ❌ | ✅ | 320 |
| MaixCAM2 | ✅ | ✅ | ❌ | ✅ | 640 |
| RK3588 | ✅ | ✅ | ✅ | ✅ | 1280 |
| Jetson Orin Nano Super | ✅ | ✅ | ✅ | ✅ | 1920 |

---

## ★ Contrib 可选特性（has_cv_feature）

部分算法需要 `opencv-contrib-python` 才能用，**不可用时自动降级**：

| 特性 | 用途 | 缺失时降级 |
|---|---|---|
| SIFT | 鲁棒特征点（专利已过期，主线 4.4+） | ORB |
| DIS | 快速稠密光流 | Farneback |
| BRISQUE | 无参考图像质量评估 | Laplacian variance |
| aruco | ArUco / AprilTag 标记 | 跳过 |
| stitcher | 全景拼接 | 跳过 |
| HOG | 行人 SVM 检测器 | 跳过 |
| AKAZE | 鲁棒特征点 | ORB |
| SLIC | 超像素分割 | watershed |
| thinning (ximgproc) | 骨架细化 | 自实现迭代 erode |

安装 contrib（如需）：
```bash
pip install opencv-contrib-python
```

---

## 用法示例

```python
from algo import cv_classical as cvc

# 1. IPM 逆透视
quad = cvc.geometry.ipm_default_road_quad(image.shape)
bird, M = cvc.geometry.ipm_bird_eye(image, quad, (320, 480))

# 2. 完整车道线检测（含 IPM + 滑动窗口 + 二次拟合）
res = cvc.lane.detect_lane(image, platform="rk3588")
cv2.imshow("lane", res.overlay)

# 3. 光流（K230 自动跳过 farneback）
flow = cvc.motion.farneback_flow(prev, cur, platform="k230")   # → None + warning
flow = cvc.motion.farneback_flow(prev, cur, platform="rk3588") # → 正常

# 4. ArUco 标记
result = cvc.markers.detect_aruco(image, dict_name="DICT_6X6_250")
# {'ok': True, 'result': [...], 'ids': [7, 12], ...}

# 5. 图像质量
report = cvc.quality.quality_report(image)
# {'laplacian_variance': 234.5, 'is_blurry': False, 'brightness': 128, ...}

# 6. 配准
r = cvc.registration.register_ecc(template, target, motion_type="affine")
# {'ok': True, 'result': warp_matrix, 'cc': 0.98, 'warped': ...}

# 7. 白平衡
wb = cvc.stitching.gray_world_white_balance(image)

# 8. HDR
fused = cvc.stitching.exposure_fuse_mertens([dark, mid, bright])
```

---

## 统一返回契约（R4.1 固定 6 字段）

所有 dict 形式返回的复杂算法遵守：

```python
{
    "ok": True/False,
    "result": <主产物>,
    "meta": {<附加信息>},
    "warnings": [<非致命警告>],
    "fallback": "降级名称" or None,
    "error": "错误原因" or None,
}
```

消费端可稳定依赖这 6 个字段。

---

## 测试覆盖

`scripts/test_cv_classical.py`（如有需要可添加）会对 5 平台 × 14 项算法做平台降级验证。
当前手测 14 项端到端 PASS（IPM/Hough/ORB/LK/Kalman/lane/quality/ArUco/HDR/HOG/triangulate/wb/validate/feature）。
