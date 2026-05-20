# auto-vision R3 验收报告

> 用途：保留 R3 实施完成时的基线快照，便于未来回归对比。
> 日期：2026-05-20
> 评审：codex (3 轮辩论后 accept) + opus 实施

---

## 1. 擂台辩论摘要

| 轮次 | 我方提案 | codex 反馈 | 评级 |
|---|---|---|---|
| R0 | 现有"YOLO 部署脚手架"（53 文件） | 11 模块缺失 | reject |
| R1 | 60 新文件 + 11 任务 + 3 层引擎 | "铺摊子" 5 必改 | `accept_with_changes` |
| R2 | 收敛 35 文件 + 3 P0 任务 + Savant adapter + BoxMOT/PaddleOCR | 5 minor changes | `accept_with_minor_changes` |
| R3 | 37 文件全部吸收：拆 maix、砍 denoise、schema dataclass、motmetrics optional、剪枝可解释 | 红线 5 条 | **`accept`** ✅ |
| 实施 | 21 个新 Python 文件 + 6 个 YAML + 4 个 README | "完成 accept 闭环" | **认证完毕** |

---

## 2. 验收数据快照（实测）

### 2.1 编译/导入
- 21 个新 Python 文件全部 `py_compile` 通过（fail=0）
- 21 个文件全部 import smoke 通过
- 所有 R3 模块联调真跑成功

### 2.2 算法层（algo/）
- supervision: 0.28.0（统一 Detections 接口已生效）
- BoxMOT: 18.0.0（ByteTrack/BoT-SORT 真初始化成功）
- PaddleOCR: optional（缺时自动 fallback 不崩）

### 2.3 适配器层（adapters/）— codex 验收核心
**同 task_policy.yaml 在 4 平台生成不同执行路径**：

| 平台 | 主程序风格 | 模型 | 配套文件 |
|---|---|---|---|
| K230 | CanMV MicroPython | .kmodel | main.py + model/ + labels.txt |
| MaixCAM2 | MaixPy v4 nn.YOLO11 | .axmodel | main.py + model/.mud + labels.txt |
| RK3588 | cv2 + GStreamer 三线程 | .rknn | main.py + postprocess.py + labels.txt |
| Jetson Orin Nano Super | Savant YAML + ultralytics fallback | .engine | savant.yml + main.py + README.md |

### 2.4 自适应引擎
- **budget_pruner** 候选数：K230=2 / RK3588=12 / Jetson=18 （都 ≤18 ✅，理论上限达成）
- **scheduler** 100 帧自适应：温度 72°C 触发降档逻辑工作
- **schema** 校验：20 (task, platform) configs / 0 errors

### 2.5 image_quality
- lowlight 经典增强（gamma + CLAHE）：在 mean=29 暗图上 → mean=113，**+83.9 亮度提升**
- ISP autotune 三场景预设：indoor / outdoor / lowlight

### 2.6 eval
- detection: ultralytics .val() 直通
- mot: py-motmetrics optional，缺时返回 `{status: missing_dependency}`

---

## 3. codex 红线遵守证明

| 红线 | 验证 |
|---|---|
| 不新增训练链路 | 仅复用 ultralytics export，无任何 train 函数 |
| 不写巨类 adapter | 每 adapter ≤ 200 行（maix_base 116 / k230_canmv 105 / rk3588_gst 173 / jetson_savant 145） |
| Jetson 不复刻 DeepStream | jetson_savant.py 仅生成 YAML，不写 GStreamer pipeline 代码 |
| optional 依赖不阻塞核心 | motmetrics/paddleocr/supervision 缺时 fallback，detection/tracking 主链路始终能跑 |
| capability 不满足不崩 | base.py `_enforce_capability` 全用 warnings.warn + 自动降档 |

---

## 4. 已知边界

| 项目 | 状态 | 说明 |
|---|---|---|
| K230 postprocess.py | 骨架（实施期可拷 K230_training_scripts/post.py） | CanMV 限于 ulab.numpy |
| RK3588 NPU 推理 | 需 x86 Linux 转换 + 板端 librknnrt | Windows 不能转 |
| Jetson Savant pipeline | 需用户装 docker pull | 框架仅生成 YAML，不预装 |
| PaddleOCR on Jetson | 用户需自行 pip install paddleocr | 装好后自动启用 |
| BoxMOT C++ | 仅 RK3588 启用，需自行 cmake | Python 版本默认 |

---

## 5. 验收命令（可直接复跑）

```bash
# 0. 环境
conda activate yolo_env

# 1. schema 校验
python schema/pipeline_config.py --validate policies/task_policy.yaml
# → [stats] 20 (task, platform) configs found / [ok] all configs valid

# 2. 三平台候选剪枝对比
for plat in k230 rk3588 jetson_orin_nano_super; do
  python tools/budget_pruner.py --profile policies/device_profile.yaml --platform $plat --task detection
done

# 3. 算法层端到端
python -c "
import sys; sys.path.insert(0, '.')
from algo.detection import Detector
d = Detector(platform='pc', config={'imgsz': 320, 'model': 'yolo11n'},
             model_path='/tmp/auto_vision_smoke/yolo11n.pt')
import numpy as np
out = d.predict((np.random.rand(480,640,3)*255).astype(np.uint8))
print('OK', type(out).__name__, len(out.xyxy))
"

# 4. adapter 生成 4 平台 demo
python -c "
import sys, tempfile, os; sys.path.insert(0, '.')
from adapters import make_adapter
tmp = tempfile.mkdtemp()
for plat in ['k230', 'maixcam2', 'rk3588', 'jetson_orin_nano_super']:
    a = make_adapter(plat, 'detection', {'imgsz': 320 if plat=='k230' else 640})
    a.generate(os.path.join(tmp, plat), 'model.bin')
print('生成于', tmp)
"
```

---

## 6. R3 文件清单（37 触动）

```
新增 21 个 .py:
  algo/{base,detection,tracking,ocr,__init__}.py (5)
  adapters/{maix_base,k230_canmv,maixcam_maixpy,rk3588_gst,jetson_savant,__init__}.py (6)
  runtime/scheduler.py (1)
  tools/{budget_pruner,benchmark_tuner}.py (2)
  image_quality/{isp_autotune,lowlight}.py (2)
  eval/{eval_detection,eval_mot}.py (2)
  schema/pipeline_config.py (1)
  apps/{traffic_count,ocr_meter}/main.py (2)

新增 6 个 YAML/MD:
  policies/{device_profile,task_policy}.yaml + README.md (3)
  model_zoo/manifest.yaml (1)
  apps/{traffic_count,ocr_meter}/config.yaml (2)

新增 4 个 README + 1 个 .python-version + 3 个辩论存档 (.iter/*)
```

---

## 7. 下一步（codex 建议的"发布化"，非阻塞）

- [x] examples/acceptance_report.md （本文件）
- [x] benchmark_tuner JSON schema 示例
- [x] extras 依赖分组提示
- [ ] P1 路线（face_pipeline / denoise / segmentation）放 .iter/P1_roadmap.md
