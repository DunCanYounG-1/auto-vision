# Autopilot 自主模式（phase-based 一键流水线）

> 借鉴 [NVIDIA-AI-IOT/DeepStream_Coding_Agent](https://github.com/NVIDIA-AI-IOT/DeepStream_Coding_Agent) 的 `deepstream-import-vision-model` 设计：把训练→转换→部署→benchmark→报告做成 phase-based 自主编排，agent 中途**checkpoint** 检查每个阶段产物，失败自动诊断。

---

## 1. 两种使用模式

### 1.1 指导模式（默认，human-in-loop）
agent 按 `recipes\yolo_workflow.md` 逐步给出命令，**用户每步确认**。
适合：第一次接触某个平台、要学习每个环节。

### 1.2 自主模式（autopilot）
agent 把 5 阶段串起来一次跑完，**只在失败或需要决策时打断**。
适合：已经熟悉流程，要把一批模型快速过水线。

触发方式：用户说"自主跑通"、"autopilot 跑 YOLO11n 上 RK3588"、"一条龙跑"。

---

## 2. 五阶段编排（Phase-based）

```
┌──── Phase 1: 预飞行 ────┐  ┌──── Phase 2: 模型获取 ────┐
│ • 平台探测 detect.py    │  │ • PT/ONNX 是否存在        │
│ • env_check 工具链就绪  │  │ • 否则触发训练流程        │
│ • 网络/Docker/USB 通    │  │ • onnx 自检 (动态轴/输出) │
│ • 校准集 ≥ 200 张       │  │ • onnxsim 简化            │
└──────────┬──────────────┘  └──────────┬────────────────┘
           ▼                            ▼
┌──── Phase 3: 转换+量化 ──┐  ┌──── Phase 4: 部署 ────────┐
│ • convert.py --mode=run  │  │ • transport 选择          │
│ • 量化精度对比 (PC vs    │  │ • deploy.py 上板          │
│   板端模拟器，cos sim)   │  │ • camera_probe 自检       │
│ • 失败自动诊断 (查算子) │  │ • 失败自动 rollback       │
└──────────┬───────────────┘  └──────────┬────────────────┘
           ▼                             ▼
┌──── Phase 5: 验证+报告 ──────────────────────────────────┐
│ • benchmark.py 跑 100 iter                              │
│ • 端到端冒烟测试（一张图 vs PC ONNX baseline）          │
│ • 生成 markdown 报告（含 FPS / mAP / cos sim / 截图）   │
└──────────────────────────────────────────────────────────┘
```

每个阶段有**显式的 success / fail 标志**（产物文件存在 + 内容校验），失败时 agent 必须**停下来诊断**而不是盲推。

---

## 3. 编排脚本（agent 内部用）

```bash
# Phase 1: 预飞行
python scripts\detect.py --host $IP --register-as $ALIAS || exit 1
python scripts\env_check.py --target $TARGET || { echo "缺依赖"; exit 1; }

# Phase 2: 模型获取
[ -f best.onnx ] || yolo export model=best.pt format=onnx opset=12 simplify=True imgsz=$IMGSZ dynamic=False
python -c "import onnx; m=onnx.load('best.onnx'); onnx.checker.check_model(m); print('onnx ok')" || exit 1

# Phase 3: 转换 + 量化
python scripts\convert.py --target $TARGET --onnx best.onnx --calib data\calib\ --imgsz $IMGSZ --mode run --output model.$EXT || exit 1

# Phase 4: 部署 + 摄像头自检
python scripts\deploy.py --via ssh --alias $ALIAS --model model.$EXT --remote /home/$USER/ || exit 1
python scripts\camera_probe.py --alias $ALIAS --target $TARGET --output probe.jpg || exit 1

# Phase 5: benchmark + 报告
python scripts\benchmark.py --alias $ALIAS --target $TARGET --model /home/$USER/model.$EXT --iters 200 --output reports\$ALIAS.md
```

---

## 4. 失败诊断决策树

| 失败阶段 | 诊断动作 | 决策 |
|---|---|---|
| Phase 1: env_check 缺 nncase | 给出 pip 安装命令 | 让用户跑后 retry |
| Phase 1: docker 未装 | 给出 docker 安装链接 | 阻塞 |
| Phase 2: ONNX 含动态轴 | 自动重 export `dynamic=False` | 自愈 |
| Phase 2: onnx.checker fail | 报告异常算子 | 阻塞（需用户决定） |
| Phase 3: 转换报"unsupported op" | grep `knowledge\errors.md` + `references\op_support.md` | 提建议（换 opset / 改算子） |
| Phase 3: 量化掉点 > 3% | 检查校准集大小、扩到 500 张 retry | 半自愈 |
| Phase 4: SSH 不通 | 引导跑 `transport.py exec --via ssh --alias $A "uname -a"` 诊断 | 阻塞 |
| Phase 4: 摄像头黑屏 | 引导查 `dmesg` / `v4l2-ctl --list-devices` | 阻塞 |
| Phase 5: FPS < 期望 | 提示开多核 / 升级 imgsz=320 / FP16→INT8 | 建议 |

---

## 5. 产物清单（每次 autopilot 跑完应有）

```
runs\<alias>_<timestamp>\
├── 00_env_check.log
├── 01_onnx_info.json          (opset, inputs, outputs)
├── 02_model.<ext>              (kmodel/cvimodel/axmodel/rknn/engine)
├── 03_quant_report.json        (cos sim per layer, 量化前后 mAP)
├── 04_deploy.log
├── 05_probe.jpg                (摄像头自检帧)
├── 06_benchmark.md             (FPS / 延迟 / 资源占用)
└── 99_summary.md               (一页总结)
```

> 类似 DeepStream skill 的"artifact-driven success signals"理念：**没有产物 = 没跑通**，不接受口头承诺。

---

## 6. 触发自主模式的标准 prompt

用户对 Claude 说：
```
请用 auto-vision skill 的 autopilot 模式，把 best.pt 转成 yolo11n 部署到我的 rk3588-lab（已注册），
imgsz=640 INT8 量化，校准集 data\calib\。跑完给我 benchmark 报告。
```

agent 应：
1. 把上面 5 个 Phase 排成 todo（TaskCreate）
2. 每个 Phase 完成后 TaskUpdate
3. 失败按第 4 节决策树处理
4. 最后输出 `99_summary.md` 路径

---

## 7. 与"指导模式"的对比

| 维度 | 指导模式 | 自主模式 (autopilot) |
|---|---|---|
| 用户介入 | 每步确认 | 仅失败 / 关键决策 |
| 适合 | 学习 / 调试 | 量产 / 批量 |
| 失败处理 | 用户自己排查 | agent 自动诊断 |
| 产物 | 单个模型文件 | 完整 runs/ 目录 |
| 入口文档 | `recipes\yolo_workflow.md` | 本文件 |
