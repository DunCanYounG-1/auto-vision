# 一分钟跑通 auto-vision

> codex R3 收尾建议项 #1：一个 task_policy、一个平台、一条命令、一个输出目录

---

## 30 秒：纯文档校验

```bash
conda activate yolo_env
cd %USERPROFILE%\.claude\skills\auto-vision

python schema\pipeline_config.py --validate policies\task_policy.yaml
# 输出: [stats] 20 (task, platform) configs found / [ok] all configs valid
```

## 60 秒：单平台 adapter 生成 → 看产物

```bash
python -c "import sys, tempfile; sys.path.insert(0, '.'); from adapters import make_adapter; out=tempfile.mkdtemp(); make_adapter('rk3588', 'detection', {'imgsz': 640}).generate(out, 'yolo11s.rknn'); print(out)"

# 输出 e.g.: C:\Users\A\AppData\Local\Temp\tmpXXX
# 进去看 main.py + postprocess.py + labels.txt
```

## 90 秒：自适应候选剪枝

```bash
python tools\budget_pruner.py --profile policies\device_profile.yaml \
    --platform rk3588 --task detection

# 输出 12 候选 + 每个 rationale（"NPU 6 TOPS → model yolo11s | max_imgsz 640 → 640..."）
```

## 真上板（如果有 RK3588 板子）

```bash
# Step 1：训练（PC，可跳过用预训练）
yolo export model=yolo11s.pt format=rknn name=rk3588 imgsz=640 int8=True

# Step 2：注册板子到 ssh-skill
python scripts\detect.py --host 192.168.1.30 --user rock --password rock \
    --register-as rk3588-lab

# Step 3：用 R3 adapter 生成 main.py 工程
python -c "
import sys; sys.path.insert(0, '.')
from adapters import make_adapter
make_adapter('rk3588', 'detection', {'imgsz': 640, 'npu_core_mask': 'NPU_CORE_0_1_2'}).generate('./run/rk3588', 'yolo11s.rknn')
"

# Step 4：部署 + 跑
python scripts\deploy.py --via ssh --alias rk3588-lab \
    --src .\run\rk3588\ --remote /home/rock/yolo/ \
    --run "cd /home/rock/yolo && python3 main.py --model yolo11s.rknn --source 11"

# Step 5：（可选）benchmark + tune
python tools\benchmark_tuner.py --alias rk3588-lab --platform rk3588 \
    --task detection --target-fps 30
# → 输出 policies/rk3588_lab_auto_tuned.yaml（实测最优配置）
```

---

## 一分钟产物对比表

| 命令 | 输出 |
|---|---|
| schema validate | 20 configs OK |
| adapter generate | rk3588 main.py + postprocess.py + labels.txt |
| budget_pruner | 12 候选 + rationale |

3 条命令证明 R3 三层架构（schema / adapter / pruner）全部可跑。
