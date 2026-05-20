# policies/ — 自适应引擎的核心配置

> 来自 R3 设计：三层自适应（静态 profile + 离线 tuner + 运行时 scheduler）

---

## 文件职责

| 文件 | 作用 | 谁改 |
|---|---|---|
| `device_profile.yaml` | 5 平台硬件画像（TOPS/RAM/NPU/transport）| skill 维护者，**出厂常量** |
| `task_policy.yaml` | 3 任务 × 5 平台 → 推荐 model/imgsz/quant/tracker | skill 维护者，**默认配置** |
| `<device_id>_auto_tuned.yaml` | benchmark_tuner 实测后写入 | 自动生成，**用户每台板独立** |

---

## 加载优先级（从高到低）

```
1. policies/<device_id>_auto_tuned.yaml   ← 最高优先级（实测最优）
2. policies/task_policy.yaml               ← 通用默认
3. PLATFORM_CAPABILITY in algo/<task>.py   ← 硬编码兜底
```

---

## 验证

```bash
python schema/pipeline_config.py --validate policies/task_policy.yaml
```

---

## 修改后必须做

1. `python schema/pipeline_config.py --validate` 校验
2. 至少在 1 个真机跑 `tools/benchmark_tuner.py` 验证可行
3. 更新 `model_zoo/manifest.yaml` 对应行
