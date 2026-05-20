# CI/CD GitHub Actions 模板说明

> 把 `.github/workflows/` 下的 yaml 复制到你的项目 `.github/workflows/`，按需调整。

## 流水线总览

```
push 权重
    ↓
[export-onnx.yml]              ubuntu-22.04
    ├─ yolo export format=onnx
    ├─ onnx checker
    └─ artifact: model-onnx
              ↓
   ┌──────────┼──────────┬────────────┐
   ▼          ▼          ▼            ▼
[rk3588]  [maixcam] [maixcam2]  [jetson]
toolkit2   tpu-mlir  pulsar2    trtexec
docker     docker    docker     self-hosted
   ↓          ↓          ↓            ↓
artifact: artifact: artifact: artifact:
.rknn     .cvimodel .axmodel  .engine
   ↓                                  ↓
[smoke-test-board.yml]  (self-hosted on 真机)
   ├─ 拉模型到板端
   ├─ 跑一张图
   └─ 验证 shape & smoke ok
```

## 自托管 Runner 配置

部分 workflow 需要在真机注册 GitHub self-hosted runner：

- **Jetson Orin Nano Super**：在板上跑 `./config.sh --url ... --token ... --labels jetson-orin-nano-super`
- **RK3588**：同上，labels `rk3588`

参考：https://docs.github.com/en/actions/hosting-your-own-runners/managing-self-hosted-runners

## 推荐分支策略

- `main` → 触发 export-onnx 自动转换
- `release/*` → 触发 smoke-test-board 上板验证
- 不要让转换 workflow 直接 push 到生产板，**强制走 OTA 灰度**（见 `recipes/ops.md`）

## 与本 skill 的 `scripts/` 关系

| 本地手动 | CI 等价 workflow |
|---|---|
| `python scripts/convert.py --target rk3588 ...` | `convert-rk3588.yml` |
| `python scripts/convert.py --target jetson ...` | `convert-jetson.yml` |
| `python scripts/convert.py --target maixcam ...` | `convert-maixcam.yml` |
| `python scripts/benchmark.py ...` | `smoke-test-board.yml` |
| `python scripts/ota.py --promote ...` | 单独 release workflow（建议手动触发）|

## 注意事项

- 不要把模型权重 commit 进 git（用 LFS 或外部存储）
- 校准集放云存储（S3 / OSS），CI 时 `aws s3 cp` 拉
- TRT engine **不可跨机器复用**，必须在目标 GPU 自托管 runner 生成
- rknn-toolkit2 在 GitHub Actions 的免费 ubuntu-22.04 runner 上够用，需要 ~5GB 磁盘
- MaixCAM (tpu-mlir) Docker 镜像大（~10GB），首次拉取慢
