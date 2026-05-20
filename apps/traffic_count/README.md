# traffic_count — 车流统计 demo

> auto-vision 完整闭环演示：detector + tracker + LineZone + 自适应 scheduler

## 闭环验证（codex R3 验收标准）

```bash
# 在 PC 上跑（用 ultralytics yolo11n.pt）
python apps/traffic_count/main.py --platform pc --source video.mp4 \
    --model /tmp/auto_vision_smoke/yolo11n.pt --show

# 在 RK3588 上跑（同一个 main.py，平台一改即可）
python apps/traffic_count/main.py --platform rk3588 --source 11 \
    --model /home/rock/yolo11s.rknn --show
```

## 自适应行为
- 启动用 task_policy.yaml 内 detection.<platform> 的默认配置
- 运行时 AdaptiveScheduler 监控 FPS 自动调节 imgsz / 跳帧
- 按 LineZone 划定计数线，UP/DOWN 实时累加

## 输出
- 终端：每 30 帧打印 scheduler 快照 + UP/DOWN 计数
- `--show`：实时画面
- `--save-log events.jsonl`：每帧 JSON 日志
