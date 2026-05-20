# ocr_meter — OCR 读表 demo

> 演示 auto-vision 的 OCR 两阶段 pipeline。

## 运行

```bash
# PC：直接用 PaddleOCR 读单张图
pip install paddleocr     # 首次需要装
python apps/ocr_meter/main.py --platform pc --source ./meter_test.jpg --show

# 配合 ROI 检测器（先 YOLO 找表盘，再 OCR）
python apps/ocr_meter/main.py --platform pc --source video.mp4 \
    --roi-detector /tmp/auto_vision_smoke/yolo11n.pt --show

# RK3588 （板端有 paddleocr 或 rknn_model_zoo PPOCR）
python apps/ocr_meter/main.py --platform rk3588 --source 0 --show
```

## 闭环

- 用本 skill 的 `algo.OCRPipeline` 统一接口
- 支持 ROI 优化（先 detection 缩小搜索范围 → 提速 5×）
- 输出 sv.Detections 含 `data["text"]`
