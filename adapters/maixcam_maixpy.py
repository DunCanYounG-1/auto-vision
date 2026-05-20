#!/usr/bin/env python3
"""adapters/maixcam_maixpy.py — MaixCAM / Pro / 2 MaixPy v4 适配器.

特点：
    - MaixPy 提供高层 nn.YOLO11 等 API，代码极简
    - 同一份 main.py 跑 MaixCAM (cvimodel) 和 MaixCAM2 (axmodel)，差异在 .mud 文件
    - 走 MaixPy 内置 tracker（性能 OK）或 BoxMOT（仅 MaixCAM2）
"""

from __future__ import annotations

from pathlib import Path

from .maix_base import MaixBaseAdapter


MAIXPY_MAIN_TEMPLATE = """\
\"\"\"{platform} MaixPy {task} (auto-vision 自动生成).
target: {target_fps} FPS @ {imgsz}x{imgsz}
模型：从 model/{mud_filename} 自动选 cvimodel / axmodel
\"\"\"

from maix import nn, camera, display, image, app, time

MODEL_MUD = "/root/{task}/model/{mud_filename}"
CONF_TH = {conf_th}
IOU_TH = {iou_th}


def main():
    detector = nn.YOLO11(model=MODEL_MUD)
    print(f"[init] classes={{len(detector.labels)}}, "
          f"input={{detector.input_width()}}x{{detector.input_height()}}")

    cam = camera.Camera(detector.input_width(), detector.input_height(),
                        detector.input_format())
    disp = display.Display()

    frame_cnt = 0
    t_start = time.ticks_ms()
    while not app.need_exit():
        img = cam.read()
        objs = detector.detect(img, conf_th=CONF_TH, iou_th=IOU_TH)
        for o in objs:
            img.draw_rect(o.x, o.y, o.w, o.h,
                          color=image.COLOR_RED, thickness=2)
            img.draw_string(o.x, max(0, o.y - 16),
                            f"{{detector.labels[o.class_id]}}:{{o.score:.2f}}",
                            color=image.COLOR_RED, scale=1.5)
        frame_cnt += 1
        if frame_cnt % 30 == 0:
            now = time.ticks_ms()
            fps = 30 * 1000 / (now - t_start)
            t_start = now
            print(f"FPS: {{fps:.1f}}")
        disp.show(img)


if __name__ == "__main__":
    main()
"""


class MaixCAMAdapter(MaixBaseAdapter):
    """MaixCAM / MaixCAM-Pro 用 cvimodel；MaixCAM2 用 axmodel"""

    def _model_format(self):
        if self.platform == "maixcam2":
            return "axmodel"
        return "cvimodel"

    def _template_dir(self):
        return Path(__file__).resolve().parents[1] / "templates" / "maixpy_yolo"

    def render_main_py(self, output_dir: Path):
        cfg = self.policy
        content = MAIXPY_MAIN_TEMPLATE.format(
            platform=self.platform,
            task=self.task,
            target_fps=cfg.get("target_fps", 30),
            imgsz=cfg.get("imgsz", 320),
            mud_filename=cfg.get("mud_filename", "yolo11n.mud"),
            conf_th=cfg.get("conf_th", 0.5),
            iou_th=cfg.get("iou_th", 0.45),
        )
        (output_dir / "main.py").write_text(content, encoding="utf-8")
