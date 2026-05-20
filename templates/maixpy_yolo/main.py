"""MaixCAM / Pro / 2 上跑 YOLO11n 摄像头检测.

MaixPy v4 高层 API，一行加载，自动跨设备（cvimodel / axmodel 自动识别）.
参考 https://wiki.sipeed.com/maixpy/doc/zh/vision/yolov5.html
"""

from maix import nn, camera, display, image, app, time


MODEL_MUD = "/root/yolo/model/yolo11n.mud"
CONF_TH = 0.5
IOU_TH = 0.45


def main():
    # 一行加载模型（MUD 描述了具体 cvimodel/axmodel + 预处理参数）
    detector = nn.YOLO11(model=MODEL_MUD)
    print(f"[init] {len(detector.labels)} classes, input "
          f"{detector.input_width()}x{detector.input_height()}")

    cam = camera.Camera(
        detector.input_width(),
        detector.input_height(),
        detector.input_format(),
    )
    disp = display.Display()

    frame_cnt = 0
    t_start = time.ticks_ms()

    while not app.need_exit():
        img = cam.read()
        objs = detector.detect(img, conf_th=CONF_TH, iou_th=IOU_TH)
        for o in objs:
            img.draw_rect(o.x, o.y, o.w, o.h,
                          color=image.COLOR_RED, thickness=2)
            img.draw_string(
                o.x, o.y - 16,
                f"{detector.labels[o.class_id]}:{o.score:.2f}",
                color=image.COLOR_RED, scale=1.5,
            )

        # FPS 显示
        frame_cnt += 1
        if frame_cnt % 30 == 0:
            t_now = time.ticks_ms()
            fps = 30 * 1000 / (t_now - t_start)
            t_start = t_now
            print(f"[fps] {fps:.1f}")
        img.draw_string(5, 5, f"FPS: {frame_cnt}", color=image.COLOR_GREEN, scale=1.2)

        disp.show(img)


if __name__ == "__main__":
    main()
