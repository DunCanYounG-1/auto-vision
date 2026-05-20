"""Jetson 直接调 TensorRT Python API（非 Ultralytics 封装）.

适合：自定义 plugin / 复杂 pipeline / 极致性能调优。
依赖：tensorrt（JetPack 自带）、pycuda、opencv-python

参考：https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html
"""

import argparse
import time

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa


TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTInfer:
    def __init__(self, engine_path: str):
        runtime = trt.Runtime(TRT_LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Allocate buffers
        self.inputs, self.outputs, self.bindings = [], [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape))
            host = cuda.pagelocked_empty(size, dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            entry = {"name": name, "host": host, "dev": dev,
                     "shape": tuple(shape), "dtype": dtype}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)

    def infer(self, x: np.ndarray):
        # x: [1,3,H,W] FP32 / FP16
        np.copyto(self.inputs[0]["host"], x.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["dev"], self.inputs[0]["host"], self.stream)
        for i, e in enumerate(self.inputs + self.outputs):
            self.ctx.set_tensor_address(e["name"], e["dev"])
        self.ctx.execute_async_v3(self.stream.handle)
        for e in self.outputs:
            cuda.memcpy_dtoh_async(e["host"], e["dev"], self.stream)
        self.stream.synchronize()
        return [e["host"].reshape(e["shape"]) for e in self.outputs]


def preprocess(img, in_size=640):
    h, w = img.shape[:2]
    r = min(in_size / h, in_size / w)
    nh, nw = int(h * r), int(w * r)
    img_r = cv2.resize(img, (nw, nh))
    canvas = np.full((in_size, in_size, 3), 114, dtype=np.uint8)
    top = (in_size - nh) // 2
    left = (in_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img_r
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    canvas = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return canvas, r, (left, top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    trt_inf = TRTInfer(args.engine)
    print(f"[init] inputs={[e['shape'] for e in trt_inf.inputs]}, "
          f"outputs={[e['shape'] for e in trt_inf.outputs]}")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    frame_cnt, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        x, ratio, pad = preprocess(frame, args.imgsz)
        _ = trt_inf.infer(x)
        # 后处理略：YOLO11 三 scale 解码 + NMS，建议直接复用 Ultralytics
        # 参考 ultralytics\nn\modules\head.py 的 _decode_bboxes

        frame_cnt += 1
        if frame_cnt % 100 == 0:
            fps = 100 / (time.time() - t0)
            t0 = time.time()
            print(f"[fps pure_infer] {fps:.1f}")

    cap.release()


if __name__ == "__main__":
    main()
