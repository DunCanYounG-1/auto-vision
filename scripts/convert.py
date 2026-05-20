#!/usr/bin/env python3
"""convert: 统一前端，把 ONNX 转成 4 平台的目标格式.

模式：
    --mode plan    仅打印命令（默认，安全，方便排查）
    --mode run     真跑（拉 Docker / 调 Python API / 执行 trtexec）

不做的事：
- 不自己写量化算法 → 调官方工具
- 不抽象算子映射 → 让用户看 references\\op_support.md

用法:
    # 推荐先 plan 看命令
    python convert.py --target rk3588 --onnx yolo11n.onnx --calib data\\calib\\ --imgsz 640 --mode plan
    # 确认无误后 run
    python convert.py --target rk3588 --onnx yolo11n.onnx --calib data\\calib\\ --imgsz 640 --mode run

支持平台：k230 / maixcam / maixcam2 / rk3588 / jetson
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# Windows GBK 终端 → UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------- ONNX 自检 ----------
def check_onnx(path: Path) -> dict:
    try:
        import onnx
    except ImportError:
        print("[fatal] pip install onnx", file=sys.stderr)
        sys.exit(1)
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    inputs = []
    for i in m.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else f"?{d.dim_param}" for d in i.type.tensor_type.shape.dim]
        inputs.append((i.name, dims))
    outputs = []
    for o in m.graph.output:
        dims = [d.dim_value if d.dim_value > 0 else f"?{d.dim_param}" for d in o.type.tensor_type.shape.dim]
        outputs.append((o.name, dims))
    opset = m.opset_import[0].version if m.opset_import else "?"
    return {"opset": opset, "inputs": inputs, "outputs": outputs}


def prepare_calib_list(calib_dir: Path, out_txt: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted([p for p in calib_dir.rglob("*") if p.suffix.lower() in exts])
    if len(files) < 50:
        print(f"[warn] 校准集仅 {len(files)} 张，建议 >= 200", file=sys.stderr)
    out_txt.write_text("\n".join(str(p.resolve()) for p in files), encoding="utf-8")
    return len(files)


def maybe_run(cmd: str, mode: str, cwd: str = None) -> int:
    """plan: 仅打印；run: 真跑"""
    print(f"  $ {cmd}")
    if mode == "plan":
        return 0
    return subprocess.call(cmd, shell=True, cwd=cwd)


# ============== K230 ==============
def conv_k230(args):
    print("[k230] nncase + nncase-kpu 编译 kmodel")
    try:
        import nncase  # noqa
        has_nncase = True
    except ImportError:
        has_nncase = False

    if not has_nncase:
        print("  [warn] nncase 未装。安装命令:")
        print("    pip install nncase==2.10.0")
        print("    # 下载 nncase-kpu wheel: https://github.com/kendryte/nncase/releases")
        print("    pip install nncase_kpu-2.10.0-py2.py3-none-*.whl")
        print()
        print("  推荐用官方 test_yolo11.zip（最稳）:")
        print("    wget https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/test_yolo11.zip")
        return 1 if args.mode == "run" else 0

    if args.mode == "plan":
        print(f"  会运行 nncase Python API:")
        print(f"    target=k230, imgsz={args.imgsz}, input=uint8, preprocess=True")
        print(f"    校准集: {args.calib if args.calib else '(无 - 走 NoQuant)'}")
        return 0

    # 真跑
    import nncase
    out = args.output or f"out_k230.kmodel"
    compile_options = nncase.CompileOptions()
    compile_options.target = "k230"
    compile_options.preprocess = True
    compile_options.input_type = "uint8"
    compile_options.input_shape = [1, 3, args.imgsz, args.imgsz]
    compile_options.input_range = [0, 1]
    compile_options.input_layout = "NCHW"
    compile_options.mean = [0, 0, 0]
    compile_options.std = [255, 255, 255]

    compiler = nncase.Compiler(compile_options)
    with open(args.onnx, "rb") as f:
        compiler.import_onnx(f.read())

    if args.calib:
        import onnxruntime as ort, numpy as np, cv2
        sess = ort.InferenceSession(args.onnx)
        in_name = sess.get_inputs()[0].name
        ptq = nncase.PTQTensorOptions()
        ptq.samples_count = 100
        ptq.calibrate_method = "NoClip"
        ptq.quant_type = "uint8"
        calib_data = []
        calib_dir = Path(args.calib)
        for p in list(calib_dir.glob("*.jpg"))[:100]:
            img = cv2.imread(str(p))
            img = cv2.resize(img, (args.imgsz, args.imgsz))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            calib_data.append(img.astype(np.uint8))
        ptq.set_tensor_data([np.stack(calib_data)])
        compiler.use_ptq(ptq)
    compiler.compile()
    Path(out).write_bytes(compiler.gencode_tobytes())
    print(f"[ok] {out}")
    return 0


# ============== MaixCAM (cvimodel via tpu-mlir) ==============
def conv_maixcam(args):
    print("[maixcam] tpu-mlir Docker (sophgo/tpuc_dev:v3.2)")
    if not shutil.which("docker"):
        print("  [fatal] docker 未装", file=sys.stderr)
        return 1
    workdir = Path(args.onnx).parent.resolve()
    name = Path(args.onnx).stem

    transform = (
        f"docker run --rm -v {workdir}:/workspace -w /workspace sophgo/tpuc_dev:v3.2 "
        f"model_transform --model_name {name} --model_def {Path(args.onnx).name} "
        f"--input_shapes '[[1,3,{args.imgsz},{args.imgsz}]]' "
        f"--mean '0.0,0.0,0.0' --scale '0.0039216,0.0039216,0.0039216' "
        f"--pixel_format rgb --mlir {name}.mlir"
    )
    print("Step 1: ONNX → MLIR")
    if (rc := maybe_run(transform, args.mode)) != 0:
        return rc

    if args.calib:
        calib_abs = Path(args.calib).resolve()
        calib = (
            f"docker run --rm -v {workdir}:/workspace -v {calib_abs}:/calib -w /workspace "
            f"sophgo/tpuc_dev:v3.2 run_calibration {name}.mlir --dataset /calib --input_num 200 "
            f"-o {name}.cali_table"
        )
        print("Step 2: 校准")
        if (rc := maybe_run(calib, args.mode)) != 0:
            return rc

    deploy = (
        f"docker run --rm -v {workdir}:/workspace -w /workspace sophgo/tpuc_dev:v3.2 "
        f"model_deploy --mlir {name}.mlir --quantize INT8 --calibration_table {name}.cali_table "
        f"--chip cv181x --model {name}.cvimodel"
    )
    print("Step 3: 部署量化")
    return maybe_run(deploy, args.mode)


# ============== MaixCAM2 (axmodel via pulsar2) ==============
def conv_maixcam2(args):
    print("[maixcam2] pulsar2 Docker (pulsar2:3.0)")
    if not shutil.which("docker"):
        print("  [fatal] docker 未装", file=sys.stderr)
        return 1

    workdir = Path(args.onnx).parent.resolve()
    name = Path(args.onnx).stem
    cfg = {
        "model_type": "ONNX",
        "input_processors": [{"tensor_name": "images", "src_format": "RGB",
                              "tensor_layout": "NCHW", "src_dtype": "U8",
                              "tensor_dtype": "FP32"}],
        "quant": {"calibration_dataset": "calib.tar",
                  "calibration_size": 200,
                  "calibration_method": "MinMax",
                  "precision_analysis": True},
        "target_hardware": "AX620E",
    }
    cfg_path = workdir / "pulsar2_config.json"
    if args.mode == "run":
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"  [写] {cfg_path}")
    else:
        print(f"  [plan] 将生成 {cfg_path}: {json.dumps(cfg)}")

    cmd = (
        f"docker run --rm -v {workdir}:/data pulsar2:3.0 "
        f"pulsar2 build --input {Path(args.onnx).name} --output_dir out "
        f"--config pulsar2_config.json --target AX620E"
    )
    return maybe_run(cmd, args.mode)


# ============== RK3588 ==============
def conv_rk3588(args):
    print("[rk3588] rknn-toolkit2 (x86 Linux only)")
    if sys.platform == "win32":
        print("  [fatal] Windows 不能跑转换。请在 WSL2 Ubuntu / 真机 Linux / Docker 里跑")
        return 1
    try:
        from rknn.api import RKNN
    except ImportError:
        print("  [fatal] pip install rknn-toolkit2  (要 x86 Linux, Python 3.10)")
        return 1

    if args.calib:
        calib_txt = Path("calib_list.txt")
        n = prepare_calib_list(Path(args.calib), calib_txt)
        print(f"  [calib] {n} 张 → {calib_txt}")
    else:
        calib_txt = None

    target = args.rknn_target or "rk3588"
    out = args.output or f"out_{target}.rknn"

    if args.mode == "plan":
        print(f"  [plan] target={target}, calib={'yes' if calib_txt else 'no'}, output={out}")
        return 0

    rknn = RKNN(verbose=True)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=target,
        quantized_dtype="asymmetric_quantized-8",
    )
    if rknn.load_onnx(model=args.onnx) != 0:
        print("[fatal] load_onnx", file=sys.stderr); return 1
    if rknn.build(do_quantization=bool(calib_txt),
                  dataset=str(calib_txt) if calib_txt else None) != 0:
        print("[fatal] build", file=sys.stderr); return 1
    rknn.export_rknn(out)
    rknn.release()
    print(f"[ok] {out}")
    return 0


# ============== Jetson (TensorRT) ==============
def conv_jetson(args):
    trtexec = "/usr/src/tensorrt/bin/trtexec"
    out = args.output or "out.engine"
    fp16 = "--fp16" if args.fp16 else ""
    int8 = "--int8" if args.int8 else ""
    cmd = f"{trtexec} --onnx={args.onnx} --saveEngine={out} {fp16} {int8} --memPoolSize=workspace:1024"
    if args.int8:
        print("  [warn] TRT 10.x INT8 对 YOLO 系列有兼容问题，建议 --fp16")
    return maybe_run(cmd, args.mode)


# ============== 主入口 ==============
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True,
                    choices=["k230", "maixcam", "maixcam2", "rk3588", "jetson"])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--output")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--rknn-target", help="rk3588 / rk3576 / rk3568 / rk3562")
    ap.add_argument("--mode", default="plan", choices=["plan", "run"],
                    help="plan=只打印命令(默认); run=真跑")
    args = ap.parse_args()

    if not Path(args.onnx).exists():
        print(f"[fatal] {args.onnx} 不存在", file=sys.stderr)
        return 1

    info = check_onnx(Path(args.onnx))
    print(f"[onnx] opset={info['opset']} inputs={info['inputs']} outputs={info['outputs']}")
    for name, dims in info["inputs"]:
        if any(isinstance(d, str) for d in dims):
            print(f"[warn] 输入 {name} 含动态轴 {dims} - 重新导出: yolo export ... dynamic=False")

    print(f"[mode] {args.mode}")
    dispatch = {
        "k230": conv_k230, "maixcam": conv_maixcam, "maixcam2": conv_maixcam2,
        "rk3588": conv_rk3588, "jetson": conv_jetson,
    }
    return dispatch[args.target](args)


if __name__ == "__main__":
    sys.exit(main())
