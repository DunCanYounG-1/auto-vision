#!/usr/bin/env python3
"""adapters/maix_base.py — MaixCAM / K230 共用基类.

公共能力：
    - MUD 文件生成（.mud INI 格式）
    - 模型文件命名约定
    - 模板渲染基础设施

子类（k230_canmv.py / maixcam_maixpy.py）覆盖：
    - 板端代码模板（CanMV MicroPython vs MaixPy）
    - 模型格式（kmodel vs cvimodel/axmodel）
"""

from __future__ import annotations

import abc
import shutil
from pathlib import Path
from typing import Optional


class MaixBaseAdapter(abc.ABC):
    """Maix 系列共用 adapter（≤ 200 行守约）"""

    def __init__(self, platform: str, task: str, policy: dict):
        self.platform = platform
        self.task = task
        self.policy = policy
        # 平台特定配置（子类覆盖）
        self.model_format = self._model_format()
        self.template_dir = self._template_dir()

    @abc.abstractmethod
    def _model_format(self) -> str:
        """kmodel / cvimodel / axmodel"""

    @abc.abstractmethod
    def _template_dir(self) -> Path:
        """templates/ 内的源目录"""

    @abc.abstractmethod
    def render_main_py(self, output_dir: Path):
        """子类生成板端主程序"""

    # ============ 公共：MUD 文件生成 ============
    def generate_mud(self, output_path: Path,
                     model_filename: str,
                     model_type: str = "yolo11",
                     labels: Optional[list] = None):
        """生成 MaixPy MUD 描述文件（cvimodel/axmodel 通用）"""
        if self.model_format == "kmodel":
            # K230 不用 MUD，直接放 kmodel
            return
        lines = ["[basic]"]
        if self.model_format == "axmodel":
            base = model_filename.replace(".axmodel", "")
            lines.append("type = axmodel")
            lines.append(f"model_npu = {base}_npu.axmodel")
            lines.append(f"model_vnpu = {base}_vnpu.axmodel")
        else:  # cvimodel
            lines.append("type = cvimodel")
            lines.append(f"model = {model_filename}")
        lines += ["", "[extra]",
                  f"model_type = {model_type}",
                  "input_type = rgb",
                  "mean = 0, 0, 0",
                  "scale = 0.00392156862, 0.00392156862, 0.00392156862",
                  f"labels = {', '.join(labels or self._default_labels())}"]
        output_path.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _default_labels() -> list:
        """COCO 80 类的简化版（实际用 labels.txt 文件）"""
        return ["person", "bicycle", "car", "motorcycle", "airplane", "bus"]   # 简化

    # ============ 公共：上板部署 ============
    def deploy_cmd_hint(self, alias: str, remote_dir: str) -> str:
        """生成 deploy.py 命令"""
        return (f"python scripts/deploy.py --via ssh --alias {alias} "
                f"--src ./<output_dir>/ --remote {remote_dir}")

    def generate(self, output_dir: Path, model_filename: Optional[str] = None):
        """主入口：生成完整工程目录"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = output_dir / "model"
        model_dir.mkdir(exist_ok=True)

        # 1. 生成主程序
        self.render_main_py(output_dir)
        # 2. 生成 MUD（如适用）
        if model_filename:
            mud_name = Path(model_filename).stem + ".mud"
            self.generate_mud(model_dir / mud_name,
                              model_filename=Path(model_filename).name,
                              model_type=self.policy.get("_model_type", "yolo11"))

        # 3. labels.txt
        (output_dir / "labels.txt").write_text(
            "\n".join(self._coco_labels()) + "\n", encoding="utf-8"
        )
        # 4. README
        (output_dir / "README.md").write_text(
            self._render_readme(model_filename), encoding="utf-8"
        )
        print(f"[ok] {self.platform} {self.task} 工程生成到 {output_dir}")
        return output_dir

    @staticmethod
    def _coco_labels():
        return [
            "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
            "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
            "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
            "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
            "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
            "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
            "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
            "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
            "remote","keyboard","cell phone","microwave","oven","toaster","sink",
            "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
            "toothbrush",
        ]

    def _render_readme(self, model_filename: Optional[str]) -> str:
        return (f"# {self.platform} {self.task} (auto-vision 生成)\n\n"
                f"模型：`model/{model_filename or '<请补充>'}`\n\n"
                f"## 部署\n"
                f"```bash\n{self.deploy_cmd_hint('<alias>', '/root/' + self.task)}\n```\n\n"
                f"## 板端运行\n"
                f"```\npython main.py\n```\n")
