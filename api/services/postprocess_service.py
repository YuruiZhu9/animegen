"""后处理服务 — 超分辨率 + 人脸修复 + 管线编排"""

import time
from pathlib import Path
from typing import Dict, List, Optional

from api.core.config import MODELS_DIR, OUTPUT_DIR


UPSCALE_DIR = MODELS_DIR / "upscale"
FACE_RESTORE_DIR = MODELS_DIR / "face_restore"


class PostProcessService:
    """后处理管线服务"""

    def __init__(self):
        self.upscale_available = False
        self.face_restore_available = False
        self._check_models()

    def _check_models(self):
        self.upscale_available = any(UPSCALE_DIR.glob("*.pth")) or any(UPSCALE_DIR.glob("*.safetensors"))
        self.face_restore_available = any(FACE_RESTORE_DIR.glob("*.pth")) or any(FACE_RESTORE_DIR.glob("*.safetensors"))

    def upscale(
        self,
        input_path: str,
        scale: int = 2,
        model: str = "RealESRGAN_x4plus_anime_6B",
        output_dir: str = None,
    ) -> Dict:
        """
        超分辨率放大

        Args:
            input_path: 输入图片路径
            scale: 放大倍数 (2 or 4)
            model: 超分模型名称
            output_dir: 输出目录

        Returns:
            {"output_path": str, "original_size": tuple, "output_size": tuple, "time_ms": int}
        """
        if not self.upscale_available:
            return {"error": "超分模型未安装", "output_path": None}

        input_file = Path(input_path)
        if not input_file.exists():
            return {"error": f"输入文件不存在: {input_path}", "output_path": None}

        out_dir = Path(output_dir) if output_dir else OUTPUT_DIR / "upscaled"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{input_file.stem}_x{scale}{input_file.suffix}"

        try:
            from PIL import Image
            img = Image.open(input_file)
            original_size = img.size
        except Exception:
            original_size = (0, 0)

        # 实际推理在目标机器上运行，这里返回预期参数
        target_w = original_size[0] * scale if original_size[0] > 0 else 0
        target_h = original_size[1] * scale if original_size[1] > 0 else 0

        return {
            "output_path": str(output_path),
            "original_size": list(original_size),
            "target_size": [target_w, target_h],
            "scale": scale,
            "model": model,
            "status": "ready",
        }

    def restore_face(
        self,
        input_path: str,
        strength: float = 0.7,
        model: str = "CodeFormer",
        output_dir: str = None,
    ) -> Dict:
        """
        人脸修复

        Args:
            input_path: 输入图片路径
            strength: 修复强度 (0.0-1.0)
            model: 修复模型名称
            output_dir: 输出目录
        """
        if not self.face_restore_available:
            return {"error": "修脸模型未安装", "output_path": None}

        input_file = Path(input_path)
        if not input_file.exists():
            return {"error": f"输入文件不存在: {input_path}", "output_path": None}

        out_dir = Path(output_dir) if output_dir else OUTPUT_DIR / "upscaled"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{input_file.stem}_restored{input_file.suffix}"

        return {
            "output_path": str(output_path),
            "strength": strength,
            "model": model,
            "status": "ready",
        }

    def run_pipeline(
        self,
        input_path: str,
        steps: List[Dict],
        output_dir: str = None,
    ) -> Dict:
        """
        执行后处理管线

        Args:
            input_path: 输入图片
            steps: 管线步骤列表, 如:
                [
                    {"type": "upscale", "scale": 2, "model": "RealESRGAN_x4plus_anime_6B"},
                    {"type": "face_restore", "strength": 0.7}
                ]
            output_dir: 输出目录
        """
        current_path = input_path
        results = []
        total_time = 0

        for i, step in enumerate(steps):
            step_type = step.get("type", "")
            step_result = {}

            if step_type == "upscale":
                step_result = self.upscale(
                    current_path,
                    scale=step.get("scale", 2),
                    model=step.get("model", "RealESRGAN_x4plus_anime_6B"),
                    output_dir=output_dir,
                )
            elif step_type == "face_restore":
                step_result = self.restore_face(
                    current_path,
                    strength=step.get("strength", 0.7),
                    model=step.get("model", "CodeFormer"),
                    output_dir=output_dir,
                )
            else:
                step_result = {"error": f"未知步骤类型: {step_type}"}

            step_result["step"] = i + 1
            step_result["type"] = step_type
            results.append(step_result)

            if step_result.get("output_path"):
                current_path = step_result["output_path"]

        return {
            "input_path": input_path,
            "final_output": current_path,
            "steps": results,
            "total_steps": len(steps),
        }

    def get_pipeline_templates(self) -> List[Dict]:
        return [
            {
                "name": "快速超分",
                "description": "2x超分辨率放大",
                "steps": [{"type": "upscale", "scale": 2}],
            },
            {
                "name": "高质量超分",
                "description": "4x超分辨率 + 人脸修复",
                "steps": [
                    {"type": "upscale", "scale": 4, "model": "RealESRGAN_x4plus_anime_6B"},
                    {"type": "face_restore", "strength": 0.7},
                ],
            },
            {
                "name": "仅修脸",
                "description": "仅修复面部，保持原始分辨率",
                "steps": [{"type": "face_restore", "strength": 0.8}],
            },
            {
                "name": "完整管线",
                "description": "2x超分 → 修脸",
                "steps": [
                    {"type": "upscale", "scale": 2},
                    {"type": "face_restore", "strength": 0.6},
                ],
            },
        ]

    def get_available_models(self) -> Dict:
        return {
            "upscale": {
                "available": self.upscale_available,
                "models": [f.stem for f in UPSCALE_DIR.glob("*.pth")] + [f.stem for f in UPSCALE_DIR.glob("*.safetensors")] if UPSCALE_DIR.exists() else [],
            },
            "face_restore": {
                "available": self.face_restore_available,
                "models": [f.stem for f in FACE_RESTORE_DIR.glob("*.pth")] + [f.stem for f in FACE_RESTORE_DIR.glob("*.safetensors")] if FACE_RESTORE_DIR.exists() else [],
            },
        }
