"""模型文件管理器"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from api.core.config import MODELS_DIR, get_config

SD_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".bin"}
LORA_EXTENSIONS = {".safetensors", ".ckpt"}
GGUF_EXTENSIONS = {".gguf", ".bin"}
CONTROLNET_EXTENSIONS = {".safetensors", ".pth"}
UPSCALE_EXTENSIONS = {".pth", ".safetensors"}


class ModelInfo:
    def __init__(self, path: Path, model_type: str):
        self.path = path
        self.type = model_type
        self.name = path.stem
        self.filename = path.name
        self.size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "filename": self.filename,
            "type": self.type,
            "path": str(self.path),
            "size_mb": round(self.size_mb, 2),
        }


class ModelManager:
    def __init__(self, models_root: str = None):
        self.models_root = Path(models_root) if models_root else MODELS_DIR

    def scan_all(self) -> Dict[str, List[dict]]:
        result = {
            "sd": self.scan_sd_models(),
            "lora": self.scan_loras(),
            "controlnet": self.scan_controlnet(),
            "upscale": self.scan_upscale(),
            "face_restore": self.scan_face_restore(),
            "llm": self.scan_llm(),
        }
        return result

    def scan_sd_models(self) -> List[dict]:
        return self._scan_dir(self.models_root / "illustrious", SD_EXTENSIONS, "sd")

    def scan_loras(self) -> List[dict]:
        return self._scan_dir(self.models_root / "lora", LORA_EXTENSIONS, "lora", recursive=True)

    def scan_controlnet(self) -> List[dict]:
        return self._scan_dir(self.models_root / "controlnet", CONTROLNET_EXTENSIONS, "controlnet")

    def scan_upscale(self) -> List[dict]:
        return self._scan_dir(self.models_root / "upscale", UPSCALE_EXTENSIONS, "upscale")

    def scan_face_restore(self) -> List[dict]:
        return self._scan_dir(self.models_root / "face_restore", UPSCALE_EXTENSIONS, "face_restore")

    def scan_llm(self) -> List[dict]:
        return self._scan_dir(self.models_root / "poly", GGUF_EXTENSIONS, "llm")

    def get_model_info(self, model_path: str) -> Optional[dict]:
        path = Path(model_path)
        if not path.exists():
            path = self.models_root / model_path
        if not path.exists():
            return None
        model_type = self._guess_type(path)
        info = ModelInfo(path, model_type)
        return info.to_dict()

    def get_storage_stats(self) -> dict:
        stats = {}
        total = 0.0
        for subdir in ["illustrious", "lora", "controlnet", "upscale", "face_restore", "poly"]:
            dir_path = self.models_root / subdir
            size = sum(f.stat().st_size for f in dir_path.rglob("*") if f.is_file()) if dir_path.exists() else 0
            size_mb = size / (1024 * 1024)
            stats[subdir] = round(size_mb, 2)
            total += size_mb
        stats["total_mb"] = round(total, 2)
        return stats

    def find_by_name(self, name: str) -> List[dict]:
        results = []
        name_lower = name.lower()
        all_models = self.scan_all()
        for model_type, models in all_models.items():
            for m in models:
                if name_lower in m["name"].lower() or name_lower in m["filename"].lower():
                    results.append(m)
        return results

    def _scan_dir(self, directory: Path, extensions: set, model_type: str, recursive: bool = False) -> List[dict]:
        if not directory.exists():
            return []
        pattern = "**/*" if recursive else "*"
        results = []
        for f in directory.glob(pattern):
            if f.is_file() and f.suffix.lower() in extensions:
                info = ModelInfo(f, model_type)
                results.append(info.to_dict())
        return results

    def _guess_type(self, path: Path) -> str:
        parts = path.parts
        for part in parts:
            mapping = {
                "illustrious": "sd", "lora": "lora", "controlnet": "controlnet",
                "upscale": "upscale", "face_restore": "face_restore", "poly": "llm",
            }
            if part in mapping:
                return mapping[part]
        if path.suffix in GGUF_EXTENSIONS:
            return "llm"
        return "unknown"
