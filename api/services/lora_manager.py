"""LoRA 模型管理器 — 扫描/加载/卸载/推荐"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from api.core.config import MODELS_DIR, OUTPUT_DIR


LORA_DIR = MODELS_DIR / "lora"
LORA_META_FILE = LORA_DIR / "lora_meta.json"


class LoraInfo:
    def __init__(self, path: Path, **kwargs):
        self.path = path
        self.name = path.stem
        self.filename = path.name
        self.size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0
        self.description = kwargs.get("description", "")
        self.tags = kwargs.get("tags", [])
        self.thumbnail = kwargs.get("thumbnail", "")
        self.recommended_weight = kwargs.get("recommended_weight", 0.8)
        self.base_model = kwargs.get("base_model", "SDXL")
        self.category = kwargs.get("category", "general")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "filename": self.filename,
            "path": str(self.path),
            "size_mb": round(self.size_mb, 2),
            "description": self.description,
            "tags": self.tags,
            "thumbnail": self.thumbnail,
            "recommended_weight": self.recommended_weight,
            "base_model": self.base_model,
            "category": self.category,
        }


class LoraManager:
    """LoRA 动态管理器"""

    def __init__(self, lora_dir: str = None):
        self.lora_dir = Path(lora_dir) if lora_dir else LORA_DIR
        self.lora_dir.mkdir(parents=True, exist_ok=True)
        self._meta = self._load_meta()

    def scan(self) -> List[dict]:
        results = []
        for f in self.lora_dir.rglob("*.safetensors"):
            meta = self._meta.get(f.stem, {})
            info = LoraInfo(f, **meta)
            results.append(info.to_dict())
        for f in self.lora_dir.rglob("*.ckpt"):
            meta = self._meta.get(f.stem, {})
            info = LoraInfo(f, **meta)
            results.append(info.to_dict())
        return results

    def get(self, name: str) -> Optional[dict]:
        for f in self.lora_dir.rglob("*"):
            if f.is_file() and f.stem == name:
                meta = self._meta.get(name, {})
                return LoraInfo(f, **meta).to_dict()
        return None

    def update_meta(self, name: str, meta: dict):
        self._meta[name] = meta
        self._save_meta()

    def delete(self, name: str) -> bool:
        for f in self.lora_dir.rglob("*"):
            if f.is_file() and f.stem == name:
                f.unlink()
                self._meta.pop(name, None)
                self._save_meta()
                return True
        return False

    def get_categories(self) -> List[str]:
        cats = set()
        for m in self._meta.values():
            c = m.get("category", "general")
            cats.add(c)
        cats.add("general")
        return sorted(cats)

    def search(self, query: str, category: str = None) -> List[dict]:
        q = query.lower()
        results = []
        for lora in self.scan():
            if category and lora.get("category") != category:
                continue
            if q in lora["name"].lower() or q in lora.get("description", "").lower():
                results.append(lora)
            elif any(q in t.lower() for t in lora.get("tags", [])):
                results.append(lora)
        return results

    def recommend(self, prompt_tags: List[str], limit: int = 5) -> List[dict]:
        scored = []
        for lora in self.scan():
            lora_tags = [t.lower() for t in lora.get("tags", [])]
            prompt_lower = [t.lower() for t in prompt_tags]
            overlap = len(set(lora_tags) & set(prompt_lower))
            if overlap > 0:
                scored.append((overlap, lora))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [l for _, l in scored[:limit]]

    def get_active_loras(self, lora_names: List[str], weights: List[float] = None) -> List[dict]:
        active = []
        for i, name in enumerate(lora_names):
            info = self.get(name)
            if info:
                w = weights[i] if weights and i < len(weights) else info.get("recommended_weight", 0.8)
                active.append({"name": name, "weight": w, "path": info["path"]})
        return active

    def format_lora_prompt(self, loras: List[dict]) -> str:
        parts = []
        for l in loras:
            parts.append(f"<lora:{l['name']}:{l['weight']}>")
        return ", ".join(parts)

    def _load_meta(self) -> dict:
        if LORA_META_FILE.exists():
            with open(LORA_META_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_meta(self):
        LORA_META_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LORA_META_FILE, "w", encoding="utf-8") as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)
