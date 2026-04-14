"""标签查询服务"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from api.core.config import DATA_DIR

TAGS_PATH = DATA_DIR / "tags" / "danbooru_tags.json"


class TagService:
    def __init__(self, tags_path: str = None):
        self.tags_path = Path(tags_path) if tags_path else TAGS_PATH
        self.tags: List[dict] = []
        self._name_index: Dict[str, dict] = {}
        self._name_zh_index: Dict[str, dict] = {}
        self._category_index: Dict[str, List[dict]] = {}
        self._load_tags()

    def _load_tags(self):
        if not self.tags_path.exists():
            self.tags = []
            return
        with open(self.tags_path, "r", encoding="utf-8") as f:
            self.tags = json.load(f)
        self._build_index()

    def _build_index(self):
        self._name_index = {}
        self._name_zh_index = {}
        self._category_index = {}
        for tag in self.tags:
            name = tag.get("name", "").lower()
            self._name_index[name] = tag
            zh = tag.get("name_zh", "")
            if zh:
                self._name_zh_index[zh.lower()] = tag
            cat = tag.get("category", "other")
            if cat not in self._category_index:
                self._category_index[cat] = []
            self._category_index[cat].append(tag)

    def search(self, query: str, category: str = None, limit: int = 50) -> List[dict]:
        if not query:
            if category:
                return self.get_by_category(category)[:limit]
            return self.tags[:limit]
        q = query.lower()
        results = []
        for tag in self.tags:
            if category and tag.get("category") != category:
                continue
            name = tag.get("name", "").lower()
            zh = tag.get("name_zh", "").lower()
            desc = tag.get("description", "").lower()
            if q in name or q in zh or q in desc:
                results.append(tag)
            if len(results) >= limit:
                break
        return results

    def get_by_category(self, category: str) -> List[dict]:
        return self._category_index.get(category, [])

    def get_categories(self) -> List[str]:
        return sorted(self._category_index.keys())

    def get_quality_tags(self) -> List[dict]:
        return self._category_index.get("quality", [])

    def get_popular(self, limit: int = 20) -> List[dict]:
        return sorted(self.tags, key=lambda t: t.get("usage_count", 0), reverse=True)[:limit]

    def suggest_related(self, current_tags: List[str], limit: int = 10) -> List[dict]:
        current_set = {t.lower() for t in current_tags}
        score: Dict[str, int] = {}
        for tag in current_tags:
            t = self._name_index.get(tag.lower())
            if not t:
                continue
            cat = t.get("category", "")
            for sibling in self._category_index.get(cat, []):
                sib_name = sibling.get("name", "")
                if sib_name.lower() not in current_set:
                    score[sib_name] = score.get(sib_name, 0) + 1
        sorted_tags = sorted(score.items(), key=lambda x: x[1], reverse=True)[:limit]
        results = []
        for name, _ in sorted_tags:
            tag = self._name_index.get(name.lower())
            if tag:
                results.append(tag)
        return results

    def translate_tag(self, chinese_name: str) -> List[dict]:
        q = chinese_name.lower()
        results = []
        for tag in self.tags:
            if q in tag.get("name_zh", "").lower():
                results.append(tag)
        return results

    def get_tag_info(self, tag_name: str) -> Optional[dict]:
        return self._name_index.get(tag_name.lower())

    def format_prompt(self, tags: List[str], weights: Optional[Dict[str, float]] = None) -> str:
        parts = []
        for tag in tags:
            w = (weights or {}).get(tag)
            if w and w != 1.0:
                parts.append(f"({tag}:{w})")
            else:
                parts.append(tag)
        return ", ".join(parts)
