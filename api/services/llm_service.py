"""LLM 服务封装 — llama.cpp HTTP API"""

from typing import Dict, List, Optional

import httpx

from api.core.config import get_config
from api.core.exceptions import ServiceUnavailableError

SYSTEM_PROMPT_TRANSLATE = """你是 Stable Diffusion 提示词专家。将用户的中文描述转换为 Illustrious SDXL 模型的英文提示词。

规则：
1. 只输出英文 tag，用逗号分隔
2. 按质量标签 → 角色特征 → 服装 → 姿势 → 背景 → 效果 排序
3. 自动补充画质标签（masterpiece, best quality, amazing quality 等）
4. 不要输出任何解释，只输出提示词

输出示例：
masterpiece, best quality, 1girl, solo, long hair, school uniform, sitting, classroom, sunlight, detailed eyes"""

SYSTEM_PROMPT_NEGATIVE = """根据用户的中文描述，生成对应的负面提示词（negative prompt）。
只输出英文 tag，用逗号分隔。
通用负面提示词包括：lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"""

SYSTEM_PROMPT_SUGGEST = """你是 Stable Diffusion 提示词补全助手。
用户输入了部分描述，请推荐 10 个相关的高质量 Danbooru 风格英文标签。
只输出标签，用逗号分隔，不要解释。"""


class LLMService:
    """llama.cpp HTTP API 封装"""

    def __init__(self, base_url: str = None):
        cfg = get_config()
        self.base_url = base_url or cfg.llm.base_url
        self.model_name = cfg.llm.model_name
        self.temperature = cfg.llm.temperature
        self.top_p = cfg.llm.top_p
        self.client = httpx.Client(timeout=60.0)

    # ─── 核心功能 ───

    def translate_prompt(self, chinese_text: str) -> Dict[str, Optional[str]]:
        """中文 → 英文提示词（正面 + 负面）"""
        positive = self._chat(SYSTEM_PROMPT_TRANSLATE, chinese_text)
        negative = self._chat(SYSTEM_PROMPT_NEGATIVE, chinese_text)
        return {"positive": positive, "negative": negative}

    def suggest_tags(self, partial_text: str, limit: int = 10) -> List[str]:
        """根据部分输入建议标签"""
        prompt = f"用户描述：{partial_text}\n请推荐 {limit} 个相关标签："
        result = self._chat(SYSTEM_PROMPT_SUGGEST, prompt)
        if result:
            return [t.strip() for t in result.split(",") if t.strip()][:limit]
        return []

    def generate_negative(self, positive_prompt: str) -> str:
        """根据正面提示词生成负面提示词"""
        prompt = f"正面提示词：{positive_prompt}\n生成负面提示词："
        return self._chat(SYSTEM_PROMPT_NEGATIVE, prompt) or ""

    def interrogate_description(self, description: str) -> Dict[str, Optional[str]]:
        """从文字描述生成完整提示词对（类反推）"""
        return self.translate_prompt(description)

    # ─── 健康 ───

    def is_healthy(self) -> bool:
        try:
            resp = self.client.get(f"{self.base_url}/v1/models", timeout=5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    # ─── 内部 ───

    def _chat(self, system_prompt: str, user_message: str, max_tokens: int = 512) -> Optional[str]:
        try:
            resp = self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.ConnectError:
            raise ServiceUnavailableError("LLM")
        except (KeyError, IndexError):
            return None
