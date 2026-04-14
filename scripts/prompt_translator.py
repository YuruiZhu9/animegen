#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提示词翻译桥接器
调用 LLM 服务将中文描述转换为 SD 提示词
"""

import argparse
import sys
import yaml
import json
import requests
from pathlib import Path
from typing import Optional, Dict, Any


# 默认系统提示词模板
DEFAULT_SYSTEM_PROMPT = """你是 Stable Diffusion 提示词专家。将用户的中文描述转换为 Illustrious SDXL 模型的英文提示词。

规则：
1. 只输出英文 tag，用逗号分隔
2. 按质量标签 → 角色特征 → 服装 → 姿势 → 背景 → 效果 排序
3. 自动补充画质标签（masterpiece, best quality, amazing quality 等）
4. 不要输出任何解释，只输出提示词

输出示例：
masterpiece, best quality, 1girl, solo, long hair, school uniform, sitting, classroom, sunlight, detailed eyes
"""

DEFAULT_NEGATIVE_PROMPT = """根据用户的中文描述，生成对应的负面提示词（negative prompt）。
只输出英文 tag，用逗号分隔。

通用负面提示词包括：lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry

输出示例：
lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality
"""


class PromptTranslator:
    """提示词翻译器"""

    def __init__(self, config_path: str = None):
        """初始化翻译器"""
        self.project_root = Path(__file__).parent.parent.absolute()
        self.config_path = config_path or self.project_root / "config" / "llm_config.yaml"
        self.config = self._load_config()
        self.api_base = f"http://{self.config['server']['host']}:{self.config['server']['port']}/v1"
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.negative_prompt_template = DEFAULT_NEGATIVE_PROMPT

    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"[警告] 配置文件不存在: {self.config_path}")
            return {
                'server': {'host': '127.0.0.1', 'port': 8080}
            }
        except yaml.YAMLError as e:
            print(f"[警告] 配置文件格式错误: {e}")
            return {
                'server': {'host': '127.0.0.1', 'port': 8080}
            }

    def load_custom_template(self, template_path: str) -> bool:
        """从 YAML 文件加载自定义模板"""
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                templates = yaml.safe_load(f)

            if 'system_prompt' in templates:
                self.system_prompt = templates['system_prompt']
            if 'negative_prompt' in templates:
                self.negative_prompt_template = templates['negative_prompt']

            print(f"[OK] 已加载自定义模板: {template_path}")
            return True

        except Exception as e:
            print(f"[错误] 加载模板失败: {e}")
            return False

    def check_service(self) -> bool:
        """检查 LLM 服务是否可用"""
        try:
            response = requests.get(f"{self.api_base}/models", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def generate_positive(self, chinese_prompt: str) -> Optional[str]:
        """生成正面提示词"""
        if not self.check_service():
            print("[错误] LLM 服务未启动，请先运行 start_llm.py")
            return None

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                json={
                    "model": self.config['model']['name'],
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": chinese_prompt}
                    ],
                    "temperature": self.config['server']['temperature'],
                    "top_p": self.config['server']['top_p'],
                    "max_tokens": 512
                },
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content'].strip()
            else:
                print(f"[错误] API 调用失败: {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            print("[错误] 请求超时，请检查服务状态")
            return None
        except Exception as e:
            print(f"[错误] 生成失败: {e}")
            return None

    def generate_negative(self, chinese_prompt: str) -> Optional[str]:
        """生成负面提示词"""
        if not self.check_service():
            print("[错误] LLM 服务未启动，请先运行 start_llm.py")
            return None

        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                json={
                    "model": self.config['model']['name'],
                    "messages": [
                        {"role": "system", "content": self.negative_prompt_template},
                        {"role": "user", "content": chinese_prompt}
                    ],
                    "temperature": self.config['server']['temperature'],
                    "top_p": self.config['server']['top_p'],
                    "max_tokens": 256
                },
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content'].strip()
            else:
                print(f"[错误] API 调用失败: {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            print("[错误] 请求超时，请检查服务状态")
            return None
        except Exception as e:
            print(f"[错误] 生成失败: {e}")
            return None

    def translate_prompt(self, chinese_prompt: str) -> Dict[str, Optional[str]]:
        """
        翻译提示词（API 调用模式）

        Args:
            chinese_prompt: 中文描述

        Returns:
            dict: {'positive': str, 'negative': str}
        """
        positive = self.generate_positive(chinese_prompt)
        negative = self.generate_negative(chinese_prompt)

        return {
            'positive': positive,
            'negative': negative
        }


def interactive_mode(translator: PromptTranslator, prompt: str):
    """命令行交互模式"""
    print("\n" + "=" * 60)
    print(" " * 15 + "提示词翻译器")
    print("=" * 60 + "\n")

    print(f"输入: {prompt}")
    print("\n[处理中...]\n")

    result = translator.translate_prompt(prompt)

    if result['positive']:
        print("[正面提示词]")
        print(result['positive'])
        print()

    if result['negative']:
        print("[负面提示词]")
        print(result['negative'])
        print()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='提示词翻译器 - 将中文描述转换为 SD 提示词',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python prompt_translator.py -i "一个长发女孩，穿着校服，坐在教室里"
  python prompt_translator.py -i "可爱的猫娘" -t custom_template.yaml
        """
    )

    parser.add_argument('-i', '--input', required=True, help='中文描述')
    parser.add_argument('-t', '--template', help='自定义模板 YAML 文件路径')
    parser.add_argument('-c', '--config', help='LLM 配置文件路径')
    parser.add_argument('-o', '--output', help='输出格式: json|text (默认: text)')

    args = parser.parse_args()

    # 创建翻译器
    translator = PromptTranslator(config_path=args.config)

    # 加载自定义模板
    if args.template:
        if not translator.load_custom_template(args.template):
            sys.exit(1)

    # 检查服务状态
    if not translator.check_service():
        print("[错误] LLM 服务未启动")
        print("  请先运行: python scripts/start_llm.py")
        sys.exit(1)

    # 执行翻译
    result = translator.translate_prompt(args.input)

    # 输出结果
    if args.output == 'json':
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if result['positive']:
            print(result['positive'])
        if result['negative']:
            print(f"Negative: {result['negative']}")


# 允许作为模块导入
def translate_prompt(chinese_prompt: str, config_path: str = None) -> Dict[str, Optional[str]]:
    """
    翻译提示词（供外部调用）

    Args:
        chinese_prompt: 中文描述
        config_path: 配置文件路径（可选）

    Returns:
        dict: {'positive': str, 'negative': str}
    """
    translator = PromptTranslator(config_path=config_path)
    return translator.translate_prompt(chinese_prompt)


if __name__ == "__main__":
    main()
