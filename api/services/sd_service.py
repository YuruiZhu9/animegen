"""SD WebUI API 服务封装"""

import base64
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from api.core.config import get_config
from api.core.exceptions import GenerationError, ServiceUnavailableError


class SDService:
    """AUTOMATIC1111 SD WebUI HTTP API 封装"""

    def __init__(self, base_url: str = None):
        cfg = get_config()
        self.base_url = base_url or cfg.sd.base_url
        self.client = httpx.Client(timeout=180.0)

    # ─── 生成 ───

    def txt2img(
        self,
        prompt: str,
        negative_prompt: str = "",
        seed: int = -1,
        steps: int = 25,
        cfg_scale: float = 7.0,
        sampler_name: str = "DPM++ 2M Karras",
        width: int = 1024,
        height: int = 1024,
        loras: Optional[List[Dict]] = None,
        override_settings: Optional[Dict] = None,
        **kwargs,
    ) -> Dict:
        prompt = self._build_lora_prompt(prompt, loras)
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampler_name": sampler_name,
            "width": width,
            "height": height,
            "override_settings": override_settings or {},
        }
        payload.update(kwargs)
        return self._call("/sdapi/v1/txt2img", payload)

    def img2img(
        self,
        init_images: List[str],
        prompt: str = "",
        negative_prompt: str = "",
        seed: int = -1,
        steps: int = 25,
        cfg_scale: float = 7.0,
        sampler_name: str = "DPM++ 2M Karras",
        denoising_strength: float = 0.5,
        width: int = 1024,
        height: int = 1024,
        loras: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Dict:
        prompt = self._build_lora_prompt(prompt, loras)
        images_b64 = [self._image_to_b64(img) for img in init_images]
        payload = {
            "init_images": images_b64,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampler_name": sampler_name,
            "denoising_strength": denoising_strength,
            "width": width,
            "height": height,
        }
        payload.update(kwargs)
        return self._call("/sdapi/v1/img2img", payload)

    def inpaint(
        self,
        init_image: str,
        mask: str,
        prompt: str = "",
        negative_prompt: str = "",
        seed: int = -1,
        steps: int = 25,
        cfg_scale: float = 7.0,
        sampler_name: str = "DPM++ 2M Karras",
        denoising_strength: float = 0.75,
        inpaint_full_res: bool = True,
        inpaint_full_res_padding: int = 32,
        inpaint_mask_blur: int = 4,
        **kwargs,
    ) -> Dict:
        payload = {
            "init_images": [self._image_to_b64(init_image)],
            "mask": self._image_to_b64(mask),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampler_name": sampler_name,
            "denoising_strength": denoising_strength,
            "inpaint_full_res": inpaint_full_res,
            "inpaint_full_res_padding": inpaint_full_res_padding,
            "inpainting_mask_invert": 0,
            "inpainting_fill": 1,
            "mask_blur": inpaint_mask_blur,
        }
        payload.update(kwargs)
        return self._call("/sdapi/v1/img2img", payload)

    # ─── ControlNet ───

    def controlnet_txt2img(
        self,
        prompt: str,
        controlnet_units: List[Dict],
        negative_prompt: str = "",
        seed: int = -1,
        steps: int = 25,
        cfg_scale: float = 7.0,
        sampler_name: str = "DPM++ 2M Karras",
        width: int = 1024,
        height: int = 1024,
        **kwargs,
    ) -> Dict:
        """
        使用 ControlNet 进行文生图

        Args:
            prompt: 正面提示词
            controlnet_units: ControlNet 单元配置列表，每项包含:
                - input_image: Base64 编码的控制图像
                - module: 预处理器名称 (如 "canny", "depth_midas")
                - model: ControlNet 模型名称
                - weight: 权重 (0-2)
                - guidance_start / guidance_end: 引导步数范围
                - processor_res: 预处理器分辨率
                - threshold_a / threshold_b: 阈值参数
            **kwargs: 其他 SD API 参数

        Returns:
            生成结果
        """
        args_list = []
        for unit in controlnet_units:
            args = {
                "input_image": unit.get("input_image", ""),
                "module": unit.get("module", "canny"),
                "model": unit.get("model", ""),
                "weight": unit.get("weight", 1.0),
                "guidance_start": unit.get("guidance_start", 0.0),
                "guidance_end": unit.get("guidance_end", 1.0),
                "processor_res": unit.get("processor_res", 512),
                "threshold_a": unit.get("threshold_a", 64),
                "threshold_b": unit.get("threshold_b", 64),
                "resize_mode": unit.get("resize_mode", "resize"),
                "loopback": unit.get("loopback", False),
            }
            args_list.append(args)

        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampler_name": sampler_name,
            "width": width,
            "height": height,
            "override_settings": {},
            "alwayson_scripts": {
                "ControlNet": {
                    "args": args_list
                }
            },
        }
        payload.update(kwargs)
        return self._call("/sdapi/v1/txt2img", payload)

    def controlnet_img2img(
        self,
        init_images: List[str],
        controlnet_units: List[Dict],
        prompt: str = "",
        negative_prompt: str = "",
        seed: int = -1,
        steps: int = 25,
        cfg_scale: float = 7.0,
        sampler_name: str = "DPM++ 2M Karras",
        denoising_strength: float = 0.5,
        width: int = 1024,
        height: int = 1024,
        **kwargs,
    ) -> Dict:
        """
        使用 ControlNet 进行图生图

        Args:
            init_images: 初始图像列表 (Base64 或文件路径)
            controlnet_units: ControlNet 单元配置列表
            prompt: 提示词
            **kwargs: 其他 SD API 参数

        Returns:
            生成结果
        """
        args_list = []
        for unit in controlnet_units:
            args = {
                "input_image": unit.get("input_image", ""),
                "module": unit.get("module", "canny"),
                "model": unit.get("model", ""),
                "weight": unit.get("weight", 1.0),
                "guidance_start": unit.get("guidance_start", 0.0),
                "guidance_end": unit.get("guidance_end", 1.0),
                "processor_res": unit.get("processor_res", 512),
                "threshold_a": unit.get("threshold_a", 64),
                "threshold_b": unit.get("threshold_b", 64),
                "resize_mode": unit.get("resize_mode", "resize"),
                "loopback": unit.get("loopback", False),
            }
            args_list.append(args)

        images_b64 = [self._image_to_b64(img) for img in init_images]
        payload = {
            "init_images": images_b64,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampler_name": sampler_name,
            "denoising_strength": denoising_strength,
            "width": width,
            "height": height,
            "override_settings": {},
            "alwayson_scripts": {
                "ControlNet": {
                    "args": args_list
                }
            },
        }
        payload.update(kwargs)
        return self._call("/sdapi/v1/img2img", payload)

    # ─── 查询 ───

    def get_models(self) -> List[Dict]:
        return self._get("/sdapi/v1/sd-models")

    def get_samplers(self) -> List[Dict]:
        return self._get("/sdapi/v1/samplers")

    def get_loras(self) -> List[Dict]:
        return self._get("/sdapi/v1/loras")

    def get_progress(self) -> Dict:
        return self._get("/sdapi/v1/progress")

    def get_options(self) -> Dict:
        return self._get("/sdapi/v1/options")

    def get_cmd_flags(self) -> Dict:
        return self._get("/sdapi/v1/cmd-flags")

    def interrogate(self, image: str, model: str = "clip") -> Dict[str, str]:
        """
        图片→提示词反推

        Args:
            image: 图片路径或 Base64
            model: 反推模型 (clip / deepdanbooru / waifu-diffusion)

        Returns:
            {"caption": str, "model": str}
        """
        payload = {
            "image": self._image_to_b64(image),
            "model": model,
        }
        try:
            resp = self.client.post(f"{self.base_url}/sdapi/v1/interrogate", json=payload)
            resp.raise_for_status()
            return {"caption": resp.json().get("caption", ""), "model": model}
        except httpx.HTTPStatusError as e:
            raise GenerationError(f"反推失败 {e.response.status_code}: {e.response.text[:200]}")
        except httpx.ConnectError:
            raise ServiceUnavailableError("SD WebUI")
        except Exception as e:
            raise GenerationError(str(e))

    def get_sd_models(self) -> List[Dict]:
        return self._get("/sdapi/v1/sd-models")

    # ─── 控制 ───

    def switch_model(self, model_name: str) -> bool:
        resp = self.client.post(
            f"{self.base_url}/sdapi/v1/options",
            json={"sd_model_checkpoint": model_name},
        )
        return resp.status_code == 200

    def interrupt(self) -> bool:
        resp = self.client.post(f"{self.base_url}/sdapi/v1/interrupt")
        return resp.status_code == 200

    def unload_model(self) -> bool:
        resp = self.client.post(f"{self.base_url}/sdapi/v1/unload-checkpoint")
        return resp.status_code == 200

    def reload_model(self) -> bool:
        resp = self.client.post(f"{self.base_url}/sdapi/v1/reload-checkpoint")
        return resp.status_code == 200

    # ─── 健康 ───

    def is_healthy(self) -> bool:
        try:
            resp = self.client.get(f"{self.base_url}/sdapi/v1/sd-models", timeout=5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    # ─── 内部 ───

    def _call(self, endpoint: str, payload: Dict) -> Dict:
        try:
            resp = self.client.post(f"{self.base_url}{endpoint}", json=payload)
            resp.raise_for_status()
            data = resp.json()
            images = data.get("images", [])
            saved_paths = []
            for i, img_b64 in enumerate(images):
                path = self._save_image(img_b64, i)
                if path:
                    saved_paths.append(path)
            return {
                "images": saved_paths,
                "seed": data.get("seed", payload.get("seed")),
                "parameters": data.get("parameters", {}),
                "info": data.get("info", ""),
            }
        except httpx.HTTPStatusError as e:
            raise GenerationError(f"SD API 返回错误 {e.response.status_code}: {e.response.text[:200]}")
        except httpx.ConnectError:
            raise ServiceUnavailableError("SD WebUI")
        except Exception as e:
            raise GenerationError(str(e))

    def _get(self, endpoint: str):
        try:
            resp = self.client.get(f"{self.base_url}{endpoint}")
            resp.raise_for_status()
            return resp.json()
        except httpx.ConnectError:
            raise ServiceUnavailableError("SD WebUI")

    def _save_image(self, img_b64: str, index: int) -> Optional[str]:
        try:
            output_dir = Path("output/images")
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{index}.png"
            filepath = output_dir / filename
            img_data = base64.b64decode(img_b64)
            filepath.write_bytes(img_data)
            return str(filepath)
        except Exception:
            return None

    @staticmethod
    def _image_to_b64(image_input: str) -> str:
        if image_input.startswith("data:"):
            return image_input.split(",", 1)[1]
        path = Path(image_input)
        if path.exists():
            return base64.b64encode(path.read_bytes()).decode("utf-8")
        return image_input

    @staticmethod
    def _build_lora_prompt(prompt: str, loras: Optional[List[Dict]]) -> str:
        if not loras:
            return prompt
        lora_tags = []
        for lora in loras:
            name = lora.get("name", "")
            weight = lora.get("weight", 1.0)
            if name:
                lora_tags.append(f"<lora:{name}:{weight}>")
        if lora_tags:
            return prompt + ", " + ", ".join(lora_tags) if prompt else ", ".join(lora_tags)
        return prompt
