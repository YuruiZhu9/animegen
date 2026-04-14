"""AnimeGen 全局配置管理"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List

import yaml


PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass
class SDConfig:
    base_url: str = "http://127.0.0.1:7860"
    checkpoint_dir: str = "models/illustrious"
    default_checkpoint: str = "illustrious-sdxl.safetensors"
    medvram_sdxl: bool = True
    xformers: bool = True
    precision: str = "fp16"
    batch_size: int = 1
    default_width: int = 1024
    default_height: int = 1024
    default_sampler: str = "DPM++ 2M Karras"
    default_steps: int = 25
    default_cfg_scale: float = 7.0
    port: int = 7860


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080"
    model_path: str = "models/poly/polycoder-0.4b-int4.gguf"
    model_name: str = "PolyCoder 0.4B INT4"
    n_gpu_layers: int = -1
    n_ctx: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    port: int = 8080


@dataclass
class APIConfig:
    host: str = "127.0.0.1"
    port: int = 8888
    cors_origins: list = field(default_factory=lambda: ["*"])
    debug: bool = False
    auth_enabled: bool = False
    api_keys: List[str] = field(default_factory=list)


@dataclass
class DatabaseConfig:
    path: str = "data/animegen.db"


@dataclass
class AppConfig:
    sd: SDConfig = field(default_factory=SDConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    api: APIConfig = field(default_factory=APIConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)


def _load_yaml(filename: str) -> dict:
    path = CONFIG_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_config() -> AppConfig:
    sd_raw = _load_yaml("sd_config.yaml")
    llm_raw = _load_yaml("llm_config.yaml")
    api_raw = _load_yaml("api_config.yaml")

    sd = SDConfig()
    if sd_raw:
        model = sd_raw.get("model", {})
        memory = sd_raw.get("memory", {})
        generation = sd_raw.get("generation", {})
        api = sd_raw.get("api", {})
        sampler = generation.get("sampler", {})
        sd.checkpoint_dir = model.get("checkpoint_dir", sd.checkpoint_dir)
        sd.default_checkpoint = model.get("default_checkpoint", sd.default_checkpoint)
        sd.medvram_sdxl = memory.get("medvram_sdxl", sd.medvram_sdxl)
        sd.xformers = memory.get("xformers", sd.xformers)
        sd.batch_size = memory.get("batch_size", sd.batch_size)
        sd.default_width = generation.get("default_width", sd.default_width)
        sd.default_height = generation.get("default_height", sd.default_height)
        sd.default_sampler = sampler.get("default", sd.default_sampler)
        sd.default_steps = generation.get("steps", {}).get("default", sd.default_steps)
        sd.default_cfg_scale = generation.get("cfg_scale", {}).get("default", sd.default_cfg_scale)
        sd.port = api.get("port", sd.port)
        sd.base_url = f"http://{api.get('host', '127.0.0.1')}:{sd.port}"

    llm = LLMConfig()
    if llm_raw:
        m = llm_raw.get("model", {})
        s = llm_raw.get("server", {})
        llm.model_path = m.get("path", llm.model_path)
        llm.model_name = m.get("name", llm.model_name)
        llm.base_url = f"http://{s.get('host', '127.0.0.1')}:{s.get('port', 8080)}"
        llm.n_gpu_layers = s.get("n_gpu_layers", llm.n_gpu_layers)
        llm.n_ctx = s.get("n_ctx", llm.n_ctx)
        llm.temperature = s.get("temperature", llm.temperature)
        llm.top_p = s.get("top_p", llm.top_p)
        llm.port = s.get("port", llm.port)

    api_cfg = APIConfig()
    if api_raw:
        a = api_raw.get("api", {})
        auth = api_raw.get("auth", {})
        cache = api_raw.get("cache", {})
        api_cfg.host = a.get("host", api_cfg.host)
        api_cfg.port = a.get("port", api_cfg.port)
        api_cfg.debug = a.get("debug", api_cfg.debug)
        api_cfg.cors_origins = a.get("cors_origins", api_cfg.cors_origins)
        api_cfg.auth_enabled = auth.get("enabled", api_cfg.auth_enabled)
        api_cfg.api_keys = auth.get("keys", api_cfg.api_keys)

    return AppConfig(sd=sd, llm=llm, api=api_cfg)


_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config
