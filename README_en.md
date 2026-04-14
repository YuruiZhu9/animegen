# AnimeGen — RTX4060 AI Anime Art Workstation

![Version](https://img.shields.io/badge/version-v1.4-blue)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-green)
![GPU](https://img.shields.io/badge/GPU-RTX%204060%208G-orange)

A fully offline AI anime art generation workstation, powered by [Illustrious SDXL](https://huggingface.co/OnodaiOfIllustrious/illustrious-sdxl), optimized for **NVIDIA RTX 4060 8GB VRAM**.

---

## Key Features

- **One-click startup** — Run all services (SD WebUI + LLM + FastAPI) with a single `start.bat`
- **Chinese-friendly** — LLM-powered prompt translation: Chinese → English tags
- **Dynamic LoRA management** — Hot-swap character/style LoRAs with automatic VRAM release
- **ControlNet guidance** — Pose control, lineart coloring, depth mapping, and more
- **Post-processing pipeline** — Upscaling + face restoration in one step
- **Gallery system** — Generation history, ratings, tags, search, and export
- **Workflow engine** — YAML-defined pipelines with parallel node execution
- **Civitai integration** — Search and download community models via API
- **Unified API layer** — FastAPI REST API for external integrations

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   Frontend / Clients                     │
│     Browser → SD WebUI (port 7860)                     │
│     External → FastAPI (port 8888)                      │
└────────────────────┬──────────────────────────────────┘
                     │
    ┌────────────────▼────────────────┐
    │           Unified API Layer          │
    │  FastAPI — Generation/Gallery/Models/Workflows  │
    └────────────────┬────────────────┘
                     │
    ┌────────────────▼────────────────┐
    │              Core Services              │
    │  SD WebUI API │ LLM (llama.cpp) │
    │  ControlNet    │ Postprocess (ESRGAN) │
    └───────────────────────────────────────┘
```

---

## Quick Start

### Requirements

| Item | Minimum | Recommended |
|------|---------|-------------|
| OS | Windows 10/11 | Windows 11 |
| GPU | RTX 3060 12GB / RTX 4060 8GB | RTX 4060 8GB |
| VRAM | 8GB | 8GB |
| RAM | 16GB | 32GB |
| Disk | 50GB free | 100GB SSD |

### Installation

**1. Clone the repository**

```bash
git clone <repo-url>
cd animegen
```

**2. Run the install script**

```batch
.\install.bat
```

This will automatically:
- Detect Python 3.10+ and CUDA
- Create a Python virtual environment
- Install PyTorch (GPU) and all dependencies
- Run environment diagnostics

**3. Download model files**

Place the following models in their designated directories:

| Model | Path | Size |
|-------|------|------|
| Illustrious SDXL | `models/illustrious/illustrious-sdxl.safetensors` | ~7GB |
| PolyCoder 0.4B INT4 (LLM) | `models/poly/polycoder-0.4b-int4.gguf` | ~300MB |
| llama-server.exe | `llama-cpp/llama-server.exe` | from [llama.cpp](https://github.com/ggerganov/llama.cpp) |

Or use the Civitai API:
```bash
python scripts/download_models.py --list
python scripts/download_models.py <model-id>
```

**4. Start services**

```batch
.\start.bat
```

This launches:
- FastAPI API → `http://localhost:8888`
- SD WebUI → `http://localhost:7860`
- LLM service → `http://localhost:8080`
- VRAM monitor window

---

## API Documentation

Interactive docs are available after startup:
- **Swagger UI**: `http://localhost:8888/docs`
- **ReDoc**: `http://localhost:8888/redoc`

### Key Endpoints

| Endpoint | Method | Description |
|---------|--------|-------------|
| `/api/v1/generate/txt2img` | POST | Text-to-image |
| `/api/v1/generate/img2img` | POST | Image-to-image |
| `/api/v1/generate/inpaint` | POST | Inpainting |
| `/api/v1/generate/interrogate` | POST | Image → prompt |
| `/api/v1/generate/batch` | POST | Batch generation |
| `/controlnet/generate` | POST | ControlNet generation |
| `/controlnet/preprocess` | POST | ControlNet preprocessing |
| `/api/v1/gallery/images` | GET | Gallery image list |
| `/api/v1/gallery/images/{id}` | GET | Image detail |
| `/api/v1/gallery/images/{id}/rate` | PUT | Rate image |
| `/api/v1/gallery/export` | POST | Export (json/csv/zip) |
| `/api/v1/lora/list` | GET | LoRA list |
| `/api/v1/postprocess/upscale` | POST | Upscaling |
| `/api/v1/postprocess/pipeline` | POST | Postprocess pipeline |
| `/workflow/execute` | POST | Execute workflow |
| `/workflow/tasks` | GET | Task queue |
| `/api/civitai/search` | POST | Civitai model search |
| `/api/civitai/download` | POST | Civitai model download |

### Usage Examples

**Text-to-image:**
```bash
curl -X POST http://localhost:8888/api/v1/generate/txt2img \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "1girl, solo, long hair, school uniform, classroom",
    "negative_prompt": "lowres, bad anatomy",
    "steps": 25,
    "cfg_scale": 7.0,
    "width": 1024,
    "height": 1024
  }'
```

**LLM Translation:**
```bash
curl -X POST http://localhost:8888/api/v1/llm/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "A cute catgirl in a maid outfit"}'
```

---

## Project Structure

```
animegen/
├── api/                          # FastAPI unified API layer
│   ├── core/                    # Config and exceptions
│   ├── db/                      # SQLite ORM
│   ├── models/                 # Pydantic data models
│   ├── routes/                 # API routes (generate/gallery/models/workflow)
│   ├── services/               # Service wrappers (SD/LLM/postprocess/Civitai)
│   └── workflow/            # Workflow engine (nodes/queue/parser)
├── config/                      # Configuration files
│   ├── presets/               # Parameter presets (character/scene/portrait)
│   ├── prompts/              # Prompt templates
│   └── workflows/           # Built-in workflow YAML files
├── data/
│   ├── gallery/              # Gallery database
│   └── tags/               # Danbooru tag library (161 tags)
├── models/                   # Model file directories
│   ├── illustrious/        # SDXL base model
│   ├── lora/              # LoRA models
│   ├── controlnet/         # ControlNet models
│   ├── upscale/           # Upscaling models
│   └── poly/             # LLM models
├── output/                    # Generated image output
├── scripts/                   # Utility scripts
│   ├── setup_env.py        # Environment check
│   ├── start_api.py       # Start FastAPI
│   ├── start_llm.py       # Start LLM service
│   ├── start_sd.py        # Start SD WebUI
│   ├── download_models.py  # Model downloader
│   ├── vram_monitor.py    # VRAM monitor
│   └── prompt_translator.py # Prompt translator
├── install.bat                 # One-click installer
├── start.bat                   # One-click launcher
├── stop.bat                   # Service stop script
└── requirements.txt          # Python dependencies
```

---

## Configuration

All settings are managed via YAML files in `config/`:

| File | Description |
|------|-------------|
| `sd_config.yaml` | SD WebUI parameters (resolution/sampler/VRAM optimization) |
| `llm_config.yaml` | LLM service parameters (model path/port/temperature) |
| `models.yaml` | Model download config (URL/path/checksum) |

**VRAM optimization (RTX 4060 8GB):**

```yaml
memory:
  medvram_sdxl: true    # SDXL medium VRAM mode
  xformers: true         # xFormers attention acceleration
  batch_size: 1          # Batch size
```

---

## Development Guide

### Development Constraints

- **No end-to-end testing** — Dev hardware differs from target; skip GPU/model load tests
- **Code-only development** — Write code only; no model downloads or service launches
- **Config-first** — All external dependencies managed via config files, no hardcoding
- **Continuous iteration** — Move to next version immediately after completing one

### Starting the Dev Server

```bash
# Activate virtual environment
.\venv\Scripts\activate.bat

# Start API with hot reload
python scripts/start_api.py
```

### Adding a New Node Type

Inherit from `Node` in `api/workflow/nodes.py`:

```python
from .nodes import Node, NodeConfig, NodeResult, NodeStatus, register_node

@register_node("my_node")
class MyCustomNode(Node):
    async def execute(self, context: WorkflowContext) -> NodeResult:
        # Custom logic
        return NodeResult(status=NodeStatus.COMPLETED, data={})
```

### Adding a New API Route

Create a new file in `api/routes/`, e.g. `api/routes/example.py`:

```python
from fastapi import APIRouter
router = APIRouter(prefix="/api/v1/example", tags=["example"])

@router.get("/")
async def example():
    return {"message": "Hello"}
```

Then register it in `api/main.py`:

```python
from api.routes.example import router as example_router
app.include_router(example_router)
```

---

## Workflow Engine

The project includes a YAML-based workflow DSL with parallel node execution.

### Built-in Workflows

| File | Description |
|------|-------------|
| `simple_generate.yaml` | Basic text-to-image |
| `translate_and_generate.yaml` | Chinese → translate → generate |
| `generate_and_upscale.yaml` | Generate → upscale |

### Custom Workflow Example

```yaml
id: my_workflow
name: My Workflow
description: Example

parameters:
  prompt: ""
  steps: 25

nodes:
  - id: translate
    type: translate
    name: Translate Prompt
    parameters:
      input: "{{prompt}}"
    dependencies: []

  - id: generate
    type: generate
    name: Generate Image
    parameters:
      steps: "{{steps}}"
    dependencies: [translate]

  - id: upscale
    type: upscale
    name: Upscale
    parameters:
      scale: 2
    dependencies: [generate]
```

### Executing a Workflow

```bash
curl -X POST http://localhost:8888/workflow/execute \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_id": "my_workflow",
    "parameters": {"prompt": "cute catgirl"}
  }'
```

---

## Project Status

| Version | Status | Description |
|---------|--------|-------------|
| V1.0 Foundation | ✅ | Directory structure, config, scripts |
| V1.1 Core Services | ✅ | SD/LLM API wrappers, FastAPI layer |
| V1.2 Prompt Enhancement | ✅ | Danbooru tag library, LLM translation |
| V1.3 LoRA Support | ✅ | Dynamic load/unload/management |
| V1.4 Post-processing | ✅ | Upscaling/face restoration/pipeline |
| **V1.5 ControlNet** | ✅ | ControlNet generation and preprocessing |
| **V2.0 Gallery System** | ✅ | CRUD/ratings/tags/search/export |
| **V2.5 API Completion** | ✅ | All routes fully implemented |
| **V3.0 Workflow Engine** | ✅ | Engine/nodes/queue/DSL |

---

## FAQ

**Q: Out of VRAM?**
- Lower resolution to 768×768 or 512×512
- Enable `medvram_sdxl: true` in `sd_config.yaml`
- Disable other VRAM-consuming extensions in SD WebUI

**Q: LLM translation returns empty?**
- Confirm llama.cpp is running on port 8080
- Check `llama-cpp/llama-server.exe` exists
- Confirm model file `models/poly/*.gguf` is downloaded

**Q: How to add a new LoRA?**
- Place `.safetensors` files in `models/lora/`
- Restart the API service — it scans automatically

**Q: Where to download ControlNet models?**
- Download from [Civitai ControlNet Collection](https://civitai.com)
- Place in `models/controlnet/`
- Filenames contain type hints (e.g. `controlnet_canny.safetensors`)

---

## Acknowledgements

- [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui)
- [Illustrious SDXL](https://huggingface.co/OnodaiOfIllustrious/illustrious-sdxl)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [Danbooru Tag Library](https://github.com/DawnBlader/Danbooru-node-api)
