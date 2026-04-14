# AnimeGen — RTX4060 AI 二次元制图工作站

![Version](https://img.shields.io/badge/version-v1.4-blue)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-green)
![GPU](https://img.shields.io/badge/GPU-RTX%204060%208G-orange)

本地离线运行的 AI 二次元图片生成工作站，基于 [Illustrious SDXL](https://huggingface.co/OnodaiOfIllustrious/illustrious-sdxl) 模型，专为 **RTX4060 8GB 显存**深度优化。

---

## 核心特性

- **一键启动** — 双击 `start.bat` 即可运行全部服务（SD WebUI + LLM + FastAPI）
- **中文友好** — LLM 驱动的提示词翻译，中文描述 → 英文 tag
- **LoRA 动态管理** — 角色/风格 LoRA 即插即用，按需加载释放显存
- **ControlNet 引导** — 姿势控制、线稿上色、深度图等高级生成
- **后处理管线** — 超分辨率 + 人脸修复，一键输出成品级图片
- **画廊系统** — 生成历史、评分、标签、搜索、导出
- **工作流引擎** — 可视化编排复杂创作流程
- **Civitai 集成** — 浏览器直接下载社区模型
- **统一 API 层** — FastAPI 对外提供 REST API，可二次开发

---

## 系统架构

```
┌──────────────────────────────────────────────────────┐
│                   前端 / 客户端                        │
│     浏览器 → SD WebUI (端口 7860)                     │
│     外部应用 → FastAPI (端口 8888)                    │
└────────────────────┬─────────────────────────────────┘
                     │
    ┌────────────────▼────────────────┐
    │          统一 API 层               │
    │  FastAPI — 生成/画廊/模型/工作流   │
    └────────────────┬────────────────┘
                     │
    ┌────────────────▼────────────────┐
    │            核心服务层               │
    │  SD WebUI API  │  LLM (llama.cpp) │
    │  ControlNet    │  后处理 (ESRGAN)  │
    └───────────────────────────────────┘
```

---

## 快速开始

### 环境要求

| 项目 | 最低要求 | 推荐 |
|------|----------|------|
| 操作系统 | Windows 10/11 | Windows 11 |
| 显卡 | RTX 3060 12GB / RTX 4060 8GB | RTX 4060 8GB |
| 显存 | 8GB | 8GB |
| 内存 | 16GB | 32GB |
| 磁盘 | 50GB 可用空间 | 100GB SSD |

### 安装步骤

**1. 克隆本仓库**

```bash
git clone <repo-url>
cd animegen
```

**2. 运行安装脚本**

```batch
.\install.bat
```

脚本会自动：
- 检测 Python 3.10+ 和 CUDA 环境
- 创建 Python 虚拟环境
- 安装 PyTorch（GPU 版本）和所有依赖
- 运行环境检测

**3. 下载模型文件**

将以下模型放入对应目录：

| 模型 | 路径 | 大小 |
|------|------|------|
| Illustrious SDXL | `models/illustrious/illustrious-sdxl.safetensors` | ~7GB |
| PolyCoder 0.4B INT4（LLM） | `models/poly/polycoder-0.4b-int4.gguf` | ~300MB |
| llama-server.exe | `llama-cpp/llama-server.exe` | 来自 [llama.cpp](https://github.com/ggerganov/llama.cpp) |

或使用 Civitai API 下载：
```bash
python scripts/download_models.py --list
python scripts/download_models.py <model-id>
```

**4. 启动服务**

```batch
.\start.bat
```

启动内容：
- FastAPI API 服务 → `http://localhost:8888`
- SD WebUI → `http://localhost:7860`
- LLM 服务 → `http://localhost:8080`
- 显存监控窗口

---

## API 文档

启动后访问交互式文档：
- **Swagger UI**: `http://localhost:8888/docs`
- **ReDoc**: `http://localhost:8888/redoc`

### 主要端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/v1/generate/txt2img` | POST | 文生图 |
| `/api/v1/generate/img2img` | POST | 图生图 |
| `/api/v1/generate/inpaint` | POST | 局部重绘 |
| `/api/v1/generate/interrogate` | POST | 图片反推提示词 |
| `/api/v1/generate/batch` | POST | 批量生成 |
| `/controlnet/generate` | POST | ControlNet 生成 |
| `/controlnet/preprocess` | POST | ControlNet 预处理 |
| `/api/v1/gallery/images` | GET | 图片列表 |
| `/api/v1/gallery/images/{id}` | GET | 图片详情 |
| `/api/v1/gallery/images/{id}/rate` | PUT | 评分 |
| `/api/v1/gallery/export` | POST | 导出（json/csv/zip）|
| `/api/v1/lora/list` | GET | LoRA 列表 |
| `/api/v1/postprocess/upscale` | POST | 超分辨率 |
| `/api/v1/postprocess/pipeline` | POST | 后处理管线 |
| `/workflow/execute` | POST | 执行工作流 |
| `/workflow/tasks` | GET | 任务队列 |
| `/api/civitai/search` | POST | Civitai 模型搜索 |
| `/api/civitai/download` | POST | Civitai 模型下载 |

### 使用示例

**文生图：**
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

**LLM 翻译：**
```bash
curl -X POST http://localhost:8888/api/v1/llm/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "一个可爱的猫娘角色，穿着女仆装"}'
```

---

## 目录结构

```
animegen/
├── api/                          # FastAPI 统一 API 层
│   ├── core/                    # 核心配置和异常
│   ├── db/                      # SQLite 数据库 ORM
│   ├── models/                 # Pydantic 数据模型
│   ├── routes/                 # API 路由（生成/画廊/模型/工作流等）
│   ├── services/               # 服务封装（SD/LLM/后处理/Civitai）
│   └── workflow/              # 工作流引擎（节点/队列/解析器）
├── config/                      # 配置文件
│   ├── presets/               # 参数预设（character/scene/portrait）
│   ├── prompts/              # 提示词模板
│   └── workflows/            # 预设工作流 YAML
├── data/
│   ├── gallery/              # 画廊数据库
│   └── tags/               # Danbooru 标签库（161 tags）
├── models/                   # 模型文件目录
│   ├── illustrious/        # SDXL 基础模型
│   ├── lora/              # LoRA 模型
│   ├── controlnet/         # ControlNet 模型
│   ├── upscale/           # 超分模型
│   └── poly/              # LLM 模型
├── output/                    # 生成图片输出
├── scripts/                   # 工具脚本
│   ├── setup_env.py        # 环境检测
│   ├── start_api.py        # 启动 FastAPI
│   ├── start_llm.py        # 启动 LLM 服务
│   ├── start_sd.py         # 启动 SD WebUI
│   ├── download_models.py   # 模型下载器
│   ├── vram_monitor.py     # 显存监控
│   └── prompt_translator.py # 提示词翻译
├── install.bat                 # 一键安装脚本
├── start.bat                   # 一键启动脚本
├── stop.bat                   # 停止服务脚本
└── requirements.txt            # Python 依赖
```

---

## 配置说明

所有配置均通过 YAML 文件管理，位于 `config/` 目录：

| 文件 | 说明 |
|------|------|
| `sd_config.yaml` | SD WebUI 参数（分辨率/采样器/显存优化）|
| `llm_config.yaml` | LLM 服务参数（模型路径/端口/温度）|
| `models.yaml` | 模型下载配置（URL/路径/校验）|

**显存优化配置（RTX 4060 8GB）：**

```yaml
memory:
  medvram_sdxl: true    # SDXL 中等显存模式
  xformers: true        # xFormers 加速
  batch_size: 1         # 批处理大小
```

---

## 开发指南

### 项目约束

- **不做端到端测试** — 开发环境硬件与目标环境不同，跳过 GPU/模型加载验证
- **纯代码开发** — 只写代码，不下载模型、不启动服务
- **配置先行** — 外部依赖通过配置文件管理，不硬编码
- **持续迭代** — 完成一个版本立即进入下一个

### 启动开发服务器

```bash
# 激活虚拟环境
.\venv\Scripts\activate.bat

# 启动 API（热重载模式）
python scripts/start_api.py
```

### 添加新节点类型

在 `api/workflow/nodes.py` 中继承 `Node` 类：

```python
from .nodes import Node, NodeConfig, NodeResult, NodeStatus, register_node

@register_node("my_node")
class MyCustomNode(Node):
    async def execute(self, context: WorkflowContext) -> NodeResult:
        # 自定义逻辑
        return NodeResult(status=NodeStatus.COMPLETED, data={})
```

### 添加新 API 路由

在 `api/routes/` 下创建新文件，如 `api/routes/example.py`：

```python
from fastapi import APIRouter
router = APIRouter(prefix="/api/v1/example", tags=["example"])

@router.get("/")
async def example():
    return {"message": "Hello"}
```

然后在 `api/main.py` 中注册：

```python
from api.routes.example import router as example_router
app.include_router(example_router)
```

---

## 工作流引擎

项目内置可视化工作流引擎，支持 YAML 编写工作流 DSL。

### 预设工作流

| 文件 | 说明 |
|------|------|
| `simple_generate.yaml` | 基础文生图 |
| `translate_and_generate.yaml` | 中文翻译 → 生成 |
| `generate_and_upscale.yaml` | 生成 → 超分 |

### 自定义工作流示例

```yaml
id: my_workflow
name: 我的工作流
description: 示例

parameters:
  prompt: ""
  steps: 25

nodes:
  - id: translate
    type: translate
    name: 翻译提示词
    parameters:
      input: "{{prompt}}"
    dependencies: []

  - id: generate
    type: generate
    name: 生成图片
    parameters:
      steps: "{{steps}}"
    dependencies: [translate]

  - id: upscale
    type: upscale
    name: 超分放大
    parameters:
      scale: 2
    dependencies: [generate]
```

### 执行工作流

```bash
curl -X POST http://localhost:8888/workflow/execute \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_id": "my_workflow",
    "parameters": {"prompt": "可爱的猫娘"}
  }'
```

---

## 项目进度

| 版本 | 状态 | 说明 |
|------|------|------|
| V1.0 基础骨架 | ✅ | 目录结构、配置、脚本 |
| V1.1 核心服务 | ✅ | SD/LLM API 封装、FastAPI 层 |
| V1.2 提示词增强 | ✅ | Danbooru 标签库、LLM 翻译 |
| V1.3 LoRA 支持 | ✅ | 动态加载/卸载/管理 |
| V1.4 后处理链 | ✅ | 超分/修脸/管线编排 |
| **V1.5 ControlNet** | ✅ | ControlNet 生成与预处理 |
| **V2.0 画廊系统** | ✅ | CRUD/评分/标签/搜索/导出 |
| **V2.5 API 完善** | ✅ | 全路由完整实现 |
| **V3.0 工作流引擎** | ✅ | 引擎/节点/队列/DSL |

---

## 常见问题

**Q: 显存不足怎么办？**
- 降低分辨率至 768×768 或 512×512
- 在 `sd_config.yaml` 中启用 `medvram_sdxl: true`
- 关闭 SD WebUI 中其他占用显存的扩展

**Q: LLM 翻译返回空结果？**
- 确认 llama.cpp 服务已在端口 8080 启动
- 检查 `llama-cpp/llama-server.exe` 是否存在
- 确认模型文件 `models/poly/*.gguf` 已下载

**Q: 如何添加新的 LoRA？**
- 将 `.safetensors` 文件放入 `models/lora/` 目录
- 重启 API 服务，自动扫描并加载

**Q: ControlNet 模型在哪下载？**
- 从 [Civitai ControlNet Collection](https://civitai.com) 下载
- 放入 `models/controlnet/` 目录
- 文件名包含类型提示（如 `controlnet_canny.safetensors`）

---

## 致谢

- [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui)
- [Illustrious SDXL](https://huggingface.co/OnodaiOfIllustrious/illustrious-sdxl)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [Danbooru 标签库](https://github.com/DawnBlader/Danbooru-node-api)
