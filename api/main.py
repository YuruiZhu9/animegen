"""AnimeGen 统一 API 服务入口"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.core.config import get_config
from api.core.exceptions import AnimeGenException
from api.db.database import get_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    print(f"AnimeGen API v1.4.0 启动")
    print(f"  SD WebUI: {cfg.sd.base_url}")
    print(f"  LLM 服务: {cfg.llm.base_url}")
    db = await get_db()
    print(f"  数据库已初始化")

    # 初始化工作流引擎
    from api.routes.workflow import init_workflows
    wf_count = await init_workflows()
    print(f"  工作流已加载: {wf_count} 个")

    # 注册前端静态文件
    from api.routes.frontend import register_frontend
    register_frontend(app)
    print("  前端已注册: /")

    yield

    # 关闭任务队列
    from api.workflow.queue import get_task_queue
    queue = get_task_queue()
    await queue.stop()
    print("  任务队列已关闭")

    await db.close()
    print("AnimeGen API 已关闭")


app = FastAPI(
    title="AnimeGen API",
    description="RTX4060 AI 二次元制图工作站 统一 API",
    version="1.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AnimeGenException)
async def animegen_exception_handler(request: Request, exc: AnimeGenException):
    return JSONResponse(
        status_code=400,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


# 注册路由
from api.routes.generate import router as generate_router
from api.routes.gallery import router as gallery_router
from api.routes.models import router as models_router
from api.routes.llm import router as llm_router
from api.routes.system import router as system_router
from api.routes.lora import router as lora_router
from api.routes.postprocess import router as postprocess_router
from api.routes.civitai import router as civitai_router
from api.routes.controlnet import router as controlnet_router
from api.routes.workflow import router as workflow_router
from api.routes.auth import router as auth_router

app.include_router(auth_router)
app.include_router(generate_router)
app.include_router(gallery_router)
app.include_router(models_router)
app.include_router(llm_router)
app.include_router(system_router)
app.include_router(lora_router)
app.include_router(postprocess_router)
app.include_router(civitai_router)
app.include_router(controlnet_router)
app.include_router(workflow_router)


@app.get("/")
async def root():
    return {
        "name": "AnimeGen API",
        "version": "1.4.0",
        "description": "RTX4060 AI 二次元制图工作站",
        "endpoints": {
            "generate": "/api/v1/generate",
            "gallery": "/api/v1/gallery",
            "models": "/api/v1/models",
            "llm": "/api/v1/llm",
            "lora": "/api/v1/lora",
            "postprocess": "/api/v1/postprocess",
            "system": "/api/v1/system",
            "civitai": "/api/civitai",
            "controlnet": "/controlnet",
            "workflow": "/workflow",
        },
    }
