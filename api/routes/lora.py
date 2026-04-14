"""LoRA 管理 API 路由"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/lora", tags=["lora"])
router.api_dependencies.append(Depends(get_current_api_key))


class LoraActivateRequest(BaseModel):
    loras: List[dict]  # [{name, weight}]

class LoraMetaUpdate(BaseModel):
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    category: Optional[str] = None
    recommended_weight: Optional[float] = None


@router.get("/list")
async def list_loras(category: Optional[str] = None):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    loras = mgr.scan()
    if category:
        loras = [l for l in loras if l.get("category") == category]
    return {"loras": loras, "count": len(loras)}


@router.get("/categories")
async def lora_categories():
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    return {"categories": mgr.get_categories()}


@router.get("/{name}")
async def get_lora(name: str):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    lora = mgr.get(name)
    if not lora:
        raise HTTPException(404, f"LoRA 未找到: {name}")
    return lora


@router.put("/{name}/meta")
async def update_lora_meta(name: str, req: LoraMetaUpdate):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    meta = {k: v for k, v in req.model_dump().items() if v is not None}
    mgr.update_meta(name, meta)
    updated = mgr.get(name)
    if not updated:
        raise HTTPException(404, f"LoRA 未找到: {name}")
    return {"status": "ok", "lora": updated}


@router.delete("/{name}")
async def delete_lora(name: str):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    if not mgr.delete(name):
        raise HTTPException(404, f"LoRA 未找到: {name}")
    return {"status": "deleted", "name": name}


@router.get("/search/{query}")
async def search_lora(query: str, category: Optional[str] = None):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    results = mgr.search(query, category=category)
    return {"results": results, "count": len(results)}


@router.post("/recommend")
async def recommend_loras(tags: List[str], limit: int = 5):
    from api.services.lora_manager import LoraManager
    mgr = LoraManager()
    results = mgr.recommend(tags, limit=limit)
    return {"results": results, "count": len(results)}
