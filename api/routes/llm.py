"""LLM 交互 API 路由"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/llm", tags=["llm"])
router.api_dependencies.append(Depends(get_current_api_key))


class TranslateRequest(BaseModel):
    text: str
    generate_negative: bool = True

class TranslateResponse(BaseModel):
    positive: str = ""
    negative: str = ""

class SuggestRequest(BaseModel):
    partial: str
    limit: int = 10

class SuggestResponse(BaseModel):
    tags: List[str] = []

class InterrogateRequest(BaseModel):
    description: str

class TemplateInfo(BaseModel):
    name: str
    category: str
    preview: str = ""


@router.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    from api.services.llm_service import LLMService
    svc = LLMService()
    if not svc.is_healthy():
        raise HTTPException(503, "LLM 服务不可用")
    result = svc.translate_prompt(req.text)
    return TranslateResponse(positive=result.get("positive", ""), negative=result.get("negative", ""))


@router.post("/suggest", response_model=SuggestResponse)
async def suggest(req: SuggestRequest):
    from api.services.llm_service import LLMService
    svc = LLMService()
    if not svc.is_healthy():
        raise HTTPException(503, "LLM 服务不可用")
    tags = svc.suggest_tags(req.partial, req.limit)
    return SuggestResponse(tags=tags)


@router.post("/interrogate")
async def interrogate(req: InterrogateRequest):
    from api.services.llm_service import LLMService
    svc = LLMService()
    if not svc.is_healthy():
        raise HTTPException(503, "LLM 服务不可用")
    result = svc.interrogate_description(req.description)
    return result


@router.get("/templates")
async def list_templates():
    from api.services.tag_service import TagService
    svc = TagService()
    categories = svc.get_categories()
    return {"categories": categories, "count": len(svc.tags)}


@router.get("/tags/search")
async def search_tags(q: str, category: Optional[str] = None, limit: int = 50):
    from api.services.tag_service import TagService
    svc = TagService()
    results = svc.search(q, category=category, limit=limit)
    return {"results": results, "count": len(results)}


@router.get("/tags/categories")
async def tag_categories():
    from api.services.tag_service import TagService
    svc = TagService()
    cats = svc.get_categories()
    result = []
    for cat in cats:
        tags = svc.get_by_category(cat)
        result.append({"category": cat, "count": len(tags)})
    return result


@router.get("/tags/quality")
async def quality_tags():
    from api.services.tag_service import TagService
    svc = TagService()
    return {"tags": svc.get_quality_tags()}
