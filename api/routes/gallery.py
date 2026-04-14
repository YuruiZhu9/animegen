"""图片画廊 API 路由"""

import json
import zipfile
import io
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.services.gallery_service import get_gallery_service
from api.models.generation import GalleryFilter as GFilter
from api.core.auth import get_current_api_key

router = APIRouter(prefix="/api/v1/gallery", tags=["gallery"])
router.api_dependencies.append(Depends(get_current_api_key))


class GalleryFilterRequest(BaseModel):
    page: int = 1
    page_size: int = 20
    rating_min: Optional[int] = None
    rating_max: Optional[int] = None
    model_name: Optional[str] = None
    tags: Optional[List[str]] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    query: Optional[str] = None
    is_favorite: Optional[bool] = None


class ImageDetail(BaseModel):
    id: str
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = -1
    sampler: str = ""
    steps: int = 25
    cfg_scale: float = 7.0
    width: int = 1024
    height: int = 1024
    model_name: str = ""
    loras: str = "[]"
    image_path: str = ""
    thumbnail_path: str = ""
    rating: Optional[int] = None
    tags: str = "[]"
    created_at: str = ""
    is_favorite: bool = False
    notes: str = ""
    status: str = "pending"
    favorite: bool = False


class RateRequest(BaseModel):
    rating: int = Field(ge=1, le=5)


class TagsRequest(BaseModel):
    tags: List[str]


class ReuseResponse(BaseModel):
    prompt: str
    negative_prompt: str
    seed: int
    sampler: str
    steps: int
    cfg_scale: float
    width: int
    height: int
    model_name: str
    loras: str


class GalleryListResponse(BaseModel):
    images: List[ImageDetail]
    total: int
    page: int
    page_size: int


class FindSimilarRequest(BaseModel):
    image_path: str = Field(..., description="参考图片路径")
    threshold: float = Field(0.9, ge=0.0, le=1.0, description="相似度阈值")
    limit: int = Field(10, ge=1, le=50, description="返回数量")


class ExportRequest(BaseModel):
    ids: Optional[List[str]] = None
    include_metadata: bool = True
    format: str = "zip"


class StatsResponse(BaseModel):
    total_generations: int = 0
    completed_generations: int = 0
    failed_generations: int = 0
    pending_generations: int = 0
    total_images: int = 0
    total_favorites: int = 0
    average_rating: float = 0.0
    most_used_tags: List[tuple] = []


def _gen_to_detail(gen) -> ImageDetail:
    """将 Generation 模型转换为 ImageDetail"""
    return ImageDetail(
        id=gen.id,
        prompt=gen.prompt,
        negative_prompt=gen.negative_prompt,
        seed=gen.seed,
        sampler=gen.sampler_name,
        steps=gen.steps,
        cfg_scale=gen.cfg_scale,
        width=gen.width,
        height=gen.height,
        model_name=gen.model,
        loras="[]",
        image_path=gen.image_path or "",
        thumbnail_path=gen.thumbnail_path or "",
        rating=gen.rating,
        tags=json.dumps(gen.tags, ensure_ascii=False),
        created_at=gen.created_at,
        is_favorite=gen.favorite,
        notes=gen.notes,
        status=gen.status.value if hasattr(gen.status, 'value') else str(gen.status),
        favorite=gen.favorite,
    )


# ─── 图片列表 ───

@router.get("/images", response_model=GalleryListResponse)
async def list_images(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    rating_min: Optional[int] = Query(None, ge=1, le=5),
    model_name: Optional[str] = None,
    query: Optional[str] = None,
    tags: Optional[str] = Query(None, description="逗号分隔的标签"),
    is_favorite: Optional[bool] = None,
):
    """获取图片列表（支持分页和筛选）"""
    svc = get_gallery_service()

    parsed_tags = [t.strip() for t in tags.split(",")] if tags else None

    gf = GFilter(
        search_query=query,
        tags=parsed_tags,
        rating_min=rating_min,
        model=model_name,
        favorite_only=is_favorite or False,
        offset=(page - 1) * page_size,
        limit=page_size,
    )

    gens = svc.get_all(gf)
    total = len(gens)  # 简化：实际应查总数

    return GalleryListResponse(
        images=[_gen_to_detail(g) for g in gens],
        total=total,
        page=page,
        page_size=page_size,
    )


# ─── 图片详情 ───

@router.get("/images/{image_id}", response_model=ImageDetail)
async def get_image(image_id: str):
    """获取指定图片的详细信息"""
    svc = get_gallery_service()
    gen = svc.get(image_id)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return _gen_to_detail(gen)


# ─── 评分 ───

@router.put("/images/{image_id}/rate")
async def rate_image(image_id: str, req: RateRequest):
    """为图片设置评分（1-5星）"""
    svc = get_gallery_service()
    gen = svc.set_rating(image_id, req.rating)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "rating": gen.rating}


# ─── 收藏 ───

@router.post("/images/{image_id}/favorite")
async def toggle_favorite(image_id: str):
    """切换收藏状态"""
    svc = get_gallery_service()
    gen = svc.toggle_favorite(image_id)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "favorite": gen.favorite}


# ─── 标签 ───

@router.put("/images/{image_id}/tags")
async def update_tags(image_id: str, req: TagsRequest):
    """更新图片标签"""
    svc = get_gallery_service()
    gen = svc.set_tags(image_id, req.tags)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "tags": gen.tags}


@router.post("/images/{image_id}/tags/add")
async def add_tags(image_id: str, req: TagsRequest):
    """添加标签"""
    svc = get_gallery_service()
    gen = svc.add_tags(image_id, req.tags)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "tags": gen.tags}


@router.post("/images/{image_id}/tags/remove")
async def remove_tags(image_id: str, req: TagsRequest):
    """移除标签"""
    svc = get_gallery_service()
    gen = svc.remove_tags(image_id, req.tags)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "tags": gen.tags}


# ─── 复用参数 ───

@router.post("/images/{image_id}/reuse", response_model=ReuseResponse)
async def reuse_params(image_id: str):
    """获取图片的生成参数，用于重新生成"""
    svc = get_gallery_service()
    gen = svc.get(image_id)
    if not gen:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return ReuseResponse(
        prompt=gen.prompt,
        negative_prompt=gen.negative_prompt,
        seed=gen.seed,
        sampler=gen.sampler_name,
        steps=gen.steps,
        cfg_scale=gen.cfg_scale,
        width=gen.width,
        height=gen.height,
        model_name=gen.model,
        loras="[]",
    )


# ─── 搜索 ───

@router.post("/search", response_model=GalleryListResponse)
async def search_images(filter: GalleryFilterRequest):
    """高级搜索（支持多条件筛选）"""
    svc = get_gallery_service()

    gf = GFilter(
        search_query=filter.query,
        tags=filter.tags,
        rating_min=filter.rating_min,
        rating_max=filter.rating_max,
        favorite_only=filter.is_favorite or False,
        date_from=filter.date_from,
        date_to=filter.date_to,
        model=filter.model_name,
        offset=(filter.page - 1) * filter.page_size,
        limit=filter.page_size,
    )

    gens = svc.get_all(gf)
    return GalleryListResponse(
        images=[_gen_to_detail(g) for g in gens],
        total=len(gens),
        page=filter.page,
        page_size=filter.page_size,
    )


# ─── 收藏列表 ───

@router.get("/favorites", response_model=GalleryListResponse)
async def list_favorites(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    """获取收藏图片列表"""
    svc = get_gallery_service()
    gens = svc.get_favorites(limit=page_size)
    return GalleryListResponse(
        images=[_gen_to_detail(g) for g in gens],
        total=len(gens),
        page=page,
        page_size=page_size,
    )


# ─── 标签浏览 ───

@router.get("/tags/popular")
async def popular_tags(limit: int = Query(20, ge=1, le=100)):
    """获取热门标签列表"""
    svc = get_gallery_service()
    stats = svc.get_stats()
    return {"tags": stats.most_used_tags[:limit]}


# ─── 统计 ───

@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """获取画廊统计信息"""
    svc = get_gallery_service()
    stats = svc.get_stats()
    return StatsResponse(
        total_generations=stats.total_generations,
        completed_generations=stats.completed_generations,
        failed_generations=stats.failed_generations,
        pending_generations=stats.pending_generations,
        total_images=stats.total_images,
        total_favorites=stats.total_favorites,
        average_rating=stats.average_rating,
        most_used_tags=stats.most_used_tags,
    )


# ─── 删除 ───

@router.delete("/images/{image_id}")
async def delete_image(image_id: str, delete_files: bool = Query(False)):
    """删除图片记录（可选删除图片文件）"""
    svc = get_gallery_service()
    ok = svc.delete(image_id, delete_files=delete_files)
    if not ok:
        raise HTTPException(404, f"图片未找到: {image_id}")
    return {"status": "ok", "deleted": image_id}


# ─── 相似图片查找 ───

@router.post("/images/find-similar")
async def find_similar_image(req: FindSimilarRequest):
    """查找与指定图片相似的已存图片"""
    svc = get_gallery_service()
    results = svc.find_similar(
        image_path=req.image_path,
        threshold=req.threshold,
        limit=req.limit,
    )
    return {
        "results": [
            {"generation": g.to_dict(), "similarity": float(score)}
            for g, score in results
        ]
    }


# ─── 相似图片去重 ───

@router.post("/images/remove-duplicates")
async def remove_duplicate_images(
    threshold: float = Query(0.9, ge=0.0, le=1.0, description="相似度阈值"),
):
    """删除相似度超过阈值的重复图片（保留最高评分）"""
    svc = get_gallery_service()
    count = svc.remove_duplicates(threshold=threshold)
    return {"removed": count}


# ─── 按标签查询 ───

@router.get("/tags/{tag}", response_model=GalleryListResponse)
async def get_images_by_tag(
    tag: str,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """按标签获取作品列表"""
    svc = get_gallery_service()
    gens = svc.get_by_tag(tag=tag, limit=limit)
    total = len(gens)
    return GalleryListResponse(
        images=[g.to_dict() for g in gens[offset : offset + limit]],
        total=total,
        page=offset // limit + 1,
        page_size=limit,
    )


# ─── 导出 ───

@router.post("/export")
async def export_images(req: ExportRequest):
    """导出图片（支持 JSON/CSV 格式）"""
    svc = get_gallery_service()

    if req.format == "json":
        data = svc.export_json()
        return {"format": "json", "data": data}

    elif req.format == "csv":
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8-sig") as f:
            path = f.name
        svc.export_csv(path)
        return {"format": "csv", "path": path}

    elif req.format == "zip":
        gens = svc.get_all()
        if req.ids:
            gens = [g for g in gens if g.id in req.ids]

        # 构建 zip
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for g in gens:
                if g.image_path and Path(g.image_path).exists():
                    zf.write(g.image_path, Path(g.image_path).name)
                    if req.include_metadata:
                        meta = json.dumps(g.to_dict(), ensure_ascii=False)
                        zf.writestr(f"{g.id}/metadata.json", meta)

        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=gallery.zip"},
        )

    raise HTTPException(400, f"不支持的格式: {req.format}")
