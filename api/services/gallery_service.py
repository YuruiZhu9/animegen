#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
画廊服务 - Generation CRUD 实现

提供图片生成记录的增删改查、评分、标签、搜索、导出等功能
"""

import json
import os
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any
from collections import Counter
import uuid

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from api.models.generation import (
    Generation,
    GenerationStatus,
    GalleryFilter,
    GalleryStats,
    GenerationParameters
)


class GalleryService:
    """画廊服务"""

    def __init__(self, gallery_path: Optional[str] = None):
        """
        初始化画廊服务

        Args:
            gallery_path: 画廊数据目录路径
        """
        if gallery_path is None:
            project_root = Path(__file__).parent.parent.parent
            gallery_path = project_root / "data" / "gallery"

        self.gallery_path = Path(gallery_path)
        self.database_path = self.gallery_path / "database.json"
        self.images_path = self.gallery_path / "images"
        self.thumbnails_path = self.gallery_path / "thumbnails"

        # 确保目录存在
        self.gallery_path.mkdir(parents=True, exist_ok=True)
        self.images_path.mkdir(exist_ok=True)
        self.thumbnails_path.mkdir(exist_ok=True)

        self._generations: Dict[str, Generation] = {}
        self._load_database()

    def _load_database(self) -> None:
        """从文件加载数据库"""
        if self.database_path.exists():
            try:
                with open(self.database_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for gen_data in data.get('generations', []):
                        gen = Generation.from_dict(gen_data)
                        self._generations[gen.id] = gen
            except Exception as e:
                print(f"加载数据库失败: {e}")
                self._generations = {}

    def _save_database(self) -> None:
        """保存数据库到文件"""
        data = {
            'version': '1.0',
            'updated_at': datetime.now().isoformat(),
            'generations': [gen.to_dict() for gen in self._generations.values()]
        }

        # 原子写入
        temp_path = self.database_path.with_suffix('.tmp')
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        temp_path.replace(self.database_path)

    # ==================== CRUD 操作 ====================

    def create(self, parameters: GenerationParameters) -> Generation:
        """
        创建新的生成记录

        Args:
            parameters: 生成参数

        Returns:
            新创建的 Generation 对象
        """
        gen_id = str(uuid.uuid4())

        generation = Generation(
            id=gen_id,
            prompt=parameters.prompt,
            negative_prompt=parameters.negative_prompt,
            width=parameters.width,
            height=parameters.height,
            steps=parameters.steps,
            cfg_scale=parameters.cfg_scale,
            seed=parameters.seed,
            sampler_name=parameters.sampler_name,
            model=parameters.model
        )

        self._generations[gen_id] = generation
        self._save_database()

        return generation

    def get(self, gen_id: str) -> Optional[Generation]:
        """
        获取指定 ID 的生成记录

        Args:
            gen_id: 生成记录 ID

        Returns:
            Generation 对象，不存在返回 None
        """
        return self._generations.get(gen_id)

    def get_all(self, filter_params: Optional[GalleryFilter] = None) -> List[Generation]:
        """
        获取所有生成记录（支持筛选）

        Args:
            filter_params: 筛选条件

        Returns:
            Generation 列表
        """
        generations = list(self._generations.values())

        if filter_params is None:
            filter_params = GalleryFilter()

        # 应用筛选条件
        if filter_params.search_query:
            query = filter_params.search_query.lower()
            generations = [
                g for g in generations
                if query in g.prompt.lower() or
                   query in g.negative_prompt.lower() or
                   any(query in tag.lower() for tag in g.tags)
            ]

        if filter_params.tags:
            generations = [
                g for g in generations
                if any(tag in g.tags for tag in filter_params.tags)
            ]

        if filter_params.rating_min is not None:
            generations = [g for g in generations if g.rating and g.rating >= filter_params.rating_min]

        if filter_params.rating_max is not None:
            generations = [g for g in generations if g.rating and g.rating <= filter_params.rating_max]

        if filter_params.favorite_only:
            generations = [g for g in generations if g.favorite]

        if filter_params.status:
            generations = [g for g in generations if g.status == filter_params.status]

        if filter_params.model:
            generations = [g for g in generations if g.model == filter_params.model]

        if filter_params.date_from:
            generations = [g for g in generations if g.created_at >= filter_params.date_from]

        if filter_params.date_to:
            generations = [g for g in generations if g.created_at <= filter_params.date_to]

        # 排序
        reverse = filter_params.sort_order == "desc"
        if filter_params.sort_by == "created_at":
            generations.sort(key=lambda g: g.created_at, reverse=reverse)
        elif filter_params.sort_by == "rating":
            generations.sort(key=lambda g: g.rating or 0, reverse=reverse)
        elif filter_params.sort_by == "updated_at":
            generations.sort(key=lambda g: g.updated_at, reverse=reverse)

        # 分页
        start = filter_params.offset
        end = start + filter_params.limit
        return generations[start:end]

    def update(self, gen_id: str, **kwargs) -> Optional[Generation]:
        """
        更新生成记录

        Args:
            gen_id: 生成记录 ID
            **kwargs: 要更新的字段

        Returns:
            更新后的 Generation 对象，不存在返回 None
        """
        generation = self._generations.get(gen_id)
        if not generation:
            return None

        for key, value in kwargs.items():
            if hasattr(generation, key):
                setattr(generation, key, value)

        generation.updated_at = datetime.now().isoformat()
        self._save_database()

        return generation

    def delete(self, gen_id: str, delete_files: bool = False) -> bool:
        """
        删除生成记录

        Args:
            gen_id: 生成记录 ID
            delete_files: 是否同时删除图片文件

        Returns:
            删除成功返回 True，否则返回 False
        """
        generation = self._generations.get(gen_id)
        if not generation:
            return False

        # 删除文件
        if delete_files:
            if generation.image_path:
                image_file = Path(generation.image_path)
                if image_file.exists():
                    image_file.unlink()

            if generation.thumbnail_path:
                thumbnail_file = Path(generation.thumbnail_path)
                if thumbnail_file.exists():
                    thumbnail_file.unlink()

        # 删除记录
        del self._generations[gen_id]
        self._save_database()

        return True

    # ==================== 图片操作 ====================

    def attach_image(self, gen_id: str, image_path: str, create_thumbnail: bool = True) -> Optional[Generation]:
        """
        附加图片到生成记录

        Args:
            gen_id: 生成记录 ID
            image_path: 图片文件路径
            create_thumbnail: 是否创建缩略图

        Returns:
            更新后的 Generation 对象，失败返回 None
        """
        generation = self._generations.get(gen_id)
        if not generation:
            return None

        source_path = Path(image_path)
        if not source_path.exists():
            return None

        # 生成目标文件名
        file_ext = source_path.suffix
        dest_filename = f"{generation.id}{file_ext}"
        dest_path = self.images_path / dest_filename

        # 复制图片到画廊目录
        shutil.copy2(source_path, dest_path)
        generation.image_path = str(dest_path)

        # 写入元数据到图片
        self._write_metadata_to_image(generation)

        # 创建缩略图
        if create_thumbnail:
            self._create_thumbnail(generation)

        # 更新状态为完成
        generation.update_status(GenerationStatus.COMPLETED)
        self._save_database()

        return generation

    def _create_thumbnail(self, generation: Generation, size: tuple = (256, 256)) -> str:
        """
        创建缩略图

        Args:
            generation: 生成记录
            size: 缩略图尺寸

        Returns:
            缩略图路径
        """
        if not generation.image_path:
            return ""

        source_path = Path(generation.image_path)
        thumbnail_filename = f"{generation.id}_thumb.jpg"
        thumbnail_path = self.thumbnails_path / thumbnail_filename

        try:
            with Image.open(source_path) as img:
                img.thumbnail(size, Image.Resampling.LANCZOS)
                img.save(thumbnail_path, "JPEG", quality=85)

            generation.thumbnail_path = str(thumbnail_path)
            return str(thumbnail_path)
        except Exception as e:
            print(f"创建缩略图失败: {e}")
            return ""

    def _write_metadata_to_image(self, generation: Generation) -> bool:
        """
        将生成参数写入图片元数据

        Args:
            generation: 生成记录

        Returns:
            成功返回 True
        """
        if not generation.image_path:
            return False

        try:
            image_path = Path(generation.image_path)

            # PNG 格式使用 tEXt chunks
            if image_path.suffix.lower() == '.png':
                # 读取原图
                with Image.open(image_path) as img:
                    metadata = PngInfo()

                    # 写入参数
                    metadata.add_text("Prompt", generation.prompt)
                    metadata.add_text("Negative Prompt", generation.negative_prompt)
                    metadata.add_text("Width", str(generation.width))
                    metadata.add_text("Height", str(generation.height))
                    metadata.add_text("Steps", str(generation.steps))
                    metadata.add_text("CFG Scale", str(generation.cfg_scale))
                    metadata.add_text("Seed", str(generation.seed))
                    metadata.add_text("Sampler", generation.sampler_name)
                    metadata.add_text("Model", generation.model)
                    metadata.add_text("Generation ID", generation.id)

                    # 保存
                    img.save(image_path, pnginfo=metadata)

            # JPEG 格式使用 EXIF
            elif image_path.suffix.lower() in ['.jpg', '.jpeg']:
                from PIL.Image import Exif
                exif = Exif()
                # 这里简化处理，实际可以使用 piexif 库写入完整 EXIF
                exif_data = {
                    'Prompt': generation.prompt,
                    'Negative Prompt': generation.negative_prompt,
                    'Width': str(generation.width),
                    'Height': str(generation.height),
                    'Steps': str(generation.steps),
                    'CFG Scale': str(generation.cfg_scale),
                    'Seed': str(generation.seed),
                    'Sampler': generation.sampler_name,
                    'Model': generation.model,
                    'Generation ID': generation.id,
                }

                # 保存为 comment
                with Image.open(image_path) as img:
                    comment = json.dumps(exif_data, ensure_ascii=False)
                    img.save(image_path, exif=exif, comment=comment.encode('utf-8'))

            return True

        except Exception as e:
            print(f"写入图片元数据失败: {e}")
            return False

    # ==================== 评分和收藏 ====================

    def set_rating(self, gen_id: str, rating: int) -> Optional[Generation]:
        """
        设置评分

        Args:
            gen_id: 生成记录 ID
            rating: 评分 (1-5)

        Returns:
            更新后的 Generation 对象
        """
        if not 1 <= rating <= 5:
            raise ValueError("评分必须在 1-5 之间")

        return self.update(gen_id, rating=rating)

    def toggle_favorite(self, gen_id: str) -> Optional[Generation]:
        """
        切换收藏状态

        Args:
            gen_id: 生成记录 ID

        Returns:
            更新后的 Generation 对象
        """
        generation = self.get(gen_id)
        if not generation:
            return None

        return self.update(gen_id, favorite=not generation.favorite)

    # ==================== 标签管理 ====================

    def add_tags(self, gen_id: str, tags: List[str]) -> Optional[Generation]:
        """
        添加标签

        Args:
            gen_id: 生成记录 ID
            tags: 标签列表

        Returns:
            更新后的 Generation 对象
        """
        generation = self.get(gen_id)
        if not generation:
            return None

        current_tags = set(generation.tags)
        current_tags.update(tags)

        return self.update(gen_id, tags=list(current_tags))

    def remove_tags(self, gen_id: str, tags: List[str]) -> Optional[Generation]:
        """
        移除标签

        Args:
            gen_id: 生成记录 ID
            tags: 要移除的标签列表

        Returns:
            更新后的 Generation 对象
        """
        generation = self.get(gen_id)
        if not generation:
            return None

        current_tags = set(generation.tags)
        for tag in tags:
            current_tags.discard(tag)

        return self.update(gen_id, tags=list(current_tags))

    def set_tags(self, gen_id: str, tags: List[str]) -> Optional[Generation]:
        """
        设置标签（替换）

        Args:
            gen_id: 生成记录 ID
            tags: 新的标签列表

        Returns:
            更新后的 Generation 对象
        """
        return self.update(gen_id, tags=tags)

    # ==================== 搜索和筛选 ====================

    def search(self, query: str, limit: int = 50) -> List[Generation]:
        """
        搜索生成记录

        Args:
            query: 搜索关键词
            limit: 结果数量限制

        Returns:
            匹配的 Generation 列表
        """
        filter_params = GalleryFilter(search_query=query, limit=limit)
        return self.get_all(filter_params)

    def get_favorites(self, limit: int = 50) -> List[Generation]:
        """
        获取收藏列表

        Args:
            limit: 结果数量限制

        Returns:
            收藏的 Generation 列表
        """
        filter_params = GalleryFilter(favorite_only=True, limit=limit)
        return self.get_all(filter_params)

    def get_by_rating(self, min_rating: int = 4, limit: int = 50) -> List[Generation]:
        """
        获取高评分作品

        Args:
            min_rating: 最低评分
            limit: 结果数量限制

        Returns:
            高评分的 Generation 列表
        """
        filter_params = GalleryFilter(rating_min=min_rating, limit=limit, sort_by="rating", sort_order="desc")
        return self.get_all(filter_params)

    # ==================== 图片相似度去重 ====================

    def find_similar(
        self,
        image_path: str,
        threshold: float = 0.9,
        limit: int = 10,
    ) -> List[tuple]:
        """
        查找与指定图片相似的已存图片

        Args:
            image_path: 参考图片路径
            threshold: 相似度阈值 (0.0-1.0)，默认 0.9
            limit: 返回数量

        Returns:
            [(Generation, similarity_score), ...] 按相似度降序
        """
        try:
            import imagehash
            from PIL import Image
        except ImportError:
            return []

        ref_path = Path(image_path)
        if not ref_path.exists():
            return []

        try:
            ref_hash = imagehash.average_hash(Image.open(ref_path))
        except Exception:
            return []

        results = []
        for gen in self._generations.values():
            if not gen.image_path:
                continue

            gen_path = Path(gen.image_path)
            if not gen_path.exists():
                continue

            try:
                gen_hash = imagehash.average_hash(Image.open(gen_path))
                similarity = 1 - (ref_hash - gen_hash) / 64.0  # average_hash 最大距离为64
                if similarity >= threshold:
                    results.append((gen, similarity))
            except Exception:
                continue

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    def remove_duplicates(self, threshold: float = 0.9) -> int:
        """
        删除相似度超过阈值的重复图片（保留最高评分）

        Args:
            threshold: 相似度阈值 (0.0-1.0)

        Returns:
            删除的图片数量
        """
        to_remove: set = set()
        gens = sorted(
            [g for g in self._generations.values() if g.image_path],
            key=lambda g: g.rating or 0,
            reverse=True,
        )

        hashes_seen: dict = {}
        for gen in gens:
            if not gen.image_path:
                continue
            try:
                import imagehash
                from PIL import Image
                h = imagehash.average_hash(Image.open(gen.image_path))
                # 检查是否与已保留的图高度相似
                for seen_hash, seen_id in hashes_seen.items():
                    if 1 - (h - seen_hash) / 64.0 >= threshold:
                        to_remove.add(gen.id)
                        break
                else:
                    hashes_seen[h] = gen.id
            except Exception:
                continue

        for gid in to_remove:
            self.delete(gid, delete_files=True)

        return len(to_remove)

    def get_by_tag(self, tag: str, limit: int = 50) -> List[Generation]:
        """
        按标签获取作品

        Args:
            tag: 标签
            limit: 结果数量限制

        Returns:
            包含该标签的 Generation 列表
        """
        filter_params = GalleryFilter(tags=[tag], limit=limit)
        return self.get_all(filter_params)

    # ==================== 统计 ====================

    def get_stats(self) -> GalleryStats:
        """
        获取画廊统计信息

        Returns:
            GalleryStats 对象
        """
        generations = list(self._generations.values())

        stats = GalleryStats()
        stats.total_generations = len(generations)

        # 状态统计
        status_counter = Counter(g.status for g in generations)
        stats.completed_generations = status_counter.get(GenerationStatus.COMPLETED, 0)
        stats.failed_generations = status_counter.get(GenerationStatus.FAILED, 0)
        stats.pending_generations = status_counter.get(GenerationStatus.PENDING, 0)

        # 图片和收藏统计
        stats.total_images = sum(1 for g in generations if g.image_path)
        stats.total_favorites = sum(1 for g in generations if g.favorite)

        # 评分统计
        rated = [g.rating for g in generations if g.rating is not None]
        if rated:
            stats.average_rating = sum(rated) / len(rated)

        # 标签统计
        all_tags = []
        for g in generations:
            all_tags.extend(g.tags)
        tag_counter = Counter(all_tags)
        stats.most_used_tags = tag_counter.most_common(20)

        return stats

    # ==================== 导出 ====================

    def export_json(self, output_path: Optional[str] = None) -> str:
        """
        导出为 JSON 格式

        Args:
            output_path: 输出文件路径，None 则返回数据字符串

        Returns:
            导出的文件路径或 JSON 字符串
        """
        data = {
            'version': '1.0',
            'exported_at': datetime.now().isoformat(),
            'stats': self.get_stats().to_dict(),
            'generations': [gen.to_dict() for gen in self._generations.values()]
        }

        json_str = json.dumps(data, ensure_ascii=False, indent=2)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(json_str)
            return str(output_path)

        return json_str

    def export_csv(self, output_path: str) -> str:
        """
        导出为 CSV 格式

        Args:
            output_path: 输出文件路径

        Returns:
            导出的文件路径
        """
        import csv

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)

            # 写入表头
            writer.writerow([
                'ID', '状态', '创建时间', '模型', '提示词', '负向提示词',
                '尺寸', '步数', 'CFG', '种子', '采样器', '评分', '收藏',
                '标签', '备注', '图片路径'
            ])

            # 写入数据
            for gen in self._generations.values():
                writer.writerow([
                    gen.id,
                    gen.status.value,
                    gen.created_at,
                    gen.model,
                    gen.prompt,
                    gen.negative_prompt,
                    f"{gen.width}x{gen.height}",
                    gen.steps,
                    gen.cfg_scale,
                    gen.seed,
                    gen.sampler_name,
                    gen.rating or '',
                    '是' if gen.favorite else '否',
                    ', '.join(gen.tags),
                    gen.notes,
                    gen.image_path or ''
                ])

        return str(output_path)


# 创建单例实例
_gallery_service_instance: Optional[GalleryService] = None


def get_gallery_service() -> GalleryService:
    """获取画廊服务单例"""
    global _gallery_service_instance
    if _gallery_service_instance is None:
        _gallery_service_instance = GalleryService()
    return _gallery_service_instance
