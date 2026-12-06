"""测试共用构造工具。"""

from __future__ import annotations

from mmm.catalog import ModelCatalog, ModelManifest, Segment
from mmm.manager import MemoryManager, Policy
from mmm.metrics import Metrics
from mmm.pool import MemoryPool


def seg(sid: str, size: int, order: int) -> Segment:
    return Segment(sid, size, order)


def manifest(model: str, version: str, segments: list[Segment],
             aliases: tuple[str, ...] = ()) -> ModelManifest:
    return ModelManifest(model, version, tuple(segments), aliases)


def make_manager(capacity: int, policy: Policy) -> tuple[
        ModelCatalog, MemoryPool, MemoryManager]:
    catalog = ModelCatalog()
    pool = MemoryPool(capacity)
    manager = MemoryManager(catalog, pool, policy, Metrics())
    return catalog, pool, manager


def deploy(manager: MemoryManager, catalog: ModelCatalog, mf: ModelManifest):
    catalog.register(mf)
    return manager.deploy(mf, tick=0)
