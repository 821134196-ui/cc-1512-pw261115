"""多模型服务内存管理器（离散事件模拟）。

模块划分：
- catalog:  段 / 模型清单目录，段按内容 id 寻址，天然支持版本间共享
- pool:     内存池，负责字节核算、段引用计数、预留与临时空间持有
- index:    模型索引，维护每个 (model, version) 的装载状态机与进度
- manager:  内存管理器，把索引、装载进度、请求准入、驱逐/取消串起来
- events:   事件与请求数据结构
- metrics:  指标采集
- simulator:离散事件模拟器
- scenario: 相同到达序列的场景构造（两种策略共用）
"""

from .catalog import ModelCatalog, ModelManifest, Segment
from .pool import MemoryPool, OutOfMemoryError
from .index import Entry, LoadState, ModelIndex
from .manager import AdmissionDecision, MemoryManager, Policy
from .events import Event, EventKind, Request, RequestState
from .simulator import Simulator
from .metrics import Metrics

__all__ = [
    "ModelCatalog", "ModelManifest", "Segment",
    "MemoryPool", "OutOfMemoryError",
    "Entry", "LoadState", "ModelIndex",
    "AdmissionDecision", "MemoryManager", "Policy",
    "Event", "EventKind", "Request", "RequestState",
    "Simulator", "Metrics",
]
