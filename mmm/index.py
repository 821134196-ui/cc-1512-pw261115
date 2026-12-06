"""模型索引（index）：每个模型版本的装载状态机与进度。

状态机：

    ABSENT ──start_load──▶ LOADING ──全部段提交──▶ READY
      ▲                      │                        │
      └──── cancel/evict ────┴──────── cancel/evict ──┘

准入决策直接读这里的状态与进度：
- 只有 READY 且仍有预算容纳临时空间的版本才能放行请求；
- ABSENT 触发装载并把请求排队；
- LOADING 时请求排队，等 READY 后由调度重试。

Entry 还维护 pins（运行中/返回中请求的引用数）：pins > 0 的版本
既不能被驱逐，其装载也不能被取消——这是"旧进程结束前继续引用"的保障。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from .catalog import ModelManifest


class LoadState(enum.Enum):
    ABSENT = "ABSENT"
    LOADING = "LOADING"
    READY = "READY"


@dataclass
class Entry:
    model: str
    version: str
    manifest: ModelManifest
    state: LoadState = LoadState.ABSENT
    loaded_sids: list[str] = field(default_factory=list)
    hold_sids: set[str] = field(default_factory=set)  # 预留仍覆盖的未驻留段
    pins: int = 0
    warmup: bool = False          # 是否由预热触发（用于驱逐优先级）
    last_used_tick: int = -1      # LRU 依据
    queued_requests: list[str] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str]:
        return (self.model, self.version)

    @property
    def total_segments(self) -> int:
        return len(self.manifest.segments)

    @property
    def loaded_count(self) -> int:
        return len(self.loaded_sids)

    @property
    def progress(self) -> float:
        if not self.manifest.segments:
            return 1.0
        return self.loaded_count / self.total_segments

    @property
    def loaded_bytes(self) -> int:
        sizes = {s.sid: s.size for s in self.manifest.segments}
        return sum(sizes[sid] for sid in self.loaded_sids)

    @property
    def remaining_segments(self) -> list:
        done = set(self.loaded_sids)
        return [s for s in self.manifest.segments if s.sid not in done]

    @property
    def is_pinned(self) -> bool:
        return self.pins > 0

    def describe(self) -> str:
        bar = f"{self.loaded_count}/{self.total_segments}"
        flags = []
        if self.warmup:
            flags.append("warm")
        if self.pins:
            flags.append(f"pin={self.pins}")
        if self.queued_requests:
            flags.append(f"queue={len(self.queued_requests)}")
        suffix = (" [" + " ".join(flags) + "]") if flags else ""
        return f"{self.model}@{self.version}={self.state.value}({bar}){suffix}"


class ModelIndex:
    """模型索引：登记版本条目，按 key/别名查询。"""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], Entry] = {}

    def register(self, entry: Entry) -> None:
        if entry.key in self._entries:
            raise KeyError(f"索引条目已存在: {entry.key}")
        self._entries[entry.key] = entry

    def get(self, model: str, version: str) -> Entry:
        return self._entries[(model, version)]

    def find(self, model: str, version: str) -> Entry | None:
        return self._entries.get((model, version))

    def all(self) -> list[Entry]:
        return list(self._entries.values())

    def by_state(self, state: LoadState) -> list[Entry]:
        return [e for e in self._entries.values() if e.state == state]

    def assert_invariants(self) -> None:
        for e in self._entries.values():
            assert e.pins >= 0
            assert len(e.loaded_sids) <= e.total_segments
            if e.state == LoadState.READY:
                assert e.loaded_count == e.total_segments, e.describe()
            if e.state == LoadState.ABSENT:
                assert e.loaded_count == 0 and e.pins == 0, e.describe()
            if e.pins > 0:
                assert e.state != LoadState.ABSENT, e.describe()
