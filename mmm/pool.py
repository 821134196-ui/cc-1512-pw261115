"""内存池（pool）：统一核算物理预算。

预算只区分两类占用，但它们**抢同一块预算**：

1. 已驻留段（resident segments）：按内容 id 去重，带引用计数，
   被多个版本/多个运行中请求共享。
2. 持有量（holds）：带标签的预留字节，包括
   - 装载预留（reserve:entry=...）：RESERVED 策略在开装前一次预留整包；
   - 推理临时空间（temp:req=...）：请求准入时分配、跑完即释放；
   - 预热预留与装载预留走同一通道，因此预热和推理天然互抢。

不变量（每次变更后 assert_invariants 校验）：
    sum(段大小) + sum(持有量) <= capacity
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


class OutOfMemoryError(RuntimeError):
    """预算不足以满足本次分配/预留。"""


@dataclass(frozen=True)
class _Resident:
    size: int
    refcount: int


class MemoryPool:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("内存池容量必须为正")
        self.capacity = capacity
        self._segments: dict[str, _Resident] = {}
        self._holds: dict[str, int] = {}

    # ---- 基础核算 -------------------------------------------------------

    @property
    def used(self) -> int:
        return self.resident_bytes + self.held_bytes

    @property
    def free(self) -> int:
        return self.capacity - self.used

    @property
    def resident_bytes(self) -> int:
        return sum(r.size for r in self._segments.values())

    @property
    def held_bytes(self) -> int:
        return sum(self._holds.values())

    # ---- 段生命周期 -----------------------------------------------------

    def segment_resident(self, sid: str) -> bool:
        return sid in self._segments

    def segment_refcount(self, sid: str) -> int:
        r = self._segments.get(sid)
        return 0 if r is None else r.refcount

    def commit_segment(self, sid: str, size: int) -> bool:
        """装入一个段。

        已驻留（可能来自共享版本或先前未完成的装载）则只加引用计数、
        不重复占字节；否则需要 free >= size。返回是否为新驻留。
        """
        existing = self._segments.get(sid)
        if existing is not None:
            if existing.size != size:
                raise ValueError(
                    f"段 {sid} 大小冲突: 已驻留 {existing.size} != 申请 {size}"
                )
            self._segments[sid] = _Resident(size, existing.refcount + 1)
            return False
        if self.free < size:
            raise OutOfMemoryError(
                f"无法装入段 {sid}: 需要 {size}, 空闲 {self.free}"
            )
        self._segments[sid] = _Resident(size, 1)
        return True

    def retain_segment(self, sid: str) -> None:
        """对已驻留段增加一个引用（如版本 pin 一个共享段）。"""
        r = self._segments[sid]
        self._segments[sid] = _Resident(r.size, r.refcount + 1)

    def release_segment(self, sid: str) -> None:
        """释放一个引用；引用计数归零则段被真正回收。"""
        r = self._segments[sid]
        if r.refcount <= 1:
            del self._segments[sid]
        else:
            self._segments[sid] = _Resident(r.size, r.refcount - 1)

    # ---- 持有量（预留 / 临时空间） --------------------------------------

    def hold(self, tag: str, amount: int) -> None:
        if amount < 0:
            raise ValueError("持有量不能为负")
        if amount == 0:
            return
        if tag in self._holds:
            raise KeyError(f"持有标签已存在: {tag}")
        if self.free < amount:
            raise OutOfMemoryError(
                f"持有失败 {tag}: 需要 {amount}, 空闲 {self.free}"
            )
        self._holds[tag] = amount

    def adjust_hold(self, tag: str, delta: int) -> None:
        """调整持有量（装载逐段提交后，把预留相应缩减）。"""
        if tag not in self._holds:
            raise KeyError(f"持有标签不存在: {tag}")
        new_amount = self._holds[tag] + delta
        if new_amount < 0:
            raise ValueError(f"持有量调整后为负: {tag} -> {new_amount}")
        if delta > 0 and self.free < delta:
            raise OutOfMemoryError(
                f"扩持失败 {tag}: 需要 {delta}, 空闲 {self.free}"
            )
        if new_amount == 0:
            del self._holds[tag]
        else:
            self._holds[tag] = new_amount

    def release_hold(self, tag: str) -> int:
        """彻底释放一个持有标签，返回释放的字节数。"""
        return self._holds.pop(tag, 0)

    def has_hold(self, tag: str) -> bool:
        return tag in self._holds

    def hold_amount(self, tag: str) -> int:
        return self._holds.get(tag, 0)

    def holds_by_prefix(self, prefix: str) -> dict[str, int]:
        return {t: a for t, a in self._holds.items() if t.startswith(prefix)}

    # ---- 调试/校验 ------------------------------------------------------

    def assert_invariants(self) -> None:
        assert all(r.refcount > 0 for r in self._segments.values())
        assert all(a > 0 for a in self._holds.values())
        assert self.used <= self.capacity, (
            f"超预算: 已用 {self.used} > 容量 {self.capacity}"
        )

    def snapshot(self) -> dict[str, object]:
        return {
            "capacity": self.capacity,
            "used": self.used,
            "free": self.free,
            "resident_bytes": self.resident_bytes,
            "held_bytes": self.held_bytes,
            "segments": {
                sid: {"size": r.size, "refcount": r.refcount}
                for sid, r in sorted(self._segments.items())
            },
            "holds": dict(sorted(self._holds.items())),
        }

    def describe(self) -> str:
        """人类可读的占用描述，供日志使用。"""
        seg = defaultdict(list)
        for sid, r in sorted(self._segments.items()):
            seg[r.refcount].append(f"{sid}({r.size})")
        parts = [
            f"{gid}x{rc}: " + ",".join(names)
            for rc, names in sorted(seg.items(), reverse=True)
            for gid in [f"rc{rc}"]
        ]
        hold_txt = ", ".join(f"{t}={a}" for t, a in sorted(self._holds.items()))
        return (
            f"pool[{self.used}/{self.capacity} "
            f"resident={self.resident_bytes} held={self.held_bytes} "
            f"free={self.free}]"
            + (f" | segs: {'; '.join(parts)}" if parts else "")
            + (f" | holds: {hold_txt}" if hold_txt else "")
        )
