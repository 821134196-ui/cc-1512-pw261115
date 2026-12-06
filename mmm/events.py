"""事件与请求的数据结构。

模拟器是单线程确定性的：所有事件按 (tick, 序号) 排序执行，
因此管理器内部不需要锁，"并发"通过同一 tick 内的事件顺序表达。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class EventKind(enum.Enum):
    DEPLOY = "DEPLOY"          # 新版本进入目录（可带别名切换）
    WARMUP = "WARMUP"          # 预热：提前装载模型，占用同一预算
    ARRIVE = "ARRIVE"          # 推理请求到达
    CANCEL_LOAD = "CANCEL"     # 取消一次装载（取消的装载应可回收）
    TIMER = "TIMER"            # 模拟器内部回调（装载推进/请求完成）


class RequestState(enum.Enum):
    QUEUED = "QUEUED"          # 已到达，等待模型 READY + 预算
    RUNNING = "RUNNING"        # 已准入，持有临时空间与段 pin
    RETURNING = "RETURNING"    # 计算结束、正在返回结果：仍持有 pin
    DONE = "DONE"              # 正常完成，资源已释放
    REJECTED = "REJECTED"      # 模型未知等硬失败
    CANCELED = "CANCELED"      # 排队期间被显式取消（本场景未使用，留接口）


@dataclass
class Request:
    rid: str
    model: str
    version_or_alias: str
    arrive_tick: int
    temp_bytes: int                    # 推理临时空间（KV cache/激活等）
    run_ticks: int = 2                 # RUNNING 持续 tick 数
    return_ticks: int = 1              # RETURNING 持续 tick 数
    state: RequestState = RequestState.QUEUED
    version: str | None = None         # 准入时解析出的具体版本
    admitted_tick: int | None = None
    done_tick: int | None = None
    checksum: int = 0                  # 准入时快照段 id，完成时校验未被挪用
    note: str = ""

    @property
    def latency(self) -> int | None:
        if self.done_tick is None or self.admitted_tick is None:
            return None
        return self.done_tick - self.arrive_tick


@dataclass
class Event:
    tick: int
    kind: EventKind
    seq: int                           # 同 tick 内的稳定排序键
    payload: dict = field(default_factory=dict)

    def key(self) -> tuple[int, int]:
        return (self.tick, self.seq)


def reserve_tag(model: str, version: str) -> str:
    return f"reserve:entry={model}@{version}"


def temp_tag(rid: str) -> str:
    return f"temp:req={rid}"
