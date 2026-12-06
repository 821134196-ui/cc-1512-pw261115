"""离散事件模拟器。

事件按 (tick, seq) 严格排序执行，保证两种策略跑同一到达序列时
除策略本身外没有任何随机性。每个 tick：先处理全部外部/定时事件，
再调用 manager.step() 推进装载与等待队列。
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass

from .catalog import ModelCatalog, ModelManifest
from .events import Event, EventKind, Request
from .manager import AdmissionDecision, MemoryManager, Policy
from .metrics import Metrics
from .pool import MemoryPool

log = logging.getLogger("mmm")


@dataclass
class RunResult:
    policy: Policy
    metrics: Metrics
    requests: dict[str, Request]
    final_snapshot: dict[str, object]
    ticks: int


class Simulator:
    def __init__(self, capacity: int, policy: Policy) -> None:
        self.catalog = ModelCatalog()
        self.pool = MemoryPool(capacity)
        self.metrics = Metrics()
        self.manager = MemoryManager(
            self.catalog, self.pool, policy, self.metrics
        )
        self.policy = policy
        self._heap: list[tuple[tuple[int, int], Event]] = []
        self._seq = 0
        self._max_tick = 0
        self.manager.schedule = self.schedule

    # ---- 事件投递 -------------------------------------------------------

    def schedule(self, tick: int, kind_or_cb, payload: dict | None = None) -> None:
        if isinstance(kind_or_cb, EventKind):
            kind = kind_or_cb
            data = payload or {}
        else:
            # 内部定时器：kind=TIMER，payload 里放 ("cb", request_id)
            kind = EventKind.TIMER
            data = {"cb": kind_or_cb}
        ev = Event(tick=tick, kind=kind, seq=self._seq, payload=data)
        self._seq += 1
        heapq.heappush(self._heap, (ev.key(), ev))
        self._max_tick = max(self._max_tick, tick)

    def deploy(self, tick: int, manifest: ModelManifest) -> None:
        self.catalog.register(manifest)
        self.schedule(tick, EventKind.DEPLOY, {"manifest": manifest})

    def warmup(self, tick: int, model: str, version: str) -> None:
        self.schedule(tick, EventKind.WARMUP,
                      {"model": model, "version": version})

    def arrive(self, tick: int, req: Request) -> None:
        self.schedule(tick, EventKind.ARRIVE, {"request": req})

    def cancel_load(self, tick: int, model: str, version: str) -> None:
        self.schedule(tick, EventKind.CANCEL_LOAD,
                      {"model": model, "version": version})

    # ---- 主循环 ---------------------------------------------------------

    def run(self, ticks: int) -> RunResult:
        for tick in range(ticks):
            while self._heap and self._heap[0][1].tick == tick:
                _, ev = heapq.heappop(self._heap)
                self._handle(ev, tick)
            self.manager.step(tick)

        # 跑完后再排空已到期但未处理的定时器（防御性，正常不会触发）
        assert not self._heap or self._heap[0][1].tick >= ticks
        self.pool.assert_invariants()
        return RunResult(
            policy=self.policy,
            metrics=self.metrics,
            requests=self.manager.requests,
            final_snapshot=self.pool.snapshot(),
            ticks=ticks,
        )

    def _handle(self, ev: Event, tick: int) -> None:
        m = self.manager
        if ev.kind == EventKind.DEPLOY:
            m.deploy(ev.payload["manifest"], tick)
        elif ev.kind == EventKind.WARMUP:
            m.warmup(ev.payload["model"], ev.payload["version"], tick)
        elif ev.kind == EventKind.ARRIVE:
            req: Request = ev.payload["request"]
            decision = m.arrive(req, tick)
            if decision == AdmissionDecision.ADMITTED:
                m._schedule_request_timers(req, tick)  # noqa: SLF001
        elif ev.kind == EventKind.CANCEL_LOAD:
            m.cancel_load(ev.payload["model"], ev.payload["version"], tick)
        elif ev.kind == EventKind.TIMER:
            cb_name, rid = ev.payload["cb"]
            req = m.requests[rid]
            if cb_name == "run_complete":
                m.on_run_complete(req, tick)
            elif cb_name == "return_complete":
                m.on_return_complete(req, tick)
        else:  # pragma: no cover
            raise AssertionError(f"未知事件: {ev.kind}")
