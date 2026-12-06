"""内存管理器：把模型索引、装载进度与请求准入连起来。

两种装载策略（同一场景分别跑一遍做对照）：

- Policy.RESERVED（预留装载空间）：
  开装前一次性预留整个版本的剩余字节（hold: reserve:entry=...），
  逐段提交后把预留相应缩减。预算不够时：
    1. 先抢占纯预热的装载/预留（它们最低优先）；
    2. 仍不够则等待，绝不驱逐已经 READY 的模型。

- Policy.EVICT（按需挪出空闲模型）：
  不做整包预留，装一段要一段；不够就从**空闲**（pins==0）版本里
  按 LRU 驱逐，预热装载的版本最先被挪走，其次是普通空闲 READY 版本，
  再次是别的空闲 LOADING 装载（直接取消）。

共享受保护：被运行中/返回中请求 pin 住的版本不可取消、不可驱逐；
共享段按引用计数记账，最后一个引用消失才真正回收。
"""

from __future__ import annotations

import enum
import logging

from .catalog import ModelCatalog, ModelManifest
from .events import Request, RequestState, reserve_tag, temp_tag
from .index import Entry, LoadState, ModelIndex
from .metrics import Metrics
from .pool import MemoryPool, OutOfMemoryError

log = logging.getLogger("mmm")


class Policy(enum.Enum):
    RESERVED = "RESERVED"
    EVICT = "EVICT"


class AdmissionDecision(enum.Enum):
    ADMITTED = "ADMITTED"
    QUEUED_LOADING = "QUEUED_LOADING"   # 模型还在装
    QUEUED_BUDGET = "QUEUED_BUDGET"     # 模型 READY，但临时空间抢不到预算
    REJECTED = "REJECTED"               # 模型/版本未知


class MemoryManager:
    def __init__(
        self,
        catalog: ModelCatalog,
        pool: MemoryPool,
        policy: Policy,
        metrics: Metrics,
    ) -> None:
        self.catalog = catalog
        self.pool = pool
        self.policy = policy
        self.metrics = metrics
        self.index = ModelIndex()
        self.requests: dict[str, Request] = {}
        # 等待队列里的请求 id，FIFO；每个 id 至多出现一次
        self.waiting: list[str] = []
        # 由模拟器注入的定时器回调 (tick, callback)
        self.schedule: callable | None = None

    # ------------------------------------------------------------------ #
    # 部署 / 预热
    # ------------------------------------------------------------------ #

    def deploy(self, manifest: ModelManifest, tick: int) -> Entry:
        """新版本进入索引（ABSENT）。目录登记由调用方负责。"""
        entry = Entry(model=manifest.model, version=manifest.version,
                      manifest=manifest)
        self.index.register(entry)
        log.info("t=%d  deploy  %s", tick, entry.describe())
        return entry

    def warmup(self, model: str, version_or_alias: str, tick: int) -> bool:
        """预热：触发一次低优先级装载。返回是否成功开始装载。"""
        version = self.catalog.resolve(model, version_or_alias)
        entry = self.index.get(model, version)
        if entry.state != LoadState.ABSENT:
            return False
        entry.warmup = True
        started = self._start_load(entry, tick)
        if not started:
            log.info("t=%d  warmup  %s 已排队等待预算", tick, entry.describe())
        return started

    # ------------------------------------------------------------------ #
    # 请求到达与准入（与索引状态/进度直接相连）
    # ------------------------------------------------------------------ #

    def arrive(self, req: Request, tick: int) -> AdmissionDecision:
        self.requests[req.rid] = req
        self.metrics.arrivals += 1
        try:
            req.version = self.catalog.resolve(req.model, req.version_or_alias)
        except KeyError:
            req.state = RequestState.REJECTED
            self.metrics.rejected += 1
            log.info("t=%d  arrive  %s -> REJECTED(未知模型)", tick, req.rid)
            return AdmissionDecision.REJECTED

        entry = self.index.find(req.model, req.version)
        if entry is None:
            # 目录里有但尚未部署到本实例
            req.state = RequestState.REJECTED
            self.metrics.rejected += 1
            return AdmissionDecision.REJECTED

        decision = self._try_admit(req, entry, tick)
        if decision == AdmissionDecision.ADMITTED:
            return decision
        # 排队（去重），等待装载完成或预算释放后由 step() 重试
        if req.rid not in self.waiting:
            self.waiting.append(req.rid)
            entry.queued_requests.append(req.rid)
            req.state = RequestState.QUEUED
            self.metrics.queued += 1
        return decision

    def _try_admit(self, req: Request, entry: Entry, tick: int) -> AdmissionDecision:
        if entry.state == LoadState.ABSENT:
            # 索引里没有驻留副本：触发按需装载，请求排队
            self._start_load(entry, tick)
            return AdmissionDecision.QUEUED_LOADING

        if entry.state == LoadState.LOADING:
            # 一旦有真实请求排队，它就不再是可随意牺牲的纯预热装载
            entry.warmup = False
            # 进度未到 100%，不允许部分模型服务请求
            return AdmissionDecision.QUEUED_LOADING

        # READY：尝试从同一预算里分配推理临时空间
        assert entry.state == LoadState.READY, (
            f"只有 READY 条目可进入临时空间分配: {entry.describe()}"
        )
        tag = temp_tag(req.rid)
        try:
            if self.policy == Policy.EVICT:
                # 绝不能为了临时空间把即将服务本请求的模型自己挪走
                self._evict_to_fit_excluding(
                    req.temp_bytes, tick,
                    reason=f"temp:{req.rid}", exclude=entry,
                )
            self.pool.hold(tag, req.temp_bytes)
        except OutOfMemoryError:
            self.metrics.temp_waits += 1
            return AdmissionDecision.QUEUED_BUDGET

        # 准入成功：pin 住版本引用的全部段，记录校验和
        for seg in entry.manifest.segments:
            self.pool.retain_segment(seg.sid)
        entry.pins += 1
        entry.last_used_tick = tick
        req.state = RequestState.RUNNING
        req.admitted_tick = tick
        req.checksum = self._snapshot_checksum(entry)
        self.metrics.admitted += 1
        self.metrics.wait_times.append(tick - req.arrive_tick)
        log.info(
            "t=%d  admit   %s -> %s temp=%d pins=%d",
            tick, req.rid, entry.describe(), req.temp_bytes, entry.pins,
        )
        return AdmissionDecision.ADMITTED

    @staticmethod
    def _snapshot_checksum(entry: Entry) -> int:
        # 把准入时刻看到的段集合/顺序哈希下来，完成时复核
        h = 0
        for seg in entry.manifest.segments:
            h = (h * 1_000_003) ^ hash((seg.sid, seg.size, seg.order))
        return h & 0xFFFFFFFFFFFFFFFF

    # ------------------------------------------------------------------ #
    # 请求生命周期（由模拟器在 TIMER 回调里驱动）
    # ------------------------------------------------------------------ #

    def on_run_complete(self, req: Request, tick: int) -> None:
        """RUNNING -> RETURNING：计算结束开始回包。

        临时空间在此释放（可以被别的请求/预热立刻抢走），
        但段 pin 保留——返回期间旧进程还要继续引用模型段。
        """
        if req.state != RequestState.RUNNING:
            return
        freed = self.pool.release_hold(temp_tag(req.rid))
        req.state = RequestState.RETURNING
        log.info(
            "t=%d  return  %s 释放临时空间 %d，段 pin 保留",
            tick, req.rid, freed,
        )

    def on_return_complete(self, req: Request, tick: int) -> None:
        """RETURNING -> DONE：回包结束，释放段 pin。"""
        if req.state != RequestState.RETURNING:
            return
        entry = self.index.get(req.model, req.version)
        for seg in entry.manifest.segments:
            self.pool.release_segment(seg.sid)
        entry.pins -= 1
        entry.last_used_tick = tick
        req.state = RequestState.DONE
        req.done_tick = tick
        if self._snapshot_checksum(entry) != req.checksum:
            self.metrics.checksum_failures += 1
            raise AssertionError(f"请求 {req.rid} 服务期间段被挪用！")
        self.metrics.completed += 1
        log.info("t=%d  done    %s 释放 pin，pins=%d", tick, req.rid, entry.pins)

    # ------------------------------------------------------------------ #
    # 装载
    # ------------------------------------------------------------------ #

    def _start_load(self, entry: Entry, tick: int) -> bool:
        """把 ABSENT 条目推进到 LOADING；预算不足时保留 ABSENT 等重试。"""
        assert entry.state == LoadState.ABSENT
        if self.policy == Policy.RESERVED:
            need = entry.manifest.total_size
            tag = reserve_tag(entry.model, entry.version)
            if self.pool.free < need:
                if not self._preempt_warmup(tick, need_bytes=need):
                    return False  # 等待：不驱逐 READY 模型
            # 抢占可能腾出了空间，也可能原本就够；统一在此完成预留
            self.pool.hold(tag, need)
            entry.hold_sids = {s.sid for s in entry.manifest.segments}
        else:
            # EVICT：为第一个尚未驻留的段腾位；腾不出就稍后再试。
            # 注意只看未驻留段（共享段可能已被别的版本装好），
            # 且绝不把本条目自己已装的部分当成可驱逐空间。
            first = next(s for s in entry.manifest.segments
                         if not self.pool.segment_resident(s.sid))
            try:
                self._evict_to_fit_excluding(
                    first.size, tick, reason=f"load:{entry.version}",
                    exclude=entry,
                )
            except OutOfMemoryError:
                return False

        entry.state = LoadState.LOADING
        self.metrics.loads_started += 1
        log.info("t=%d  load    %s 开始装载 (%s)", tick, entry.describe(),
                 self.policy.value)
        return True

    def _progress_loads(self, tick: int) -> list[Entry]:
        """每个 LOADING 条目推进一步（提交一个段），返回本 tick 变 READY 的。

        EVICT 策略下段提交必须原子：先预检空间（含可能的驱逐），
        装不下就整步跳过，避免留下"半段已提交、条目却状态不一致"。
        """
        ready_now: list[Entry] = []
        # 快照固化：本 tick 开始时已在 LOADING 的条目才参与推进，
        # 避免同 tick 内新进入 LOADING 的条目被动态循环重复处理
        loading_entries = list(self.index.by_state(LoadState.LOADING))
        for entry in loading_entries:
            if entry.state != LoadState.LOADING:
                continue
            remaining = entry.remaining_segments
            if not remaining:
                continue
            seg = remaining[0]
            resident = self.pool.segment_resident(seg.sid)
            if not resident and self.policy == Policy.EVICT:
                try:
                    self._evict_to_fit_excluding(
                        seg.size, tick,
                        reason=f"load:{entry.version}", exclude=entry,
                    )
                except OutOfMemoryError:
                    # 所有可驱逐者都用尽（其余都被 pin），本 tick 跳过
                    continue
            if not resident:
                if self.policy == Policy.RESERVED:
                    # 预留策略的契约：整包预留必须保证每段都能提交
                    assert self.pool.free >= seg.size, (
                        f"预留失效: {entry.describe()} 段 {seg.sid}"
                    )
                    # 记账：段字节从"预留"挪到"驻留"
                    self.pool.commit_segment(seg.sid, seg.size)
                    if seg.sid in entry.hold_sids:
                        self.pool.adjust_hold(
                            reserve_tag(entry.model, entry.version), -seg.size
                        )
                        entry.hold_sids.discard(seg.sid)
                else:
                    self.pool.commit_segment(seg.sid, seg.size)
            else:
                # 共享段：别的版本已经装过，只加引用，不重复占字节
                self.pool.commit_segment(seg.sid, seg.size)
                if self.policy == Policy.RESERVED and seg.sid in entry.hold_sids:
                    self.pool.adjust_hold(
                        reserve_tag(entry.model, entry.version), -seg.size
                    )
                    entry.hold_sids.discard(seg.sid)
            entry.loaded_sids.append(seg.sid)
            log.info("t=%d  load    %s 提交段 %s(%d) 进度 %.0f%%",
                     tick, entry.describe(), seg.sid, seg.size,
                     100 * entry.progress)

            if entry.loaded_count == entry.total_segments:
                tag = reserve_tag(entry.model, entry.version)
                if self.pool.has_hold(tag):  # 理论上已归零，防御性清理
                    self.pool.release_hold(tag)
                entry.hold_sids.clear()
                entry.state = LoadState.READY
                self.metrics.loads_completed += 1
                ready_now.append(entry)
                log.info("t=%d  ready   %s", tick, entry.describe())
        return ready_now

    # ------------------------------------------------------------------ #
    # 取消装载：回收已装段与预留，但绝不影响 pin 住的版本
    # ------------------------------------------------------------------ #

    def cancel_load(self, model: str, version_or_alias: str, tick: int) -> bool:
        version = self.catalog.resolve(model, version_or_alias)
        entry = self.index.get(model, version)
        if entry.state == LoadState.ABSENT:
            return False
        if entry.is_pinned:
            # 有请求正在跑/正在返回：拒绝取消，保护在途请求
            log.info("t=%d  cancel  %s 被拒绝: pins=%d",
                     tick, entry.describe(), entry.pins)
            return False
        desc = entry.describe()
        self._discard_entry(entry, tick)
        self.metrics.loads_canceled += 1
        log.info("t=%d  cancel  %s 已回收（在途请求不受影响）", tick, desc)
        return True

    def _discard_entry(self, entry: Entry, tick: int) -> None:
        """彻底移除一个条目占用的全部资源（取消或驱逐的公共路径）。"""
        # 1. 释放装载预留
        self.pool.release_hold(reserve_tag(entry.model, entry.version))
        entry.hold_sids.clear()
        # 2. 逐段释放本条目持有的引用（共享段只减计数，最后一个引用才回收）
        for sid in entry.loaded_sids:
            if self.pool.segment_resident(sid):
                self.pool.release_segment(sid)
        # 3. 排队请求移回全局等待队列，稍后重试（可能触发别的版本装载）
        for rid in entry.queued_requests:
            req = self.requests[rid]
            req.state = RequestState.QUEUED
            if rid not in self.waiting:
                self.waiting.append(rid)
        entry.queued_requests.clear()
        entry.loaded_sids.clear()
        entry.state = LoadState.ABSENT
        entry.warmup = False

    # ------------------------------------------------------------------ #
    # RESERVED：预热抢占（最低优先级的预算占用者）
    # ------------------------------------------------------------------ #

    def _preempt_warmup(self, tick: int, need_bytes: int) -> bool:
        """为腾出 need_bytes 取消纯预热条目；成功返回 True。"""
        def freeable() -> int:
            total = self.pool.free
            for e in self.index.all():
                if e.warmup and not e.is_pinned and e.state != LoadState.ABSENT:
                    total += e.loaded_bytes
                    total += self.pool.hold_amount(
                        reserve_tag(e.model, e.version))
            return total

        if freeable() < need_bytes:
            return False
        # 最近最少使用的预热条目先牺牲
        victims = sorted(
            (e for e in self.index.all()
             if e.warmup and not e.is_pinned and e.state != LoadState.ABSENT),
            key=lambda e: (e.last_used_tick, e.model, e.version),
        )
        for victim in victims:
            if self.pool.free >= need_bytes:
                break
            log.info("t=%d  preempt 预热 %s 以服务更高优先级需求",
                     tick, victim.describe())
            self._discard_entry(victim, tick)
            self.metrics.warmup_preemptions += 1
        return self.pool.free >= need_bytes

    # ------------------------------------------------------------------ #
    # EVICT：按需挪出空闲模型
    # ------------------------------------------------------------------ #

    def _evict_to_fit(self, need_bytes: int, tick: int, reason: str) -> None:
        """从空闲条目腾空间直到能容纳 need_bytes，否则抛 OutOfMemoryError。"""
        self._evict_to_fit_excluding(need_bytes, tick, reason, exclude=None)

    def _evict_to_fit_excluding(self, need_bytes: int, tick: int,
                                reason: str, exclude: Entry | None) -> None:
        if self.pool.free >= need_bytes:
            return

        def rank(e: Entry) -> tuple:
            # 预热装载最先挪走；然后 LRU；同 LRU 下 LOADING 先于 READY
            state_order = 0 if e.state == LoadState.LOADING else 1
            return (0 if e.warmup else 1, e.last_used_tick, state_order,
                    e.model, e.version)

        candidates = sorted(
            (e for e in self.index.all()
             if not e.is_pinned
             and e.state != LoadState.ABSENT
             and e is not exclude),
            key=rank,
        )
        for victim in candidates:
            if self.pool.free >= need_bytes:
                break
            was_loading = victim.state == LoadState.LOADING
            log.info(
                "t=%d  evict  %s 为 %s 腾空间（%s）",
                tick, victim.describe(), reason,
                "取消装载" if was_loading else "挪出空闲模型",
            )
            self._discard_entry(victim, tick)
            if was_loading:
                self.metrics.loads_canceled += 1
            else:
                self.metrics.evictions += 1
        # 无论是否发生过驱逐，都必须满足需求；没有可驱逐对象时在这里失败
        if self.pool.free < need_bytes:
            raise OutOfMemoryError(
                f"驱逐后仍不足: 需要 {need_bytes}, 空闲 {self.pool.free}"
            )

    # ------------------------------------------------------------------ #
    # 每 tick 调度：重试等待队列 + 推进装载
    # ------------------------------------------------------------------ #

    def _remove_waiting(self, rid: str) -> None:
        if rid in self.waiting:
            self.waiting.remove(rid)

    def _retry_entry_queue(self, entry: Entry, tick: int) -> None:
        """重试某个条目上排队的请求，准入成功的立即挂上完成定时器。"""
        for rid in list(entry.queued_requests):
            req = self.requests[rid]
            if req.state != RequestState.QUEUED:
                entry.queued_requests.remove(rid)
                self._remove_waiting(rid)
                continue
            if entry.state != LoadState.READY:
                continue  # 装载尚未完成，继续排队等下一轮
            decision = self._try_admit(req, entry, tick)
            if decision == AdmissionDecision.ADMITTED:
                entry.queued_requests.remove(rid)
                self._remove_waiting(rid)
                if self.schedule is not None:
                    self._schedule_request_timers(req, tick)

    def step(self, tick: int) -> None:
        # 1. 先重试等待中的请求（FIFO）。ABSENT 会在这里触发装载。
        idx = 0
        while idx < len(self.waiting):
            rid = self.waiting[idx]
            req = self.requests[rid]
            if req.state != RequestState.QUEUED:
                self.waiting.pop(idx)
                continue
            entry = self.index.find(req.model, req.version)
            if entry is None:
                self.waiting.pop(idx)
                continue
            self.metrics.admission_retries += 1
            decision = self._try_admit(req, entry, tick)
            if decision == AdmissionDecision.ADMITTED:
                self.waiting.pop(idx)
                if rid in entry.queued_requests:
                    entry.queued_requests.remove(rid)
                if self.schedule is not None:
                    self._schedule_request_timers(req, tick)
            else:
                idx += 1

        # 2. ABSENT 的预热条目 / 装载失败条目再试启动
        for entry in self.index.by_state(LoadState.ABSENT):
            if entry.warmup or entry.queued_requests:
                self._start_load(entry, tick)

        # 3. 推进所有 LOADING 条目（每个 tick 一段）
        ready_entries = self._progress_loads(tick)

        # 4. 本 tick 刚 READY 的条目：立刻重试其排队请求
        for entry in ready_entries:
            self._retry_entry_queue(entry, tick)

        # 5. 指标与不变量
        self.metrics.sample(
            tick, self.pool.used, self.pool.resident_bytes, self.pool.held_bytes
        )
        self.pool.assert_invariants()
        self.index.assert_invariants()
        self._assert_refcounts()

    def _schedule_request_timers(self, req: Request, tick: int) -> None:
        assert self.schedule is not None
        self.schedule(tick + req.run_ticks, ("run_complete", req.rid))
        self.schedule(
            tick + req.run_ticks + req.return_ticks, ("return_complete", req.rid)
        )

    def _assert_refcounts(self) -> None:
        """池里每个段的引用计数，必须等于索引中引用它的条目数 + pin 数。"""
        expected: dict[str, int] = {}
        for entry in self.index.all():
            weight = 1 + entry.pins  # 条目自身引用 + 每个在途请求一个引用
            for sid in entry.loaded_sids:
                expected[sid] = expected.get(sid, 0) + weight
        for sid, count in expected.items():
            actual = self.pool.segment_refcount(sid)
            assert actual == count, (
                f"段 {sid} 引用计数不一致: 池={actual} 期望={count}"
            )
