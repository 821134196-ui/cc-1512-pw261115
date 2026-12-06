"""管理器行为：准入联动、共享段、取消回收、pin 保护、两策略分化。"""

import unittest

from mmm.events import Request, RequestState, reserve_tag, temp_tag
from mmm.index import LoadState
from mmm.manager import AdmissionDecision, Policy
from tests.helpers import deploy, make_manager, manifest, seg


def req(rid: str, model: str, ver: str, temp: int,
        run: int = 2, ret: int = 1) -> Request:
    return Request(rid, model, ver, arrive_tick=0, temp_bytes=temp,
                   run_ticks=run, return_ticks=ret)


class TwoModelFixture:
    """a@v1=[x(20),y(20)], b@v1=[x(20),z(30)]，容量 100。"""

    def __init__(self, policy: Policy, capacity: int = 100):
        self.catalog, self.pool, self.mgr = make_manager(capacity, policy)
        self.ma = manifest("a", "v1", [seg("x", 20, 0), seg("y", 20, 1)],
                           aliases=("cur",))
        self.mb = manifest("b", "v1", [seg("x", 20, 0), seg("z", 30, 1)])
        self.ea = deploy(self.mgr, self.catalog, self.ma)
        self.eb = deploy(self.mgr, self.catalog, self.mb)


class TestAdmissionLinkedToIndex(unittest.TestCase):
    def test_absent_triggers_load_and_queues(self):
        fx = TwoModelFixture(Policy.RESERVED)
        r = req("r1", "a", "v1", 10)
        d = fx.mgr.arrive(r, tick=0)
        self.assertEqual(d, AdmissionDecision.QUEUED_LOADING)
        self.assertEqual(fx.ea.state, LoadState.LOADING)  # 索引推进
        self.assertIn("r1", fx.mgr.waiting)

    def test_partial_load_never_admits(self):
        for policy in Policy:
            with self.subTest(policy=policy):
                fx = TwoModelFixture(policy)
                fx.mgr.arrive(req("r1", "a", "v1", 10), tick=0)
                fx.mgr.step(0)  # 只装一段
                self.assertEqual(fx.ea.loaded_count, 1)
                r2 = req("r2", "a", "v1", 10)
                d = fx.mgr.arrive(r2, tick=1)
                self.assertEqual(d, AdmissionDecision.QUEUED_LOADING)
                self.assertEqual(r2.state, RequestState.QUEUED)

    def test_ready_but_no_budget_queues_in_reserved(self):
        # 容量 60：a 占满 40，只剩 20；请求要 30 临时空间 -> 排队等预算
        fx = TwoModelFixture(Policy.RESERVED, capacity=60)
        fx.mgr.warmup("a", "v1", tick=0)
        for t in range(4):
            fx.mgr.step(t)
        self.assertEqual(fx.ea.state, LoadState.READY)
        r = req("r1", "a", "v1", 30)
        d = fx.mgr.arrive(r, tick=5)
        self.assertEqual(d, AdmissionDecision.QUEUED_BUDGET)
        self.assertEqual(fx.mgr.metrics.temp_waits, 1)

    def test_unknown_model_rejected(self):
        fx = TwoModelFixture(Policy.RESERVED)
        r = req("r1", "ghost", "v1", 10)
        d = fx.mgr.arrive(r, tick=0)
        self.assertEqual(d, AdmissionDecision.REJECTED)
        self.assertEqual(r.state, RequestState.REJECTED)


class TestSharedSegments(unittest.TestCase):
    def test_shared_sid_single_residency(self):
        for policy in Policy:
            with self.subTest(policy=policy):
                fx = TwoModelFixture(policy, capacity=200)
                fx.mgr.warmup("a", "v1", tick=0)
                fx.mgr.warmup("b", "v1", tick=0)
                for t in range(5):
                    fx.mgr.step(t)
                self.assertEqual(fx.ea.state, LoadState.READY)
                self.assertEqual(fx.eb.state, LoadState.READY)
                # x 被两个版本共享：引用计数 2，但只占一份 20 字节
                self.assertEqual(fx.pool.segment_refcount("x"), 2)
                self.assertEqual(fx.pool.resident_bytes, 20 + 20 + 30)
                # 驱逐 a 后 x 仍因 b 保留
                fx.mgr.cancel_load("a", "v1", tick=6)
                self.assertTrue(fx.pool.segment_resident("x"))
                self.assertEqual(fx.pool.segment_refcount("x"), 1)
                self.assertFalse(fx.pool.segment_resident("y"))


class TestCancelReclaimsMidLoad(unittest.TestCase):
    def test_reserved_reclaims_hold_and_partial_segments(self):
        # a@v1 4 段，容量故意只够装 2 段 + 少量
        mf = manifest("a", "v1", [seg("s0", 20, 0), seg("s1", 20, 1),
                                  seg("s2", 20, 2), seg("s3", 20, 3)])
        catalog, pool, mgr = make_manager(100, Policy.RESERVED)
        entry = deploy(mgr, catalog, mf)
        mgr.warmup("a", "v1", tick=0)
        mgr.step(0)
        mgr.step(1)
        self.assertEqual(entry.state, LoadState.LOADING)
        self.assertEqual(entry.loaded_count, 2)
        tag = reserve_tag("a", "v1")
        self.assertTrue(pool.has_hold(tag))
        used_before = pool.used

        self.assertTrue(mgr.cancel_load("a", "v1", tick=2))
        self.assertEqual(entry.state, LoadState.ABSENT)
        self.assertFalse(pool.has_hold(tag))
        self.assertEqual(pool.used, 0)                 # 预留+段全部回收
        self.assertLess(pool.used, used_before)
        pool.assert_invariants()

        # 回收后可以重新装载
        mgr.warmup("a", "v1", tick=3)
        for t in range(3, 8):
            mgr.step(t)
        self.assertEqual(entry.state, LoadState.READY)

    def test_evict_reclaims_partial_segments(self):
        mf = manifest("a", "v1", [seg("s0", 20, 0), seg("s1", 20, 1),
                                  seg("s2", 20, 2)])
        catalog, pool, mgr = make_manager(60, Policy.EVICT)
        entry = deploy(mgr, catalog, mf)
        mgr.warmup("a", "v1", tick=0)
        mgr.step(0)
        mgr.step(1)
        self.assertEqual(entry.loaded_count, 2)
        self.assertEqual(pool.resident_bytes, 40)
        self.assertTrue(mgr.cancel_load("a", "v1", tick=2))
        self.assertEqual(pool.resident_bytes, 0)
        self.assertEqual(entry.state, LoadState.ABSENT)

    def test_cancel_loading_requeues_waiting_request(self):
        # 服务请求触发的装载在 LOADING 中途被取消：
        # 已装段回收、请求安全回到等待队列、后续 step 能重新装载并完成
        for policy in Policy:
            with self.subTest(policy=policy):
                mf = manifest("a", "v1", [seg("s0", 20, 0), seg("s1", 20, 1),
                                          seg("s2", 20, 2)])
                catalog, pool, mgr = make_manager(80, policy)
                entry = deploy(mgr, catalog, mf)
                r = req("r1", "a", "v1", 10)
                mgr.arrive(r, tick=0)
                mgr.step(0)
                mgr.step(1)
                self.assertEqual(entry.state, LoadState.LOADING)
                self.assertEqual(entry.loaded_count, 2)
                self.assertIn("r1", entry.queued_requests)

                self.assertTrue(mgr.cancel_load("a", "v1", tick=2))
                # 资源清空，请求被移回全局等待队列且仍为 QUEUED
                self.assertEqual(pool.used, 0)
                self.assertEqual(entry.state, LoadState.ABSENT)
                self.assertEqual(r.state, RequestState.QUEUED)
                self.assertIn("r1", mgr.waiting)
                self.assertEqual(entry.queued_requests, [])

                # 后续调度重新装载并最终服务该请求
                for t in range(2, 8):
                    mgr.step(t)
                self.assertEqual(entry.state, LoadState.READY)
                self.assertEqual(r.state, RequestState.RUNNING)
                mgr.on_run_complete(r, tick=8)
                mgr.on_return_complete(r, tick=9)
                self.assertEqual(r.state, RequestState.DONE)
                self.assertEqual(mgr.metrics.checksum_failures, 0)


class TestPinProtection(unittest.TestCase):
    def test_cancel_rejected_while_running_and_returning(self):
        for policy in Policy:
            with self.subTest(policy=policy):
                fx = TwoModelFixture(policy, capacity=200)
                r = req("r1", "a", "v1", 10, run=2, ret=2)
                fx.mgr.arrive(r, tick=0)
                for t in range(3):
                    fx.mgr.step(t)
                self.assertEqual(r.state, RequestState.RUNNING)
                self.assertFalse(fx.mgr.cancel_load("a", "v1", tick=1))

                # 跑完进入 RETURNING：临时空间已还，但 pin 仍在
                fx.mgr.on_run_complete(r, tick=2)
                self.assertFalse(fx.pool.has_hold(temp_tag("r1")))
                self.assertEqual(fx.ea.pins, 1)
                self.assertFalse(fx.mgr.cancel_load("a", "v1", tick=2))

                # 返回结束后才能取消
                fx.mgr.on_return_complete(r, tick=4)
                self.assertEqual(fx.ea.pins, 0)
                self.assertTrue(fx.mgr.cancel_load("a", "v1", tick=4))

    def test_reserved_never_evicts_pinned_or_ready_model(self):
        # 容量 85：a(40)+ra 临时(30)=70，free=15；b 整包要 50，
        # 即使抢占所有预热也凑不齐 -> hold 阶段失败、保持 ABSENT，
        # 策略绝不部分装载、绝不驱逐 READY/pin 住的 a
        fx = TwoModelFixture(Policy.RESERVED, capacity=85)
        fx.mgr.warmup("a", "v1", tick=0)
        for t in range(3):
            fx.mgr.step(t)
        self.assertEqual(fx.ea.state, LoadState.READY)
        ra = req("r-a", "a", "v1", 30)
        self.assertEqual(fx.mgr.arrive(ra, tick=5),
                         AdmissionDecision.ADMITTED)
        self.assertEqual(fx.pool.free, 15)
        rb = req("r-b", "b", "v1", 5)
        fx.mgr.arrive(rb, tick=6)
        for t in range(6, 10):
            fx.mgr.step(t)
        self.assertEqual(fx.ea.state, LoadState.READY)
        self.assertEqual(fx.ea.pins, 1)
        self.assertTrue(fx.pool.segment_resident("y"))
        self.assertEqual(ra.state, RequestState.RUNNING)
        self.assertEqual(fx.mgr.metrics.evictions, 0)
        # 整包预留无法满足，保持 ABSENT 让请求排队等待
        self.assertEqual(fx.eb.state, LoadState.ABSENT)
        self.assertEqual(rb.state, RequestState.QUEUED)

        # pin 释放后 b 立刻能装完并服务
        fx.mgr.on_run_complete(ra, tick=10)
        fx.mgr.on_return_complete(ra, tick=11)
        for t in range(10, 17):
            fx.mgr.step(t)
        self.assertEqual(fx.eb.state, LoadState.READY)
        self.assertEqual(rb.state, RequestState.RUNNING)
        fx.mgr.on_run_complete(rb, tick=17)
        fx.mgr.on_return_complete(rb, tick=18)
        self.assertEqual(rb.state, RequestState.DONE)
        self.assertEqual(fx.mgr.metrics.checksum_failures, 0)

    def test_evict_never_touches_pinned_model(self):
        # EVICT：a 被 pin 住时，即使空间紧张也只能动空闲模型，绝不动 a；
        # 在途请求 ra 必须不受任何影响地跑完
        catalog, pool, mgr = make_manager(95, Policy.EVICT)
        ma = manifest("a", "v1", [seg("x", 20, 0), seg("y", 20, 1)])
        mc = manifest("c", "v1", [seg("c1", 15, 0), seg("c2", 15, 1)])
        ea = deploy(mgr, catalog, ma)
        ec = deploy(mgr, catalog, mc)
        mgr.warmup("a", "v1", tick=0)
        mgr.warmup("c", "v1", tick=0)
        for t in range(2):  # t0、t1 两个 step，两个 2 段模型并行各推两段
            mgr.step(t)
        self.assertEqual(ec.state, LoadState.READY)
        self.assertEqual(ea.state, LoadState.READY)

        ra = req("r-a", "a", "v1", 30)   # 占用后 free=25
        self.assertEqual(mgr.arrive(ra, tick=5), AdmissionDecision.ADMITTED)
        # 新模型 d 需要 25 的段，free 恰好临界；c(30) 是唯一空闲可挪对象，
        # 验证驱逐 c 而绝不能碰 pin 住的 a
        md = manifest("d", "v1", [seg("d1", 25, 0)])
        ed = deploy(mgr, catalog, md)
        rd = req("r-d", "d", "v1", 2)
        mgr.arrive(rd, tick=6)
        for t in range(6, 10):
            mgr.step(t)
        self.assertEqual(ea.state, LoadState.READY)   # pin 住的 a 完好
        self.assertEqual(ea.pins, 1)
        self.assertTrue(pool.segment_resident("y"))
        self.assertEqual(ra.state, RequestState.RUNNING)
        self.assertEqual(ed.state, LoadState.READY)   # 靠挪走 c 装好了
        self.assertEqual(ec.state, LoadState.ABSENT)  # 空闲的 c 被牺牲
        self.assertGreaterEqual(mgr.metrics.evictions, 1)

        mgr.on_run_complete(ra, tick=10)
        mgr.on_return_complete(ra, tick=11)
        self.assertEqual(ra.state, RequestState.DONE)
        self.assertEqual(mgr.metrics.checksum_failures, 0)


class TestPolicyDivergence(unittest.TestCase):
    def test_reserved_preempts_warmup_instead_of_eviction(self):
        fx = TwoModelFixture(Policy.RESERVED, capacity=110)
        # 先把 a 预热装好（40），再让 b 的服务请求到达
        fx.mgr.warmup("a", "v1", tick=0)
        for t in range(4):
            fx.mgr.step(t)
        # b 全量 50，当前 free=70，本可直接装；再造一个更紧的场景：
        # 再预热 b 使预算碎片化后，服务请求触发抢占路径由集成场景覆盖。
        # 这里直接验证 RESERVED 从不驱逐 READY：
        self.assertEqual(fx.mgr.metrics.evictions, 0)
        r = req("r1", "b", "v1", 60)  # 临时 60 + b 段 50 > 容量
        fx.mgr.arrive(r, tick=5)
        for t in range(5, 12):
            fx.mgr.step(t)
        # a 作为 READY 模型必须仍在（即使它是预热来源）
        self.assertEqual(fx.ea.state, LoadState.READY)
        self.assertEqual(fx.mgr.metrics.evictions, 0)

    def test_evict_removes_idle_lru_model(self):
        # 容量 72：a(40)+b(50)+临时(5) 无法共存；a 空闲、b 有请求 -> 驱逐 a
        fx = TwoModelFixture(Policy.EVICT, capacity=72)
        fx.mgr.warmup("a", "v1", tick=0)
        for t in range(4):
            fx.mgr.step(t)
        self.assertEqual(fx.ea.state, LoadState.READY)
        r = req("r1", "b", "v1", 5)
        fx.mgr.arrive(r, tick=5)
        for t in range(5, 11):
            fx.mgr.step(t)
        self.assertEqual(fx.eb.state, LoadState.READY)
        self.assertEqual(fx.ea.state, LoadState.ABSENT)       # 被 LRU 挪走
        self.assertGreaterEqual(fx.mgr.metrics.evictions, 1)

    def test_warmup_and_inference_contend_same_budget(self):
        # 容量 70：a 段 40；请求临时 25 与 b 的预热(50)互斥
        fx = TwoModelFixture(Policy.EVICT, capacity=70)
        fx.mgr.warmup("a", "v1", tick=0)
        for t in range(4):
            fx.mgr.step(t)
        r = req("r1", "a", "v1", 25)
        self.assertEqual(fx.mgr.arrive(r, tick=5),
                         AdmissionDecision.ADMITTED)
        self.assertEqual(fx.pool.free, 5)
        # b 预热此时装不进（首段 20 > 5），保持 ABSENT 等待
        self.assertFalse(fx.mgr.warmup("b", "v1", tick=5))
        self.assertEqual(fx.eb.state, LoadState.ABSENT)
        # 请求结束释放临时空间后，预热在 step 中自动启动
        fx.mgr.on_run_complete(r, tick=7)
        fx.mgr.on_return_complete(r, tick=8)
        fx.mgr.step(8)
        self.assertEqual(fx.eb.state, LoadState.LOADING)


class TestChecksumLifecycle(unittest.TestCase):
    def test_completing_request_frees_temp_then_pin(self):
        fx = TwoModelFixture(Policy.RESERVED, capacity=200)
        r = req("r1", "a", "v1", 15)
        fx.mgr.arrive(r, tick=0)
        for t in range(3):
            fx.mgr.step(t)
        self.assertEqual(r.state, RequestState.RUNNING)
        self.assertEqual(fx.pool.hold_amount(temp_tag("r1")), 15)

        fx.mgr.on_run_complete(r, tick=3)
        self.assertEqual(r.state, RequestState.RETURNING)
        self.assertFalse(fx.pool.has_hold(temp_tag("r1")))  # 临时空间先还
        self.assertEqual(fx.ea.pins, 1)                     # pin 保留

        fx.mgr.on_return_complete(r, tick=4)
        self.assertEqual(r.state, RequestState.DONE)
        self.assertEqual(fx.ea.pins, 0)
        self.assertEqual(fx.mgr.metrics.checksum_failures, 0)
        self.assertEqual(fx.mgr.metrics.completed, 1)


if __name__ == "__main__":
    unittest.main()
