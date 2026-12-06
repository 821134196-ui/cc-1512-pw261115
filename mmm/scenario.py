"""对照场景：两种策略跑完全相同的到达序列。

模型布局（段按内容 id 寻址，sha* 为版本间共享段）：

  llama v1 = [sha-core-a(18), sha-core-b(16), l1-emb(10), l1-head(6)]  = 50
  llama v2 = [sha-core-a(18), sha-core-b(16), l2-emb(12), l2-head(8)]  = 54
  whisper  = [sha-core-a(18), w-asr(12), w-dec(10)]                    = 40
  sd       = [sd-unet(28), sd-vae(12)]                                 = 40
  embed    = [emb-tok(24), emb-pool(16)]                               = 40
  ranker   = [rank-w(18)]                                             = 18

内存池容量 190。序列覆盖：
  预热与推理抢同一预算、版本共享段、旧进程返回中保护、
  取消在途装载并回收、对 pin 住模型的取消被拒绝、
  预热抢占（RESERVED）/ LRU 驱逐（EVICT）、别名切换到新版本。
"""

from __future__ import annotations

from .catalog import ModelManifest, Segment
from .events import Request
from .simulator import Simulator

CAPACITY = 190
TICKS = 32


def build_manifests() -> list[ModelManifest]:
    llama_v1 = ModelManifest(
        model="llama", version="v1",
        segments=(
            Segment("sha-core-a", 18, 0),
            Segment("sha-core-b", 16, 1),
            Segment("l1-emb", 10, 2),
            Segment("l1-head", 6, 3),
        ),
        aliases=("stable",),
    )
    llama_v2 = ModelManifest(
        model="llama", version="v2",
        segments=(
            Segment("sha-core-a", 18, 0),
            Segment("sha-core-b", 16, 1),
            Segment("l2-emb", 12, 2),
            Segment("l2-head", 8, 3),
        ),
        aliases=("canary",),
    )
    whisper = ModelManifest(
        model="whisper", version="v1",
        segments=(
            Segment("sha-core-a", 18, 0),
            Segment("w-asr", 12, 1),
            Segment("w-dec", 10, 2),
        ),
    )
    sd = ModelManifest(
        model="sd", version="v1",
        segments=(
            Segment("sd-unet", 28, 0),
            Segment("sd-vae", 12, 1),
        ),
    )
    embed = ModelManifest(
        model="embed", version="v1",
        segments=(
            Segment("emb-tok", 24, 0),
            Segment("emb-pool", 16, 1),
        ),
    )
    ranker = ModelManifest(
        model="ranker", version="v1",
        segments=(Segment("rank-w", 18, 0),),
    )
    return [llama_v1, llama_v2, whisper, sd, embed, ranker]


def build_events(sim: Simulator) -> None:
    # --- 部署（清单注册由 sim.deploy 内部完成）---
    sim.deploy(0, _mf("llama", "v1"))
    sim.deploy(0, _mf("whisper", "v1"))
    sim.deploy(0, _mf("sd", "v1"))
    sim.deploy(0, _mf("embed", "v1"))
    sim.deploy(4, _mf("ranker", "v1"))
    sim.deploy(12, _mf("llama", "v2"))

    # --- 预热 ---
    sim.warmup(1, "llama", "stable")     # 预热 llama v1（4 段，t1..t4 装完）
    sim.warmup(5, "ranker", "v1")        # ranker 单段，t5 完成
    sim.warmup(6, "embed", "v1")         # 空闲小模型：后续标准抢占/驱逐牺牲品
    sim.warmup(7, "sd", "v1")            # 预热 sd（2 段），t8 在途时被挤掉
    sim.warmup(13, "llama", "canary")    # 预热 v2：与 v1 共享前两段

    # --- 推理请求（同一到达序列，两种策略一致）---
    sim.arrive(5, Request(
        "r1", "llama", "stable", arrive_tick=5,
        temp_bytes=10, run_ticks=3, return_ticks=2,
        note="v1 首个请求，进入返回期时 v2 正在装载",
    ))
    sim.arrive(8, Request(
        "r2", "whisper", "v1", arrive_tick=8,
        temp_bytes=8, run_ticks=2, return_ticks=1,
        note="whisper 与 llama 共享 sha-core-a；与 sd 预热抢预算",
    ))
    sim.arrive(8, Request(
        "r3", "sd", "v1", arrive_tick=8,
        temp_bytes=14, run_ticks=2, return_ticks=2,
        note="大临时空间，与预热/装载抢同一预算",
    ))
    # t=13：取消 ranker 的装载（READY 且无 pin）——已驻留段必须立即回收，
    # 之后 r6 到达时验证回收的字节可被重新使用
    sim.cancel_load(13, "ranker", "v1")
    sim.arrive(17, Request(
        "r6", "sd", "v1", arrive_tick=17,
        temp_bytes=10, run_ticks=2, return_ticks=1,
        note="取消后重新请求：验证取消回收的字节可被重新分配",
    ))
    # t=18：r6 正在 RUNNING，pin>0，取消必须被拒绝、在途请求不受影响
    sim.cancel_load(18, "sd", "v1")
    sim.arrive(14, Request(
        "r4", "llama", "canary", arrive_tick=14,
        temp_bytes=10, run_ticks=3, return_ticks=1,
        note="别名解析到 v2；共享段不应重复占字节",
    ))
    sim.arrive(15, Request(
        "r5", "llama", "stable", arrive_tick=15,
        temp_bytes=6, run_ticks=2, return_ticks=1,
        note="旧版本 v1 在 v2 服役期间仍可服务",
    ))
    sim.arrive(19, Request(
        "r7", "whisper", "v1", arrive_tick=19,
        temp_bytes=20, run_ticks=2, return_ticks=2,
        note="高临时空间压力：RESERVED 等待 / EVICT 挪出空闲模型",
    ))
    sim.arrive(22, Request(
        "r8", "llama", "canary", arrive_tick=22,
        temp_bytes=12, run_ticks=2, return_ticks=1,
        note="t24 取消 v2 时 r8 正在返回，pin 保护必须生效",
    ))
    # t=24：r8 处于 RETURNING、r4 刚完成，v2 仍有 pin，取消必须被拒绝
    sim.cancel_load(24, "llama", "v2")
    sim.arrive(26, Request(
        "r9", "sd", "v1", arrive_tick=26,
        temp_bytes=8, run_ticks=2, return_ticks=1,
    ))


def _mf(model: str, version: str) -> ModelManifest:
    for mf in build_manifests():
        if mf.model == model and mf.version == version:
            return mf
    raise KeyError((model, version))


def make_simulator(policy) -> Simulator:
    sim = Simulator(CAPACITY, policy)
    build_events(sim)
    return sim
