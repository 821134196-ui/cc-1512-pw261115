"""指标采集：准入、排队、抢占、驱逐与预算使用情况。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Metrics:
    arrivals: int = 0
    admitted: int = 0
    queued: int = 0
    rejected: int = 0
    completed: int = 0
    checksum_failures: int = 0

    loads_started: int = 0
    loads_completed: int = 0
    loads_canceled: int = 0
    evictions: int = 0
    warmup_preemptions: int = 0

    temp_waits: int = 0              # 因临时空间不足而等待的次数
    admission_retries: int = 0       # 排队请求被重试的次数

    max_used: int = 0
    samples: list[tuple[int, int, int, int]] = field(default_factory=list)
    # 每条: (tick, used, resident, held)

    wait_times: list[int] = field(default_factory=list)

    def sample(self, tick: int, used: int, resident: int, held: int) -> None:
        self.samples.append((tick, used, resident, held))
        self.max_used = max(self.max_used, used)

    def summary(self) -> dict[str, object]:
        served = self.completed
        avg_wait = (
            sum(self.wait_times) / len(self.wait_times)
            if self.wait_times else 0.0
        )
        return {
            "arrivals": self.arrivals,
            "admitted": self.admitted,
            "queued": self.queued,
            "rejected": self.rejected,
            "completed": self.completed,
            "checksum_failures": self.checksum_failures,
            "loads_started": self.loads_started,
            "loads_completed": self.loads_completed,
            "loads_canceled": self.loads_canceled,
            "evictions": self.evictions,
            "warmup_preemptions": self.warmup_preemptions,
            "temp_waits": self.temp_waits,
            "avg_wait_ticks": round(avg_wait, 2),
            "max_used_bytes": self.max_used,
        }
