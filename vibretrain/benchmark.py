"""性能与内存基准：预热 + 复跑三遍，取中间一档计时。

口径（任务书）：
- 中间一档“训练 + 凭条复查”墙钟时间 ≤ 18s；
- 工作进程峰值常驻内存合计 ≤ 1073741824 字节（1 GiB）；
- 报告故障后可继续办理的耗时（recovery）与证据总字节。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from .config import ATOL, MEMORY_BUDGET_BYTES, TIME_BUDGET_SECONDS
from .evidence import EvidenceStore
from .pipeline import run_pipeline
from .review import review
from .training import replay_input


@dataclass
class BenchmarkReport:
    topology: str
    warmup_seconds: float
    run_seconds: list[float]
    middle_seconds: float
    within_time_budget: bool
    worker_peak_bytes_total: int          # PSS 合计（预算判定口径）
    worker_peak_rss_bytes_upper: int      # RSS 合计（保守上界，含共享页重复）
    within_memory_budget: bool
    evidence_bytes: int
    recovery_seconds: float | None
    recovery_n: int
    receipt_review_max_absdiff: float


def _receipt_review(root: str) -> float:
    """凭条复查：逐条收据重放输入，并核对扰动标识与复核事实。"""
    store = EvidenceStore(root)
    receipts = store.list_receipts()
    worst = 0.0
    for rc in receipts:
        fact = review(root, rc["round_index"], rc["sid"], rc["version"])
        assert fact.receipt is True
        assert fact.perturbation_id == rc["perturbation_id"]
        x = replay_input(store, rc["round_index"], rc["uid"])
        # 同一路径二次重放必须逐位相同
        x2 = replay_input(store, rc["round_index"], rc["uid"])
        worst = max(worst, float(abs(x - x2).max()))
    return worst


def benchmark(topology: str = "split") -> BenchmarkReport:
    started = time.perf_counter()
    run_pipeline(topology)                                  # 预热（结果丢弃）
    warmup_s = time.perf_counter() - started

    run_seconds: list[float] = []
    last = None
    for _ in range(3):
        t0 = time.perf_counter()
        last = run_pipeline(topology)
        review_diff = _receipt_review(last.root)
        run_seconds.append(time.perf_counter() - t0)

    middle = run_seconds[1]
    store = EvidenceStore(last.root)
    evidence_bytes = store.evidence_bytes()
    recovery_s = None
    recovery_n = 0
    if last.recovery is not None:
        recovery_s = float(last.recovery["elapsed_seconds"])
        recovery_n = len(last.recovery["recovered"])
    else:
        # 非断电拓扑不含故障窗口；单独补跑一次 crash 取得“故障后可继续办理”的耗时
        crash_run = run_pipeline("crash")
        recovery_s = float(crash_run.recovery["elapsed_seconds"])
        recovery_n = len(crash_run.recovery["recovered"])

    peak_bytes = last.worker_peak_pss_kb * 1024
    rss_bytes = last.worker_peak_rss_kb * 1024
    return BenchmarkReport(
        topology=topology,
        warmup_seconds=warmup_s,
        run_seconds=run_seconds,
        middle_seconds=middle,
        within_time_budget=middle <= TIME_BUDGET_SECONDS,
        worker_peak_bytes_total=peak_bytes,
        worker_peak_rss_bytes_upper=rss_bytes,
        within_memory_budget=peak_bytes <= MEMORY_BUDGET_BYTES,
        evidence_bytes=evidence_bytes,
        recovery_seconds=recovery_s,
        recovery_n=recovery_n,
        receipt_review_max_absdiff=review_diff,
    )


def main() -> int:
    rep = benchmark()
    print("=" * 64)
    print("振动采集台再训练基准报告")
    print("=" * 64)
    for k, v in asdict(rep).items():
        if isinstance(v, float):
            print(f"{k:32s}: {v:.6f}")
        else:
            print(f"{k:32s}: {v}")
    print("-" * 64)
    print(f"时间预算 {TIME_BUDGET_SECONDS}s：{'通过' if rep.within_time_budget else '超限'}")
    print(f"内存预算 {MEMORY_BUDGET_BYTES} B：{'通过' if rep.within_memory_budget else '超限'}")
    print(f"重放复核最大偏差（容差 {ATOL:.0e}）：{rep.receipt_review_max_absdiff:.3e}")
    return 0 if rep.within_time_budget and rep.within_memory_budget else 1


if __name__ == "__main__":
    raise SystemExit(main())
