"""端到端流水线：双 CPU 工作进程摄取 → 集中训练 → 复核 → 恢复。

三种工作拓扑产出必须逐条一致：
- split   ：两进程按编号分片，顺序到达，模拟“合法迁移”；
- shuffle ：分片乱序、跨进程同号重送、进程重启后续跑；
- crash   ：某标样停在 ingested（训练已消费、复核不可见）后断电续跑。
参考拓扑 ref 为单进程规范顺序，作为 1e-9 核对基准。

波形经分片文件（mmap）交接，不进 spawn pickle，工作进程不导入 torch。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .config import (
    CORRECTED_ID,
    CORRECT_ELIGIBLE_ROUND,
    CORRUPTED_ID,
    CRASH_ID,
    CRASH_ROUND,
    CROSS_PROCESS_ID,
    LR,
    ROUNDS,
)
from .evidence import EvidenceStore
from .memory import concurrent_peak_kb
from .model import build_model
from .recovery import recover
from .review import review
from .samples import Sample, corrupt_raw, correct_sample, generate_base_samples
from .shard import write_shard
from .training import train_round
from .worker import worker_main

_SPAWN_CTX = mp.get_context("spawn")


def build_round_payload(round_index: int, base: dict[str, Sample],
                        corrected: Sample) -> list[tuple[Sample, str | None]]:
    """构造该轮标样绑定：更正版本资格、损坏封条对照都在此落地。"""
    payload: list[tuple[Sample, str | None]] = []
    for sid in sorted(base):
        if sid == CORRECTED_ID:
            sample = corrected if round_index >= CORRECT_ELIGIBLE_ROUND else base[sid]
        else:
            sample = base[sid]
        claimed = None
        if sid == CORRUPTED_ID:
            # 传输内容损坏但声称封条仍为旧值 → 封条比对失败
            claimed = sample.raw_sha256
            raw = corrupt_raw(sample.raw_bytes())
            sample = Sample.from_raw(sample.sid, sample.version, sample.label,
                                     sample.valid_frames, raw)
        payload.append((sample, claimed))
    return payload


def _spawn_worker(store_root: str, round_index: int, shard_dir: str,
                  crash_uids: set[str], peak_log: str) -> int:
    proc = _SPAWN_CTX.Process(
        target=worker_main,
        args=(store_root, round_index, shard_dir, crash_uids, peak_log))
    proc.start()
    proc.join()
    # 断电对照以 SystemExit(0) 退出；join 后 exitcode 为 0
    if proc.exitcode not in (0, None):
        raise RuntimeError(f"工作进程异常退出 code={proc.exitcode}")
    return proc.pid


def _write(store_root: str, tag: str, payload) -> str:
    return write_shard(store_root, tag, payload)


def _dispatch(store_root: str, round_index: int,
              payload: list[tuple[Sample, str | None]], topology: str,
              peak_log: str) -> list[dict]:
    """按拓扑把同一轮 payload 切成分片派给两个工作进程。"""
    crash_uids = {CRASH_ID} if topology == "crash" and round_index == CRASH_ROUND else set()
    half = len(payload) // 2

    if topology == "ref":
        shard = _write(store_root, f"r{round_index}_solo", payload)
        _spawn_worker(store_root, round_index, shard, set(), peak_log)
        return [{"role": "solo"}]

    if topology == "split":
        a = _write(store_root, f"r{round_index}_A", payload[:half])
        b = _write(store_root, f"r{round_index}_B", payload[half:])
        _spawn_worker(store_root, round_index, a, crash_uids, peak_log)
        _spawn_worker(store_root, round_index, b, set(), peak_log)
        return [{"role": "A"}, {"role": "B"}]

    if topology == "shuffle":
        # 乱序：两片各自洗牌；同号标样跨进程重送；A 任务切两段由两个新进程续跑
        rng = np.random.default_rng(700 + round_index)
        a_items = [payload[i] for i in rng.permutation(half)]
        b_items = [payload[i] for i in rng.permutation(range(half, len(payload)))]
        cross = next(p for p in payload if p[0].sid == CROSS_PROCESS_ID)
        b_items = b_items + [cross]           # 跨进程同号：B 再收一次 A 已登记身份
        cut = len(a_items) // 2
        a1 = _write(store_root, f"r{round_index}_A1", a_items[:cut])
        a2 = _write(store_root, f"r{round_index}_A2", a_items[cut:])
        b = _write(store_root, f"r{round_index}_B", b_items)
        _spawn_worker(store_root, round_index, a1, set(), peak_log)
        _spawn_worker(store_root, round_index, a2, set(), peak_log)   # 重启后的新进程
        _spawn_worker(store_root, round_index, b, set(), peak_log)
        return [{"role": "A-restart-x2"}, {"role": "B-redeliver"}]

    if topology == "crash":
        # A 在断电窗口退出；B 办理另一半；续跑进程重放 A 的同一分片（幂等）
        a = _write(store_root, f"r{round_index}_A", payload[:half])
        b = _write(store_root, f"r{round_index}_B", payload[half:])
        _spawn_worker(store_root, round_index, a, crash_uids, peak_log)
        _spawn_worker(store_root, round_index, b, set(), peak_log)
        _spawn_worker(store_root, round_index, a, set(), peak_log)
        return [{"role": "A-crash-resume"}, {"role": "B"}]

    raise ValueError(f"未知拓扑 {topology}")


@dataclass
class PipelineResult:
    root: str
    topology: str
    round_losses: list[list[float]]
    weight_sha: list[str]
    pre_recovery_fact: dict | None
    recovery: dict | None
    worker_peak_rss_kb: int
    worker_peak_pss_kb: int


def run_pipeline(topology: str, root: str | None = None,
                 rounds: int = ROUNDS) -> PipelineResult:
    root = root or tempfile.mkdtemp(prefix=f"vibre_{topology}_")
    peak_log = os.path.join(root, "worker_peaks.log")
    store = EvidenceStore(root)
    base = generate_base_samples()
    corrected = correct_sample(base[CORRECTED_ID], np.random.default_rng(909))

    model = build_model()
    opt = torch.optim.SGD(model.parameters(), lr=LR)

    losses, weight_sha = [], []
    pre_recovery_fact, recovery_info = None, None

    for r in range(rounds):
        payload = build_round_payload(r, base, corrected)
        _dispatch(root, r, payload, topology, peak_log)

        if topology == "crash" and r == CRASH_ROUND:
            # 训练前先记录：断电身份对复核尚不可见
            pre_train = asdict(review(root, r, CRASH_ID))
            assert pre_train["visible_to_review"] is False

        result = train_round(model, opt, store, r)
        losses.append(result.losses)
        weight_sha.append(result.weight_sha256)

        if topology == "crash" and r == CRASH_ROUND:
            fact = asdict(review(root, r, CRASH_ID))
            # 已真正消费 → 有凭条；但 visible 缺失 → 复核当时仍不可见
            assert fact["receipt"] is True
            assert fact["visible_to_review"] is False
            pre_recovery_fact = fact
            recovery_info = recover(store)
            assert review(root, r, CRASH_ID).visible_to_review is True

    # 同时存活的两个工作进程的峰值常驻内存（KiB）；PSS 为预算判定口径。
    # 重启/续跑实例不与原进程同时存活，按轮取最大两个之和、再跨轮取峰值。
    peak_rss, peak_pss = concurrent_peak_kb(peak_log)
    return PipelineResult(root, topology, losses, weight_sha,
                          pre_recovery_fact, recovery_info, peak_rss, peak_pss)
