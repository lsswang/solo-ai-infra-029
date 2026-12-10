"""工作进程（CPU）：标样摄取、校验、登记、WAL 可见性。

工作进程不导入 torch、不派生扰动：扰动只由 (轮次, 有效使用身份) 在训练与
复核侧按需复现。这样两个工作进程常驻内存仅为解释器 + numpy + mmap 分片。

两个工作进程处理同一批标样时：
- 同 uid 的登记/原始文件/WAL 均幂等，跨进程同号不会重复入账；
- crash 注入“断电”：写完 ingested（训练已可消费）后进程退出，
  不写 visible，复核入口据此判定当时“尚不可见”。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .evidence import EvidenceStore, RegistryRecord, WalEvent
from .hashing import bytes_sha256
from .samples import Sample, usage_identity
from .shard import iter_shard


def _current_rss_kb() -> int:
    """本进程常驻内存（KiB）；短生命周期进程取退出前值即其峰值。"""
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _current_pss_kb() -> int:
    """PSS（KiB）：共享页按分摊数计入，便于多进程合计，避免重复计算共享库。"""
    try:
        with open(f"/proc/{os.getpid()}/smaps_rollup", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except OSError:
        # 无 smaps_rollup 时退回 RSS（保守上界）
        return _current_rss_kb()
    return _current_rss_kb()


@dataclass
class IngestResult:
    uid: str
    accepted: bool
    reject_reason: str
    already_registered: bool


def ingest_sample(store: EvidenceStore, round_index: int, sample: Sample, *,
                  claimed_sha256: str | None = None,
                  crash: bool = False) -> IngestResult:
    """登记一个标样到指定轮次。纯文件操作，可被任意进程安全重放。"""
    uid = usage_identity(round_index, sample.sid, sample.version)
    known = {r["uid"] for r in store.list_registry()}
    if uid in known:
        return IngestResult(uid, True, "", True)

    raw = sample.raw_bytes()
    actual_sha = bytes_sha256(raw)
    # claimed_sha256 模拟传输封条；与重算封条不符即输入损坏
    seal_ok = actual_sha == (claimed_sha256 or actual_sha)
    if sample.valid_frames <= 0:
        accepted, reason = False, "zero_valid_frames"
    elif not seal_ok:
        accepted, reason = False, "checksum_mismatch"
    else:
        accepted, reason = True, ""

    raw_file = f"{os.path.join('raw', uid)}.bin"
    store.write_raw(uid, raw)
    store.append_registry(RegistryRecord(
        sid=sample.sid, version=sample.version, label=sample.label,
        valid_frames=sample.valid_frames, round_index=round_index, uid=uid,
        raw_file=raw_file, raw_sha256=actual_sha, accepted=accepted,
        reject_reason=reason, pid=os.getpid(),
    ))
    if not accepted:
        return IngestResult(uid, False, reason, False)

    # 序号按当前 WAL 长度取号：重放/续跑时已存在的事件不会重复，新事件接续编号
    seq = len(store.list_wal())
    store.append_wal(WalEvent(seq, round_index, uid, sample.sid, "ingested", os.getpid()))
    if crash:
        # 断电点：训练侧已能从 registry+raw 消费，但 visible 未写，复核尚不可见
        raise SystemExit(0)
    store.append_wal(WalEvent(seq + 1, round_index, uid, sample.sid, "visible", os.getpid()))
    return IngestResult(uid, True, "", False)


def worker_main(store_root: str, round_index: int, shard_dir: str,
                crash_uids: set[str] | None = None,
                peak_log: str | None = None) -> dict[str, list[str]]:
    """子进程入口：从分片目录 mmap 读取本进程负责的标样。"""
    crash_uids = crash_uids or set()
    store = EvidenceStore(store_root)
    accepted, rejected = [], []
    try:
        for sample, claimed in iter_shard(shard_dir):
            try:
                res = ingest_sample(
                    store, round_index, sample,
                    claimed_sha256=claimed,
                    crash=sample.sid in crash_uids,
                )
            except SystemExit:
                # 模拟断电：本进程停止处理后续标样，交由续跑进程接管
                break
            (accepted if res.accepted else rejected).append(res.uid)
    finally:
        if peak_log:
            # O_APPEND：每个工作进程一行（RSS 与 PSS，KiB）。
            # 同时存活的两个进程 PSS 之和才是“峰值常驻内存合计”，
            # RSS 另列作保守上界参考（共享库页会被重复计入）。
            rss, pss = _current_rss_kb(), _current_pss_kb()
            fd = os.open(peak_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, f"{round_index} {rss} {pss}\n".encode())
            finally:
                os.close(fd)
    return {"accepted": accepted, "rejected": rejected}
