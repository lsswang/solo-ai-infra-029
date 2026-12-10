"""独立参考实现与逐项核对。

参考路径不使用多进程、不注入断电，按规范顺序（sid 字典序）单进程摄取后，
调用与台上相同的纯训练函数；再逐项核对两条路径的损失、权重封条、样件账
与重放输入，绝对容差 1e-9。
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass

import numpy as np

from .config import ATOL, ROUNDS
from .evidence import EvidenceStore
from .samples import Sample
from .training import replay_input, run_training
from .worker import ingest_sample


@dataclass
class CheckReport:
    ok: bool
    max_loss_absdiff: float
    weight_sha_equal: bool
    ledger_equal: bool
    replay_max_absdiff: float
    details: list[str]


def build_reference_store(round_payloads: dict[int, list[tuple[Sample, str | None]]]) -> str:
    """round_payloads: 每轮 (标样, 声称封条或 None)，按规范顺序摄取后集中训练。"""
    root = tempfile.mkdtemp(prefix="vibre_ref_")
    store = EvidenceStore(root)
    rounds = max(round_payloads) + 1
    for r in range(rounds):
        for sample, claimed in sorted(round_payloads[r], key=lambda t: t[0].sid):
            ingest_sample(store, r, sample, claimed_sha256=claimed)
    # 参考路径使用与台上完全相同的纯训练函数，仅拓扑不同（单进程、规范顺序）
    run_training(store, rounds)
    return root


def compare_stores(ref_root: str, work_root: str, rounds: int = ROUNDS) -> CheckReport:
    ref, work = EvidenceStore(ref_root), EvidenceStore(work_root)
    details: list[str] = []
    max_loss_diff = 0.0
    weight_equal = True
    ledger_equal = True
    replay_max = 0.0

    ref_receipts = {x["uid"]: x for x in ref.list_receipts()}
    work_receipts = {x["uid"]: x for x in work.list_receipts()}

    for r in range(rounds):
        rm, wm = ref.read_manifest(r), work.read_manifest(r)
        diff = max(abs(a - b) for a, b in zip(rm["losses"], wm["losses"]))
        max_loss_diff = max(max_loss_diff, diff)
        if diff > ATOL:
            ledger_equal = False
            details.append(f"r{r} 损失偏差 {diff:.3e} 超过 {ATOL:.0e}")
        if rm["weight_sha256"] != wm["weight_sha256"]:
            weight_equal = False
            details.append(f"r{r} 权重封条不一致")
        if rm["consumed_uids"] != wm["consumed_uids"]:
            ledger_equal = False
            details.append(f"r{r} 消费身份序列不一致")

    if set(ref_receipts) != set(work_receipts):
        ledger_equal = False
        details.append("收据 uid 集合不一致")
    for uid, rr in ref_receipts.items():
        wr = work_receipts.get(uid)
        if wr is None:
            continue
        for field in ("perturbation_id", "batch_index", "position", "version", "label"):
            if rr[field] != wr[field]:
                ledger_equal = False
                details.append(f"{uid} 字段 {field} 不一致：{rr[field]} != {wr[field]}")
        d = abs(rr["loss_after"] - wr["loss_after"])
        if d > ATOL:
            ledger_equal = False
            details.append(f"{uid} 收据损失偏差 {d:.3e}")
        a = replay_input(ref, rr["round_index"], uid)
        b = replay_input(work, wr["round_index"], uid)
        replay_max = max(replay_max, float(np.abs(a - b).max()))

    ok = max_loss_diff <= ATOL and weight_equal and ledger_equal and replay_max <= ATOL
    return CheckReport(ok, max_loss_diff, weight_equal, ledger_equal, replay_max, details)
