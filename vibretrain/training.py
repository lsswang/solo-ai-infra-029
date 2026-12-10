"""集中训练：选批、6 次更新、收据归账。

参考实现与工作进程路径共用本模块的纯函数，因此数值只取决于
（固定初始权重、固定选批、按 uid 派生的扰动），与谁来跑无关。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import (
    BATCH_SIZE,
    UPDATES_PER_ROUND,
)
from .evidence import EvidenceStore, Receipt
from .model import FaultMLP, weight_sha256
from .perturbation import apply_perturbation, perturbation_id
from .samples import Sample, usage_identity


@dataclass
class RoundResult:
    round_index: int
    losses: list[float]
    weight_sha256: str
    consumed_uids: list[str]
    receipts: list[Receipt]


def select_batches(round_index: int, eligible_uids: list[str]) -> list[list[str]]:
    """确定性选批：按 uid 字典序定序后，轮次种子洗牌，取前 6×16 个分 6 批。

    乱序重送只影响登记顺序，不影响这里的规范顺序，因此训练输入逐条一致。
    """
    ordered = sorted(eligible_uids)
    take = UPDATES_PER_ROUND * BATCH_SIZE
    if len(ordered) < take:
        raise ValueError(f"有效标样不足：{len(ordered)} < {take}")
    rng = np.random.default_rng(20261210 + round_index * 97)
    perm = rng.permutation(len(ordered))[:take]
    picked = [ordered[i] for i in perm]
    return [picked[b * BATCH_SIZE:(b + 1) * BATCH_SIZE] for b in range(UPDATES_PER_ROUND)]


def _load_input(store: EvidenceStore, round_index: int, uid: str,
                registry: dict[str, dict]) -> tuple[np.ndarray, int, int]:
    rec = registry[uid]
    raw = store.read_raw(uid)
    sample = Sample.from_raw(rec["sid"], rec["version"], rec["label"],
                             rec["valid_frames"], raw)
    x, _pid = apply_perturbation(round_index, uid, sample.waves, sample.valid_frames)
    return x, sample.label, sample.valid_frames


def train_round(model: FaultMLP, optimizer: torch.optim.Optimizer,
                store: EvidenceStore, round_index: int,
                *, write_receipts: bool = True) -> RoundResult:
    """执行一轮 6 次更新，并为每个真正消费的 uid 归账一次。"""
    registry = {r["uid"]: r for r in store.list_registry()
                if r["round_index"] == round_index and r["accepted"]}
    batches = select_batches(round_index, list(registry.keys()))

    losses: list[float] = []
    receipts: list[Receipt] = []
    consumed: list[str] = []
    loss_fn = torch.nn.CrossEntropyLoss()

    for b, uids in enumerate(batches):
        xs, ys = [], []
        for pos, uid in enumerate(uids):
            x, y, _vf = _load_input(store, round_index, uid, registry)
            xs.append(x)
            ys.append(y)
        xb = torch.from_numpy(np.stack(xs)).to(torch.float64)
        yb = torch.tensor(ys, dtype=torch.long)

        optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

        wsha = weight_sha256(model)
        for pos, uid in enumerate(uids):
            rec = registry[uid]
            receipt = Receipt(
                round_index=round_index, uid=uid, sid=rec["sid"],
                version=rec["version"], label=rec["label"],
                perturbation_id=perturbation_id(round_index, uid),
                batch_index=b, position=pos, loss_after=losses[-1],
                weight_sha256_after=wsha, pid=0,
            )
            if write_receipts:
                ok = store.append_receipt(receipt)
                if not ok:
                    raise RuntimeError(f"uid {uid} 重复归账，归账口径被破坏")
            receipts.append(receipt)
            consumed.append(uid)

    result = RoundResult(round_index, losses, weight_sha256(model), consumed, receipts)
    store.write_manifest(round_index, {
        "round_index": round_index,
        "losses": losses,
        "weight_sha256": result.weight_sha256,
        "consumed_uids": consumed,
        "n_consumed": len(consumed),
    })
    return result


def run_training(store: EvidenceStore, rounds: int) -> tuple[FaultMLP, list[RoundResult]]:
    """从固定初始模型出发，顺序跑完所有轮次。"""
    from .config import LR

    model = FaultMLP()
    # 与 build_model 相同的固定初始化，集中训练路径自带，避免外部传错
    g = torch.Generator().manual_seed(20261210 + 1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    results = [train_round(model, opt, store, r) for r in range(rounds)]
    return model, results


def replay_input(store: EvidenceStore, round_index: int, uid: str) -> np.ndarray:
    """复核/参考共用：按证据与派生规则重建当时的训练输入张量。"""
    registry = {r["uid"]: r for r in store.list_registry()}
    x, _y, _vf = _load_input(store, round_index, uid, registry)
    return x


def uid_of(round_index: int, sid: str, version: int) -> str:
    return usage_identity(round_index, sid, version)
