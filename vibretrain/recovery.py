"""断电恢复：ingested 但缺 visible 的身份，核验封条后补可见标记。

协议要点：
- ingested 表示“训练已可消费”，visible 表示“复核可见”，两者之间即断电窗口；
- 恢复只补 visible，绝不重放训练、绝不重开收据，保证归账一次；
- 原始封条损坏则保持不可见并报告，不自动接受。
"""

from __future__ import annotations

import os
import time

from .evidence import EvidenceStore, WalEvent


def recover(store: EvidenceStore) -> dict[str, list[str]]:
    """扫描 WAL，补齐缺失的 visible 事件，返回恢复明细与耗时。"""
    started = time.perf_counter()
    wal = store.list_wal()
    ingested: dict[str, dict] = {}
    visible: set[str] = set()
    for ev in wal:
        if ev["phase"] == "ingested":
            ingested[ev["uid"]] = ev
        elif ev["phase"] == "visible":
            visible.add(ev["uid"])

    registry = {r["uid"]: r for r in store.list_registry()}
    recovered, sealed, broken = [], [], []
    seq = len(wal)
    for uid, ev in ingested.items():
        if uid in visible:
            continue
        rec = registry.get(uid)
        if rec is None or not store.verify_raw_seal(rec):
            broken.append(uid)
            continue
        store.append_wal(WalEvent(seq, ev["round_index"], uid, ev["sid"],
                                  "visible", os.getpid()))
        seq += 1
        recovered.append(uid)
        sealed.append(uid)

    elapsed = time.perf_counter() - started
    return {"recovered": recovered, "sealed": sealed, "broken": broken,
            "elapsed_seconds": elapsed}
