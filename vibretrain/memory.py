"""工作进程内存汇总。

口径：台上“同时处理”时同时存活两个工作进程。进程是顺序拉起、逐个退出的，
重启/续跑产生的额外实例并不与原进程同时存活，因此按轮分组，在每轮的
进程实例里取“最大两个”之和作为该轮并发峰值，再跨轮取最大。
- PSS：共享页按分摊数计入，是多进程合计的准确口径；
- RSS：含共享页的重复计入，仅作保守上界参考。
预算 1 GiB 按 PSS 合计判定。
"""

from __future__ import annotations

import os
from collections import defaultdict


def read_worker_peaks(path: str) -> list[tuple[int, int, int]]:
    """读取每行 (round_index, rss_kb, pss_kb)。"""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                out.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return out


def concurrent_peak_kb(path: str) -> tuple[int, int]:
    """返回跨轮 (峰值 RSS 合计, 峰值 PSS 合计)，单位 KiB。"""
    rows = read_worker_peaks(path)
    by_round: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for r, rss, pss in rows:
        by_round[r].append((rss, pss))

    best_rss = best_pss = 0
    for entries in by_round.values():
        rss_top2 = sorted((r for r, _ in entries), reverse=True)[:2]
        pss_top2 = sorted((p for _, p in entries), reverse=True)[:2]
        best_rss = max(best_rss, sum(rss_top2))
        best_pss = max(best_pss, sum(pss_top2))
    return best_rss, best_pss
