"""分片交接：避免经 spawn pickle 整包波形造成子进程内存峰值。

父进程把每个工作分片写成一份紧凑 .npy（波形）+ .json（元数据与声称封条），
工作进程只收到分片路径，用 mmap 按需读取；零有效帧不占波形存储。
"""

from __future__ import annotations

import json
import os

import numpy as np

from .config import MAX_FRAMES, N_CHANNELS
from .samples import DTYPE, Sample

SHARD_WAVES = "waves.npy"
SHARD_META = "meta.json"


def write_shard(root: str, name: str,
                payload: list[tuple[Sample, str | None]]) -> str:
    """返回分片目录路径。"""
    shard_dir = os.path.join(root, "shards", name)
    os.makedirs(shard_dir, exist_ok=True)
    waves = np.zeros((len(payload), MAX_FRAMES, N_CHANNELS), dtype=DTYPE)
    meta = []
    for i, (sample, claimed) in enumerate(payload):
        waves[i] = sample.waves
        meta.append({
            "sid": sample.sid, "version": sample.version, "label": sample.label,
            "valid_frames": sample.valid_frames, "raw_sha256": sample.raw_sha256,
            "claimed_sha256": claimed,
        })
    np.save(os.path.join(shard_dir, SHARD_WAVES), waves)
    with open(os.path.join(shard_dir, SHARD_META), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    return shard_dir


def iter_shard(shard_dir: str):
    """工作进程侧：mmap 读取波形，逐标样产出 (Sample, claimed)。"""
    waves = np.load(os.path.join(shard_dir, SHARD_WAVES), mmap_mode="r")
    with open(os.path.join(shard_dir, SHARD_META), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    for i, m in enumerate(meta):
        sample = Sample(m["sid"], m["version"], m["label"], m["valid_frames"],
                        np.array(waves[i], dtype=DTYPE), m["raw_sha256"])
        yield sample, m["claimed_sha256"]
