"""振动标样：身份、合成数据、原始字节封条。

身份口径（任务书“每个标样绑定本次轮次、原始采样版本和一次有效使用身份”）：
- 自然身份 sid：标样编号，跨轮稳定；
- 采样版本 version：更正会升版，旧版本的历史事实不可改写；
- 有效使用身份 uid = digest(round, sid, version)：同一标样同一轮至多一个，
  扰动与归账都按 uid 记账，因此乱序/重送/换进程天然去重。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MAX_FRAMES, N_CHANNELS, N_CLASSES, N_SAMPLES, SEED_BASE
from .hashing import bytes_sha256, digest

DTYPE = np.float64


def make_sid(index: int) -> str:
    return f"S{index:03d}"


def usage_identity(round_index: int, sid: str, version: int) -> str:
    """有效使用身份：轮次 × 标样 × 采样版本。"""
    return digest("uid", round_index, sid, version)


@dataclass(frozen=True)
class Sample:
    sid: str
    version: int
    label: int
    valid_frames: int                 # 有效帧数；0 表示零有效帧
    waves: np.ndarray                 # (MAX_FRAMES, N_CHANNELS) float64，尾部补零
    raw_sha256: str                   # 有效区原始字节封条

    @property
    def shape(self) -> tuple[int, int]:
        return self.waves.shape

    def raw_bytes(self) -> bytes:
        """落证据目录的原始字节：仅有效区，小端 float64。"""
        return np.ascontiguousarray(self.waves[: self.valid_frames], dtype=DTYPE).tobytes()

    @classmethod
    def from_raw(cls, sid: str, version: int, label: int, valid_frames: int,
                 raw: bytes) -> "Sample":
        """从证据原始字节重建（复核入口使用），并重新计算封条。"""
        waves = np.zeros((MAX_FRAMES, N_CHANNELS), dtype=DTYPE)
        if valid_frames:
            part = np.frombuffer(raw, dtype=DTYPE).reshape(valid_frames, N_CHANNELS)
            waves[:valid_frames] = part
        return cls(sid, version, label, valid_frames, waves, bytes_sha256(raw))


def _length_plan(rng: np.random.Generator) -> dict[str, int]:
    """每段长度 ∈ [1, 64]；零帧对照样本强制为 0。"""
    from .config import ZERO_FRAME_IDS

    plan: dict[str, int] = {}
    for i in range(N_SAMPLES):
        sid = make_sid(i)
        plan[sid] = 0 if sid in ZERO_FRAME_IDS else int(rng.integers(1, MAX_FRAMES + 1))
    return plan


def generate_base_samples() -> dict[str, Sample]:
    """固定数据：合成多路振动片段，种子固定，逐进程逐次运行完全一致。"""
    rng = np.random.default_rng(SEED_BASE)
    lengths = _length_plan(rng)
    samples: dict[str, Sample] = {}
    for i in range(N_SAMPLES):
        sid = make_sid(i)
        vf = lengths[sid]
        label = int(rng.integers(0, N_CLASSES))
        waves = np.zeros((MAX_FRAMES, N_CHANNELS), dtype=DTYPE)
        if vf:
            # 低频正弦 + 缓变漂移 + 高斯读数噪声，模拟合成振动片段
            t = np.arange(vf, dtype=DTYPE)[:, None]
            base = np.sin(t * (0.15 + 0.03 * label) + rng.uniform(0, 6.28, size=(1, N_CHANNELS)))
            drift = t / MAX_FRAMES * rng.normal(0, 0.4, size=(1, N_CHANNELS))
            noise = rng.normal(0, 0.12, size=(vf, N_CHANNELS))
            waves[:vf] = base + drift + noise
        raw = np.ascontiguousarray(waves[:vf], dtype=DTYPE).tobytes()
        samples[sid] = Sample(sid, 1, label, vf, waves, bytes_sha256(raw))
    return samples


def correct_sample(base: Sample, rng: np.random.Generator) -> Sample:
    """更正标样：升版重采有效区；历史 v1 的证据与复核事实保持不变。"""
    vf = base.valid_frames
    waves = np.zeros_like(base.waves)
    if vf:
        t = np.arange(vf, dtype=DTYPE)[:, None]
        waves[:vf] = (
            np.sin(t * 0.33 + 1.7)
            + rng.normal(0, 0.1, size=(vf, N_CHANNELS))
        )
    raw = np.ascontiguousarray(waves[:vf], dtype=DTYPE).tobytes()
    return Sample(base.sid, base.version + 1, base.label, vf, waves, bytes_sha256(raw))


def corrupt_raw(raw: bytes) -> bytes:
    """模拟输入损坏：翻转若干字节；封条比对必然失败。"""
    if not raw:
        return b"\x00\x01\x02"
    ba = bytearray(raw)
    for pos in (0, len(ba) // 2, len(ba) - 1):
        ba[pos] ^= 0xFF
    return bytes(ba)
