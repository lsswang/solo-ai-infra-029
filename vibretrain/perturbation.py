"""扰动派生：标识与数值只取决于 (轮次, 有效使用身份)。

关键性质（对应任务书第一条核心诉求）：
- 不读进程号、不读到达顺序、不持有跨重启的随机状态；
- 同轮同 uid 在任何工作进程、任何重送批次、任何续跑时点得到完全相同的
  perturbation_id 与扰动张量；
- 轮次进入派生因子，下一轮所有标样换扰动（至少两个标样输入变化可验证）。
"""

from __future__ import annotations

import numpy as np
import torch

from .config import MAX_FRAMES, N_CHANNELS, SEED_BASE
from .hashing import digest

NOISE_SIGMA = 0.08


def perturbation_id(round_index: int, uid: str) -> str:
    """扰动标识：复核页面逐条比对就用它。"""
    return digest("perturb", SEED_BASE, round_index, uid)


def perturbation_tensor(round_index: int, uid: str) -> np.ndarray:
    """确定性扰动张量 (MAX_FRAMES, N_CHANNELS) float64。"""
    pid = perturbation_id(round_index, uid)
    seed = int(pid[:15], 16)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # torch.randn 双精度在固定种子、固定线程数下跨进程逐位一致
    noise = torch.randn(MAX_FRAMES, N_CHANNELS, generator=g, dtype=torch.float64)
    return noise.numpy() * NOISE_SIGMA


def apply_perturbation(round_index: int, uid: str, waves: np.ndarray,
                       valid_frames: int) -> tuple[np.ndarray, str]:
    """返回扰动后的输入与扰动标识；有效区外保持补零。"""
    pid = perturbation_id(round_index, uid)
    out = waves.copy()
    if valid_frames:
        out[:valid_frames] = waves[:valid_frames] + perturbation_tensor(round_index, uid)[:valid_frames]
    return out, pid
