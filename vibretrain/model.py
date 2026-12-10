"""固定结构的小型故障等级 MLP，全程双精度。"""

from __future__ import annotations

import torch
from torch import nn

from .config import HIDDEN, MAX_FRAMES, N_CHANNELS, N_CLASSES, SEED_BASE


class FaultMLP(nn.Module):
    """展平 → 隐层 tanh → 故障等级 logits。"""

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(MAX_FRAMES * N_CHANNELS, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, N_CLASSES)
        self.to(torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(self.flatten(x))))


def build_model() -> FaultMLP:
    """固定种子初始化：参考实现与各工作进程权重起点逐位相同。"""
    model = FaultMLP()
    g = torch.Generator().manual_seed(SEED_BASE + 1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64))
    return model


def weight_sha256(model: nn.Module) -> str:
    """权重封条：按参数名排序后拼接字节做 SHA-256。"""
    import hashlib

    h = hashlib.sha256()
    for name in sorted(dict(model.named_parameters()).keys()):
        h.update(name.encode())
        h.update(model.get_parameter(name).detach().cpu().numpy().tobytes())
    return h.hexdigest()


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def max_weight_absdiff(a: nn.Module, b: nn.Module) -> float:
    """两套权重之间的最大绝对偏差（对照 1e-9 容差）。"""
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    assert pa.keys() == pb.keys()
    return max(float((pa[k] - pb[k]).abs().max()) for k in pa)
