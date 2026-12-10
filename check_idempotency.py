"""验证同一证据目录上重复调用训练的归账保护。"""

import tempfile

import numpy as np
import torch

from vibretrain.config import CORRECTED_ID, LR, ROUNDS
from vibretrain.evidence import EvidenceStore
from vibretrain.model import build_model
from vibretrain.pipeline import run_pipeline
from vibretrain.samples import correct_sample, generate_base_samples

if __name__ == "__main__":
    root = tempfile.mkdtemp(prefix="vibre_idem_")
    res = run_pipeline("split", root)
    store = EvidenceStore(root)
    n_before = len(store.list_receipts())

    # 试图在已归账的证据目录上对 r0 再训练一轮：重复 uid 必须被拒绝
    model = build_model()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    from vibretrain.training import train_round
    try:
        train_round(model, opt, store, 0)
        raise SystemExit("失败：重复归账未被拦截")
    except RuntimeError as exc:
        print("重复归账已拦截:", exc)

    n_after = len(store.list_receipts())
    assert n_before == n_after == ROUNDS * 6 * 16
    print(f"收据数保持 {n_after}，归账一次口径成立")
