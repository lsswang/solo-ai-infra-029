"""独立复核入口（只读证据目录，不参与训练、不持有随机状态）。

用法：
  python -m vibretrain.review <证据目录> <轮次> <标样号> [--version N]

输出当时训练输入的事实：有效使用身份、扰动标识、是否复核可见、
是否真正参与训练（凭条）、重放输入封条；历史轮次按当时版本原样返回。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np

from .evidence import EvidenceStore
from .hashing import bytes_sha256
from .perturbation import perturbation_id
from .samples import usage_identity
from .training import replay_input


@dataclass
class ReviewFact:
    round_index: int
    sid: str
    version: int
    uid: str
    perturbation_id: str
    valid_frames: int
    accepted: bool
    reject_reason: str
    visible_to_review: bool
    receipt: bool                 # 真正消费一次才为 True
    batch_index: int | None
    replay_sha256: str
    note: str


def review(store_root: str, round_index: int, sid: str,
           version: int | None = None) -> ReviewFact:
    store = EvidenceStore(store_root)
    registry = store.list_registry()
    candidates = [r for r in registry
                  if r["round_index"] == round_index and r["sid"] == sid]
    if version is not None:
        candidates = [r for r in candidates if r["version"] == version]
    if not candidates:
        raise KeyError(f"轮次 {round_index} 无标样 {sid} 的登记事实")
    rec = sorted(candidates, key=lambda r: r["version"])[-1]

    uid = rec["uid"]
    assert uid == usage_identity(round_index, sid, rec["version"])
    visible = uid in store.visible_uids(round_index)
    receipts = {x["uid"]: x for x in store.list_receipts()}
    receipt = receipts.get(uid)

    note = ""
    if not rec["accepted"]:
        note = f"登记但被拒（{rec['reject_reason']}），无训练凭条"
    elif not visible:
        note = "断电点：训练已消费但复核尚不可见，历史事实保留"
    elif receipt is None:
        note = "仅登记/可见，未被本轮选批消费，不出训练凭条"

    replay_sha = ""
    if rec["accepted"]:
        x = replay_input(store, round_index, uid)
        replay_sha = bytes_sha256(np.ascontiguousarray(x).tobytes())
        # 扰动标识必须与收据一致（若有收据）
        expect = perturbation_id(round_index, uid)
        if receipt is not None:
            assert receipt["perturbation_id"] == expect

    return ReviewFact(
        round_index=round_index, sid=sid, version=rec["version"], uid=uid,
        perturbation_id=perturbation_id(round_index, uid),
        valid_frames=rec["valid_frames"], accepted=rec["accepted"],
        reject_reason=rec["reject_reason"], visible_to_review=visible,
        receipt=receipt is not None,
        batch_index=None if receipt is None else receipt["batch_index"],
        replay_sha256=replay_sha, note=note,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="振动标样独立复核入口")
    ap.add_argument("store", help="证据目录")
    ap.add_argument("round_index", type=int)
    ap.add_argument("sid")
    ap.add_argument("--version", type=int, default=None)
    args = ap.parse_args(argv)
    fact = review(args.store, args.round_index, args.sid, args.version)
    print(json.dumps(asdict(fact), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
