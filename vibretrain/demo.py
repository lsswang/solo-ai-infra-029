"""端到端验收演示（不跑性能基准，秒级完成）。

覆盖任务书全部对照：
1) 三种工作拓扑（分片迁移 / 乱序重送+重启 / 断电续跑）与单进程参考逐项一致；
2) 跨进程同号、零有效帧、断电（已消费未可见）三个对照；
3) 同轮扰动与复核输出逐条一致，下一轮至少两个标样输入变化；
4) 更正标样只影响有资格的新轮次，历史复核仍返回当时事实；
5) 仅登记/损坏不出训练凭条，真正消费一次才归账一次。
"""

from __future__ import annotations

import numpy as np

from .config import (
    ATOL,
    CORRECTED_ID,
    CORRUPTED_ID,
    CRASH_ID,
    CRASH_ROUND,
    CROSS_PROCESS_ID,
    ROUNDS,
    ZERO_FRAME_IDS,
)
from .evidence import EvidenceStore
from .pipeline import build_round_payload, run_pipeline
from .perturbation import perturbation_id
from .reference import build_reference_store, compare_stores
from .review import review
from .samples import correct_sample, generate_base_samples
from .training import replay_input


def _reference_root() -> str:
    base = generate_base_samples()
    corrected = correct_sample(base[CORRECTED_ID], np.random.default_rng(909))
    payloads = {r: build_round_payload(r, base, corrected) for r in range(ROUNDS)}
    return build_reference_store(payloads)


def main() -> int:
    ref_root = _reference_root()
    results = {t: run_pipeline(t) for t in ("split", "shuffle", "crash")}

    print("== 1. 参考核对（损失/权重/样件账/重放输入，容差 1e-9） ==")
    for topo, res in results.items():
        rep = compare_stores(ref_root, res.root)
        assert rep.ok, rep.details
        print(f"  {topo:8s} OK  损失最大偏差={rep.max_loss_absdiff:.2e}  "
              f"重放最大偏差={rep.replay_max_absdiff:.2e}  权重封条一致={rep.weight_sha_equal}")

    print("== 2. 同轮扰动标识跨拓扑逐条一致，且与到达顺序无关 ==")
    ref_store = EvidenceStore(ref_root)
    ref_pids = {x["uid"]: x["perturbation_id"] for x in ref_store.list_receipts()}
    for topo, res in results.items():
        store = EvidenceStore(res.root)
        got = {x["uid"]: x["perturbation_id"] for x in store.list_receipts()}
        assert got == ref_pids
    print(f"  {len(ref_pids)} 条收据扰动标识在 ref/split/shuffle/crash 四路完全一致")

    print("== 3. 跨进程同号、零有效帧、损坏、仅登记的归账口径 ==")
    work = EvidenceStore(results["shuffle"].root)
    registry = work.list_registry()
    receipts = work.receipt_uids()
    # 跨进程同号：同轮只有一个 uid、一份登记、至多一张凭条
    cross_regs = [r for r in registry if r["sid"] == CROSS_PROCESS_ID]
    for r in range(ROUNDS):
        uids = {x["uid"] for x in cross_regs if x["round_index"] == r}
        assert len(uids) == 1
        assert len(uids & receipts) == 1
    # 零有效帧：每轮登记但被拒，永无凭条
    for sid in ZERO_FRAME_IDS:
        recs = [r for r in registry if r["sid"] == sid]
        assert recs and all(not r["accepted"] and r["reject_reason"] == "zero_valid_frames"
                            for r in recs)
        assert not any(r["uid"] in receipts for r in recs)
    # 损坏：封条比对失败，不出训练凭条
    bad = [r for r in registry if r["sid"] == CORRUPTED_ID]
    assert all(not r["accepted"] and r["reject_reason"] == "checksum_mismatch" for r in bad)
    assert not any(r["uid"] in receipts for r in bad)
    # 仅登记：被接受但未被选批消费的身份也不得有凭条
    accepted_not_consumed = work.accepted_uids(0) - set(
        work.read_manifest(0)["consumed_uids"])
    assert accepted_not_consumed and not (accepted_not_consumed & receipts)
    print(f"  跨进程同号去重通过；零帧 {len(ZERO_FRAME_IDS)} 个、损坏 1 个均无凭条；"
          f"仅登记未消费 {len(accepted_not_consumed)} 个无凭条")

    print("== 4. 断电窗口：已消费有凭条、复核当时不可见，恢复后可见且事实不变 ==")
    crash_res = results["crash"]
    fact_before = crash_res.pre_recovery_fact
    assert fact_before["receipt"] is True
    assert fact_before["visible_to_review"] is False
    after = review(crash_res.root, CRASH_ROUND, CRASH_ID)
    assert after.visible_to_review is True
    assert after.perturbation_id == fact_before["perturbation_id"]
    assert after.replay_sha256 == fact_before["replay_sha256"]
    print(f"  恢复身份 {len(crash_res.recovery['recovered'])} 个，"
          f"恢复耗时 {crash_res.recovery['elapsed_seconds']*1000:.3f} ms，"
          "恢复前后扰动标识与重放封条不变")

    print("== 5. 更正标样：只改变有资格的新轮次，历史复核保持当时事实 ==")
    store = EvidenceStore(results["split"].root)
    old = review(store.root, 0, CORRECTED_ID)
    new = review(store.root, 1, CORRECTED_ID)
    assert old.version == 1 and new.version == 2
    assert old.uid != new.uid and old.perturbation_id != new.perturbation_id
    old_again = review(store.root, 0, CORRECTED_ID)   # 历史轮次复核重放
    assert old_again.replay_sha256 == old.replay_sha256
    print(f"  {CORRECTED_ID}: r0 用 v1（{old.uid[:8]}…），r1 起用 v2（{new.uid[:8]}…），"
          "历史 r0 复核事实不变")

    print("== 6. 下一轮换扰动：至少两个标样的实际训练输入发生可验证变化 ==")
    changed = []
    for rc0 in ref_store.list_receipts():
        if rc0["round_index"] != 0:
            continue
        sid = rc0["sid"]
        r1 = review(ref_store.root, 1, sid)
        if not r1.receipt:
            continue
        x0 = replay_input(ref_store, 0, rc0["uid"])
        x1 = replay_input(ref_store, 1, r1.uid)
        if perturbation_id(0, rc0["uid"]) != perturbation_id(1, r1.uid) and not np.allclose(
                x0, x1, atol=ATOL):
            changed.append(sid)
    assert len(changed) >= 2
    print(f"  r0→r1 共 {len(changed)} 个标样输入变化（示例 {changed[:4]}），"
          "扰动标识同步改变")

    print("== 7. 复核输出在不同进程拓扑下逐条一致 ==")
    for sid in (CROSS_PROCESS_ID, CORRECTED_ID, "S001"):
        facts = []
        for topo, res in results.items():
            f = review(res.root, 0, sid)
            facts.append((f.perturbation_id, f.replay_sha256, f.receipt))
        assert len(set(facts)) == 1
    print("  抽样标样的扰动标识、重放封条、凭条状态在三路拓扑完全一致")

    print("\n全部验收通过。")
    print(f"证据总字节（split 拓扑）：{EvidenceStore(results['split'].root).evidence_bytes()} B")
    print("工作进程峰值常驻内存合计（同时存活两个）："
          f"PSS {results['split'].worker_peak_pss_kb * 1024} B / "
          f"RSS 上界 {results['split'].worker_peak_rss_kb * 1024} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
