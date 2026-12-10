"""任务书逐条验收测试。"""

import numpy as np
import pytest

from vibretrain.config import (
    ATOL,
    CORRECTED_ID,
    CORRECT_ELIGIBLE_ROUND,
    CORRUPTED_ID,
    CRASH_ID,
    CRASH_ROUND,
    CROSS_PROCESS_ID,
    MEMORY_BUDGET_BYTES,
    ROUNDS,
    TIME_BUDGET_SECONDS,
    ZERO_FRAME_IDS,
)
from vibretrain.evidence import EvidenceStore
from vibretrain.pipeline import build_round_payload, run_pipeline
from vibretrain.perturbation import perturbation_id
from vibretrain.reference import build_reference_store, compare_stores
from vibretrain.review import review
from vibretrain.samples import correct_sample, generate_base_samples, usage_identity
from vibretrain.training import replay_input

TOPOS = ("split", "shuffle", "crash")


@pytest.fixture(scope="module")
def ref_store_root():
    base = generate_base_samples()
    corrected = correct_sample(base[CORRECTED_ID], np.random.default_rng(909))
    payloads = {r: build_round_payload(r, base, corrected) for r in range(ROUNDS)}
    return build_reference_store(payloads)


@pytest.fixture(scope="module")
def pipelines(tmp_path_factory):
    roots = {}
    for topo in TOPOS:
        root = str(tmp_path_factory.mktemp(topo))
        roots[topo] = run_pipeline(topo, root)
    return roots


def test_reference_matches_within_tolerance(ref_store_root, pipelines):
    """损失、权重、样件账、重放输入与参考绝对偏差 ≤ 1e-9。"""
    for topo, res in pipelines.items():
        rep = compare_stores(ref_store_root, res.root)
        assert rep.ok, rep.details
        assert rep.max_loss_absdiff <= ATOL
        assert rep.replay_max_absdiff <= ATOL
        assert rep.weight_sha_equal and rep.ledger_equal


def test_same_perturbation_id_across_processes(ref_store_root, pipelines):
    """同轮同身份的扰动标识与进程、顺序、重启无关。"""
    ref_pids = {x["uid"]: x["perturbation_id"]
                for x in EvidenceStore(ref_store_root).list_receipts()}
    assert len(ref_pids) == ROUNDS * 6 * 16
    for res in pipelines.values():
        got = {x["uid"]: x["perturbation_id"]
               for x in EvidenceStore(res.root).list_receipts()}
        assert got == ref_pids


def test_perturbation_is_identity_bound_and_reproducible():
    """扰动只由 (轮次, uid) 决定，两次派生逐位相同，跨轮不同。"""
    uid = usage_identity(0, "S001", 1)
    a = perturbation_id(0, uid)
    b = perturbation_id(0, uid)
    assert a == b
    assert perturbation_id(1, usage_identity(1, "S001", 1)) != a


def test_cross_process_duplicate_single_identity(pipelines):
    """跨进程同号重送：每轮一个 uid、一份登记、一张凭条。"""
    store = EvidenceStore(pipelines["shuffle"].root)
    regs = [r for r in store.list_registry() if r["sid"] == CROSS_PROCESS_ID]
    receipts = store.receipt_uids()
    for r in range(ROUNDS):
        uids = {x["uid"] for x in regs if x["round_index"] == r}
        assert len(uids) == 1
        assert len(uids & receipts) == 1


def test_zero_valid_frames_never_receipt(pipelines):
    """零有效帧：登记但被拒，任何轮次都无训练凭条。"""
    for res in pipelines.values():
        store = EvidenceStore(res.root)
        receipts = store.receipt_uids()
        for sid in ZERO_FRAME_IDS:
            recs = [r for r in store.list_registry() if r["sid"] == sid]
            assert recs
            assert all(not r["accepted"]
                       and r["reject_reason"] == "zero_valid_frames" for r in recs)
            assert not any(r["uid"] in receipts for r in recs)


def test_corrupted_input_never_receipt(pipelines):
    """输入损坏：封条比对失败，不出训练凭条。"""
    for res in pipelines.values():
        store = EvidenceStore(res.root)
        recs = [r for r in store.list_registry() if r["sid"] == CORRUPTED_ID]
        assert all(not r["accepted"]
                   and r["reject_reason"] == "checksum_mismatch" for r in recs)
        assert not any(r["uid"] in store.receipt_uids() for r in recs)


def test_registered_but_not_consumed_has_no_receipt(pipelines):
    """仅登记/可见但未被选批消费，不得出现训练凭条。"""
    store = EvidenceStore(pipelines["split"].root)
    leftover = store.accepted_uids(0) - set(store.read_manifest(0)["consumed_uids"])
    assert leftover and not (leftover & store.receipt_uids())


def test_consumed_once_credited_once(pipelines):
    """真正消费一次才归账一次：收据 uid 全局唯一、数量与清单一致。"""
    for res in pipelines.values():
        store = EvidenceStore(res.root)
        uids = [x["uid"] for x in store.list_receipts()]
        assert len(uids) == len(set(uids))
        for r in range(ROUNDS):
            assert store.read_manifest(r)["n_consumed"] == 6 * 16


def test_crash_consumed_but_not_visible_then_recovered(pipelines):
    """断电窗口：训练已消费有凭条、复核当时不可见；恢复后可见且事实不变。"""
    res = pipelines["crash"]
    before = res.pre_recovery_fact
    assert before["receipt"] is True
    assert before["visible_to_review"] is False
    assert len(res.recovery["recovered"]) == 1
    after = review(res.root, CRASH_ROUND, CRASH_ID)
    assert after.visible_to_review is True
    assert after.perturbation_id == before["perturbation_id"]
    assert after.replay_sha256 == before["replay_sha256"]


def test_correction_only_affects_eligible_rounds(pipelines):
    """更正标样：新轮次换版本换身份换扰动，历史轮次复核仍返回当时事实。"""
    store_root = pipelines["split"].root
    old = review(store_root, 0, CORRECTED_ID)
    new = review(store_root, CORRECT_ELIGIBLE_ROUND, CORRECTED_ID)
    assert old.version == 1 and new.version == 2
    assert old.uid != new.uid
    assert old.perturbation_id != new.perturbation_id
    again = review(store_root, 0, CORRECTED_ID)
    assert again.replay_sha256 == old.replay_sha256


def test_next_round_changes_at_least_two_inputs(ref_store_root):
    """下一轮换扰动：至少两个标样实际训练输入可验证变化。"""
    store = EvidenceStore(ref_store_root)
    changed = 0
    for rc0 in store.list_receipts():
        if rc0["round_index"] != 0:
            continue
        f1 = review(store.root, 1, rc0["sid"])
        if not f1.receipt:
            continue
        x0 = replay_input(store, 0, rc0["uid"])
        x1 = replay_input(store, 1, f1.uid)
        if not np.allclose(x0, x1, atol=ATOL):
            changed += 1
    assert changed >= 2


def test_review_facts_identical_across_topologies(pipelines):
    """复核输出（扰动标识、重放封条、凭条状态）跨拓扑逐条一致。"""
    for sid, r in ((CROSS_PROCESS_ID, 0), (CORRECTED_ID, 0), ("S001", 2)):
        seen = set()
        for res in pipelines.values():
            f = review(res.root, r, sid)
            seen.add((f.perturbation_id, f.replay_sha256, f.receipt))
        assert len(seen) == 1


def test_memory_budget(pipelines):
    """工作进程峰值常驻内存合计 ≤ 1 GiB（PSS 口径，RSS 上界也报告）。"""
    for res in pipelines.values():
        assert res.worker_peak_pss_kb * 1024 <= MEMORY_BUDGET_BYTES
        assert res.worker_peak_rss_kb * 1024 <= MEMORY_BUDGET_BYTES


def test_benchmark_time_budget():
    """预热 + 三遍，中间一档训练加凭条复查 ≤ 18s。"""
    from vibretrain.benchmark import benchmark

    rep = benchmark("split")
    assert rep.within_time_budget
    assert rep.middle_seconds <= TIME_BUDGET_SECONDS
    assert rep.within_memory_budget
    assert rep.recovery_seconds is not None and rep.recovery_n >= 1
    assert rep.evidence_bytes > 0
    assert rep.receipt_review_max_absdiff <= ATOL
