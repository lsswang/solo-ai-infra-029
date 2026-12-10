"""证据目录：登记、原始字节、WAL、训练收据、轮次清单。

归账口径（任务书）：
- registry/raw 只代表“登记”，不产生任何训练凭条；
- 零有效帧、封条损坏只登记为被拒，不产生使用身份；
- receipts 由训练侧在真正消费一次后追加，一 uid 一条，重复消费被拒绝；
- 全部写入为原子替换或 O_APPEND 追加，支持两个工作进程并发与续跑。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from .config import (
    FN_RECEIPTS,
    FN_REGISTRY,
    FN_WAL,
    RAW_DIR,
)
from .hashing import bytes_sha256


def _atomic_write(path: str, payload: bytes) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append(path: str, record: dict[str, Any]) -> None:
    # O_APPEND 保证单行写入在本机 POSIX 上原子交错，不被另一进程截断
    line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass(frozen=True)
class RegistryRecord:
    sid: str
    version: int
    label: int
    valid_frames: int
    round_index: int
    uid: str
    raw_file: str
    raw_sha256: str
    accepted: bool
    reject_reason: str          # "" / "zero_valid_frames" / "checksum_mismatch"
    pid: int


@dataclass(frozen=True)
class WalEvent:
    seq: int
    round_index: int
    uid: str
    sid: str
    phase: str                  # ingested / visible
    pid: int


@dataclass(frozen=True)
class Receipt:
    round_index: int
    uid: str
    sid: str
    version: int
    label: int
    perturbation_id: str
    batch_index: int
    position: int               # 批内位置
    loss_after: float
    weight_sha256_after: str
    pid: int


class EvidenceStore:
    """证据目录句柄；两个工作进程可各自打开同一目录。"""

    def __init__(self, root: str) -> None:
        self.root = root
        os.makedirs(os.path.join(root, RAW_DIR), exist_ok=True)
        self.registry_path = os.path.join(root, FN_REGISTRY)
        self.wal_path = os.path.join(root, FN_WAL)
        self.receipts_path = os.path.join(root, FN_RECEIPTS)
        for p in (self.registry_path, self.wal_path, self.receipts_path):
            if not os.path.exists(p):
                open(p, "ab").close()

    # ---------- 原始字节与登记 ----------
    def raw_path(self, uid: str) -> str:
        return os.path.join(self.root, RAW_DIR, f"{uid}.bin")

    def write_raw(self, uid: str, raw: bytes) -> str:
        path = self.raw_path(uid)
        if not os.path.exists(path):
            _atomic_write(path, raw)
        return path

    def read_raw(self, uid: str) -> bytes:
        with open(self.raw_path(uid), "rb") as fh:
            return fh.read()

    def append_registry(self, rec: RegistryRecord) -> None:
        _append(self.registry_path, asdict(rec))

    def list_registry(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.registry_path)

    def accepted_uids(self, round_index: int) -> set[str]:
        return {r["uid"] for r in self.list_registry()
                if r["round_index"] == round_index and r["accepted"]}

    # ---------- WAL（断电/续跑协议） ----------
    def append_wal(self, ev: WalEvent) -> None:
        _append(self.wal_path, asdict(ev))

    def list_wal(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.wal_path)

    def visible_uids(self, round_index: int) -> set[str]:
        """复核可见集合：WAL 中已写 visible 的 uid。"""
        seen: set[str] = set()
        for ev in self.list_wal():
            if ev["round_index"] == round_index and ev["phase"] == "visible":
                seen.add(ev["uid"])
        return seen

    # ---------- 训练收据（归账） ----------
    def append_receipt(self, rec: Receipt) -> bool:
        """真正消费一次才允许追加；同 uid 重复归账返回 False。"""
        existing = {r["uid"] for r in self.list_receipts()}
        if rec.uid in existing:
            return False
        _append(self.receipts_path, asdict(rec))
        return True

    def list_receipts(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.receipts_path)

    def receipt_uids(self) -> set[str]:
        return {r["uid"] for r in self.list_receipts()}

    # ---------- 轮次清单 ----------
    def write_manifest(self, round_index: int, manifest: dict[str, Any]) -> None:
        path = os.path.join(self.root, f"manifest_r{round_index}.json")
        _atomic_write(path, json.dumps(manifest, sort_keys=True, indent=1).encode())

    def read_manifest(self, round_index: int) -> dict[str, Any]:
        path = os.path.join(self.root, f"manifest_r{round_index}.json")
        with open(path, "rb") as fh:
            return json.loads(fh.read())

    # ---------- 证据体积 ----------
    def evidence_bytes(self) -> int:
        total = 0
        for dirpath, _dirs, files in os.walk(self.root):
            for name in files:
                total += os.path.getsize(os.path.join(dirpath, name))
        return total

    def verify_raw_seal(self, rec: dict[str, Any]) -> bool:
        """复核侧重新校验原始字节封条。"""
        with open(os.path.join(self.root, rec["raw_file"]), "rb") as fh:
            return bytes_sha256(fh.read()) == rec["raw_sha256"]
