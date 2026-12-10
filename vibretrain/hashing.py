"""确定性哈希：全程不使用 Python 的随机化 hash()/str() 浮点格式。

任何进程（含独立复核入口）在同一 (轮次, 身份) 上必须得到同一串字节，
这是“换进程不换扰动、重放与当时一致”的根。
"""

import hashlib


def digest(*parts: object) -> str:
    """对若干字段做稳定拼接后取 BLAKE2b 十六进制摘要。"""
    joined = "|".join(str(p) for p in parts).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=16).hexdigest()


def digest_int(*parts: object, modulus: int) -> int:
    """把摘要均匀映射到 [0, modulus) 的确定性整数。"""
    return int(digest(*parts), 16) % modulus


def bytes_sha256(data: bytes) -> str:
    """原始输入字节的 SHA-256（损坏检测与证据封条）。"""
    return hashlib.sha256(data).hexdigest()
