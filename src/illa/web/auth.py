"""Web 鉴权与防暴破模块：密码读取环境变量 ILLA_WEB_PASSWORD。"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path
from threading import Lock

COOKIE = "illap"
COOKIE_TTL = 30 * 24 * 3600
FAIL_LIMIT = 5
FAIL_WINDOW = 60

_fails: dict[str, list[float]] = {}
_lock = Lock()
_key_cache: dict[Path, bytes] = {}


def web_password() -> str:
    return (os.environ.get("ILLA_WEB_PASSWORD") or "").strip()


def is_public_mode() -> bool:
    return os.environ.get("ILLA_WEB_PUBLIC", "").strip() == "1"


def _secret_key(data_dir: Path) -> bytes:
    sec_file = data_dir / ".web_secret"
    with _lock:
        if sec_file in _key_cache:
            return _key_cache[sec_file]
        if sec_file.is_file():
            raw = sec_file.read_bytes()
        else:
            sec_file.parent.mkdir(parents=True, exist_ok=True)
            raw = secrets.token_bytes(32)
            sec_file.write_bytes(raw)
            try:
                sec_file.chmod(0o600)
            except OSError:
                pass
        _key_cache[sec_file] = raw
        return raw


def _sig(data_dir: Path, exp: str) -> str:
    material = _secret_key(data_dir) + web_password().encode("utf-8")
    return hmac.new(material, exp.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def make_cookie(data_dir: Path, now: float | None = None) -> str:
    exp = str(int((now or time.time()) + COOKIE_TTL))
    return f"{exp}.{_sig(data_dir, exp)}"


def check_cookie(data_dir: Path, value: str | None) -> bool:
    if is_public_mode():
        return True
    if not value or "." not in value:
        return False
    exp, _, sig = value.partition(".")
    if not exp.isdigit() or int(exp) < time.time():
        return False
    return hmac.compare_digest(sig, _sig(data_dir, exp))


def _prune_fails(now: float) -> None:
    expired = [k for k, hits in _fails.items() if not any(now - t < FAIL_WINDOW for t in hits)]
    for k in expired:
        _fails.pop(k, None)
    if len(_fails) > 500:
        # 优先淘汰未达到锁定阈值的条目，防止恶意刷大量新 IP 把已锁定 IP 挤出表外
        unlocked = [k for k, hits in _fails.items() if len(hits) < FAIL_LIMIT]
        for k in unlocked[: len(_fails) - 500]:
            _fails.pop(k, None)
    if len(_fails) > 2000:
        # 硬容量上限：按最老活跃时间淘汰，防止分布式 IP 刷满锁定态导致内存无限增长
        oldest = sorted(_fails.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
        for k, _ in oldest[: len(_fails) - 2000]:
            _fails.pop(k, None)


def locked(ip: str) -> bool:
    now = time.time()
    with _lock:
        _prune_fails(now)
        hits = [t for t in (_fails.get(ip) or []) if now - t < FAIL_WINDOW]
        if hits:
            _fails[ip] = hits
        else:
            _fails.pop(ip, None)
        return len(hits) >= FAIL_LIMIT


def record_fail(ip: str) -> int:
    now = time.time()
    with _lock:
        _prune_fails(now)
        hits = [t for t in (_fails.get(ip) or []) if now - t < FAIL_WINDOW]
        hits.append(now)
        _fails[ip] = hits
        return len(hits)


def clear_fail(ip: str) -> None:
    with _lock:
        _fails.pop(ip, None)
