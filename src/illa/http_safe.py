"""安全 HTTP 出网模块：全量内网/CGNAT(100.64.0.0/10)拦截、连后 peername 核验、跨源剥头与 Referer 注入。"""

from __future__ import annotations

import atexit
from http.cookiejar import CookieJar
import ipaddress
import os
import socket
import threading
import time
from urllib.parse import urljoin, urlparse

import httpx


class _NoOpCookieJar(CookieJar):
    """无状态 CookieJar：禁止共享 httpx.Client 跨请求/跨源保存或发送 Set-Cookie。"""

    def extract_cookies(self, response, request) -> None:  # type: ignore[override]
        return None

    def set_cookie(self, cookie) -> None:  # type: ignore[override]
        return None


_HTTP_CLIENTS_LOCK = threading.Lock()
_HTTP_CLIENTS: dict[bool, httpx.Client] = {}


def _get_http_client(use_proxy: bool) -> httpx.Client:
    with _HTTP_CLIENTS_LOCK:
        client = _HTTP_CLIENTS.get(use_proxy)
        if client is None or client.is_closed:
            client = httpx.Client(
                follow_redirects=False,
                trust_env=use_proxy,
                cookies=httpx.Cookies(_NoOpCookieJar()),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0),
            )
            _HTTP_CLIENTS[use_proxy] = client
        return client


@atexit.register
def _close_http_clients() -> None:
    with _HTTP_CLIENTS_LOCK:
        for client in _HTTP_CLIENTS.values():
            if not client.is_closed:
                try:
                    client.close()
                except Exception:
                    pass
        _HTTP_CLIENTS.clear()


def _allow_private_fetch() -> bool:
    return os.environ.get("ILLA_ALLOW_PRIVATE_FETCH", "").strip() == "1"


def _use_env_proxy() -> bool:
    return os.environ.get("ILLA_USE_ENV_PROXY", "").strip() == "1"


def safe_http_url(url: str | None) -> str | None:
    if not url:
        return None
    u = url.strip()
    if not u:
        return None
    parsed = urlparse(u)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return u
    return None


_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in _NAT64_PREFIX:
            return False
    # is_global 自动拦截私网、回环、链路本地、保留段及 100.64.0.0/10 (Tailscale/CGNAT)
    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_private
        and not ip.is_reserved
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_unspecified
    )


def resolve_safe_ips(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None)
    if not infos:
        raise ValueError(f"DNS lookup empty for {host}")
    ips = [str(info[4][0]) for info in infos]
    for ip_s in ips:
        if not is_public_ip(ip_s):
            raise ValueError(f"blocked non-public ip {ip_s} for {host}")
    return ips


ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/avif",
    "image/bmp",
    "image/x-icon",
    "image/vnd.microsoft.icon",
})


def is_safe_public_url(url: str | None) -> bool:
    u = safe_http_url(url)
    if not u:
        return False
    if _allow_private_fetch():
        return True
    try:
        parsed = urlparse(u)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host or host in ("localhost", "host.docker.internal"):
            return False
        # 支持公网 IPv4 / IPv6 字面量直连；普通域名拒绝无点单标签内网名
        try:
            ipaddress.ip_address(host)
            return is_public_ip(host)
        except ValueError:
            if "." not in host:
                return False
        resolve_safe_ips(host)
        return True
    except Exception:
        return False


def _safe_origin_referer(parsed) -> str:
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}/"


def safe_http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    total_timeout: float | None = None,
    max_bytes: int = 12 * 1024 * 1024,
    max_redirects: int = 5,
    require_image: bool = False,
    allow_cross_origin_redirect: bool = True,
) -> tuple[str, int, dict[str, str], bytes]:
    """统一安全 GET：拦截私网与 CGNAT、连后 peername 核验、跨源剥离敏感头、总超时与流式限制体大小。"""
    current = (url or "").strip()
    p_orig = urlparse(current)
    orig_origin = (p_orig.scheme.lower(), p_orig.netloc.lower())
    use_proxy = _use_env_proxy()
    budget = total_timeout if (total_timeout is not None and total_timeout > 0) else max(timeout * 3.0, 60.0)
    deadline = time.monotonic() + budget

    client = _get_http_client(use_proxy)
    for _ in range(max_redirects + 1):
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"HTTP total timeout exceeded ({budget:.1f}s)")
        if not is_safe_public_url(current):
            raise ValueError(f"blocked unsafe url: {current}")
        p_cur = urlparse(current)
        cur_origin = (p_cur.scheme.lower(), p_cur.netloc.lower())
        if not allow_cross_origin_redirect and cur_origin != orig_origin:
            raise ValueError("blocked cross-origin redirect")
        req_headers = dict(headers or {})
        if cur_origin != orig_origin:
            for sens in ("authorization", "cookie", "x-api-key"):
                for k in list(req_headers):
                    if k.lower() == sens:
                        req_headers.pop(k)
        if require_image and not any(k.lower() == "referer" for k in req_headers):
            req_headers["Referer"] = _safe_origin_referer(p_cur)

        hop_timeout = min(timeout, rem)
        with client.stream("GET", current, headers=req_headers, timeout=hop_timeout) as resp:
            if not _allow_private_fetch() and not use_proxy:
                net_stream = resp.extensions.get("network_stream")
                peer = None
                if net_stream is not None:
                    # httpcore 1.x 只暴露 server_addr；旧版本/其他实现用 peername。两者都试，保持向后兼容。
                    for info_key in ("server_addr", "peername"):
                        candidate = net_stream.get_extra_info(info_key)
                        if isinstance(candidate, tuple) and candidate:
                            peer = candidate
                            break
                if not (isinstance(peer, tuple) and peer):
                    raise ValueError("unable to verify peer ip")
                if not is_public_ip(str(peer[0])):
                    raise ValueError(f"blocked non-public peer ip: {peer[0]}")
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    raise ValueError("redirect without location")
                current = urljoin(current, loc)
                continue
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            if resp.status_code >= 400:
                return str(resp.url), resp.status_code, resp_headers, b""
            if require_image:
                mime = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if mime not in ALLOWED_IMAGE_MIME_TYPES:
                    raise ValueError(f"unsupported image content-type: {mime or 'empty'}")
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"HTTP total timeout exceeded ({budget:.1f}s)")
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"response too large (> {max_bytes} bytes)")
                chunks.append(chunk)
            return str(resp.url), resp.status_code, resp_headers, b"".join(chunks)
    raise ValueError("too many redirects")
