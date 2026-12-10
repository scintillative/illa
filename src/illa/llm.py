"""OpenAI 兼容 SSE 流式大模型调用与通用 Embedding 客户端。"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.cookiejar import CookieJar
import json
import random
import re
import sys
import threading
import time
import uuid
from typing import Any

import httpx
import numpy as np

from illa.config import LLMProvider, Settings


class _NoOpCookieJar(CookieJar):
    def extract_cookies(self, response, request) -> None:  # type: ignore[override]
        return None

    def set_cookie(self, cookie) -> None:  # type: ignore[override]
        return None


# 进程内记录不被支持的扩展参数（线程安全，避免每次请求先白撞一次 HTTP 400）
_UNSUPPORTED_LOCK = threading.Lock()
_UNSUPPORTED_PARAMS: dict[tuple[str, str], set[str]] = {}
_EMBED_NO_DIM: set[tuple[str, str]] = set()

# 进程内记录已配额耗尽/鉴权失效的通道，避免后续请求反复撞墙
_PROVIDER_STATE_LOCK = threading.Lock()
_EXHAUSTED_PROVIDERS: dict[tuple[str, str], tuple[str, str]] = {}  # key -> (kind: "quota"|"auth", msg)


def _provider_key(provider: LLMProvider) -> tuple[str, str]:
    key_hash = hashlib.sha256(provider.api_key.encode("utf-8")).hexdigest()[:16]
    return (provider.base_url, key_hash)


def reset_provider_states() -> None:
    """清空进程内通道熔断状态（主要用于测试或长生命周期手动重置）。"""
    with _PROVIDER_STATE_LOCK:
        _EXHAUSTED_PROVIDERS.clear()

_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENT: httpx.Client | None = None

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*", flags=re.DOTALL | re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^```(?:json|[a-zA-Z0-9_-]+)?\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```$")


def _get_shared_client() -> httpx.Client:
    global _SHARED_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_CLIENT is None or _SHARED_CLIENT.is_closed:
            _SHARED_CLIENT = httpx.Client(
                cookies=httpx.Cookies(_NoOpCookieJar()),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=30.0),
            )
        return _SHARED_CLIENT


@atexit.register
def _close_shared_client() -> None:
    global _SHARED_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_CLIENT is not None and not _SHARED_CLIENT.is_closed:
            try:
                _SHARED_CLIENT.close()
            except Exception:
                pass
            _SHARED_CLIENT = None


class LLMError(RuntimeError):
    pass


class QuotaExhaustedError(LLMError):
    """上游返回账号/周期配额耗尽，重试无效，应立刻熔断本轮后续 LLM 请求。"""

    pass


class _ProviderAuthError(LLMError):
    """单个通道返回 401/403 鉴权失效，进程内熔断该通道并允许回退下一通道。"""

    pass


_QUOTA_ERROR_KEYWORDS = (
    "usage limit",
    "quota",
    "insufficient_quota",
    "billing",
    "credit",
    "weekly",
    "monthly",
    "plan limit",
    "resets in",
)


def _is_quota_exhausted(status_code: int, msg: str, resp: httpx.Response | None = None) -> bool:
    if status_code == 402:
        return True
    if status_code != 429:
        return False
    low = (msg or "").lower()
    if any(k in low for k in _QUOTA_ERROR_KEYWORDS):
        return True
    if resp is not None:
        ra = (resp.headers.get("retry-after") or "").strip()
        if ra:
            try:
                if float(ra) > 300.0:
                    return True
            except ValueError:
                pass
    return False


def _retry_delay(base_seconds: float, resp: httpx.Response | None = None) -> float:
    if resp is not None:
        ra = (resp.headers.get("retry-after") or "").strip()
        if ra:
            try:
                sec = float(ra)
                if 0 < sec <= 30.0:
                    return sec + random.uniform(0.0, 0.5)
            except ValueError:
                pass
    return base_seconds + random.uniform(0.0, 0.5)


def parse_json_lenient(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    # 先尝试直接解析，避免正文里含字面 <think> 时被误截断
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    s = _THINK_CLOSED_RE.sub("", s).strip()
    if "<think>" in s.lower() and "</think>" not in s.lower():
        s = _THINK_OPEN_RE.sub("", s).strip()
    if s.startswith("```"):
        s = _FENCE_OPEN_RE.sub("", s)
        s = _FENCE_CLOSE_RE.sub("", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start == -1:
        raise ValueError(f"模型未返回有效 JSON 对象: {s[:200]}")
    try:
        obj, _ = json.JSONDecoder().raw_decode(s, start)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    end = s.rfind("}")
    if end <= start:
        raise ValueError(f"模型未返回有效 JSON 对象: {s[:200]}")
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON 顶层非对象")
    return obj


def _extract_http_error(resp: httpx.Response) -> str:
    try:
        raw = resp.read().decode("utf-8", errors="replace")
    except Exception:
        raw = getattr(resp, "text", "")
    try:
        body = json.loads(raw)
        err = body.get("error")
        if isinstance(err, dict):
            return f"HTTP {resp.status_code}: {err.get('message') or err.get('type') or err}"
        if err:
            return f"HTTP {resp.status_code}: {err}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {raw[:220]}"


def _chat_json_single(
    settings: Settings,
    provider: LLMProvider,
    messages: list[dict[str, str]],
    *,
    target_model: str,
    temperature: float,
    reasoning_effort: str | None,
    use_response_format: bool,
    max_transient_retries: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """对单个 LLM 通道执行流式 SSE 请求 + 400 扩展参数自动降级 + 瞬时故障短退避重试。"""
    url = f"{provider.base_url}/chat/completions"
    cache_key = (provider.base_url, target_model)
    with _UNSUPPORTED_LOCK:
        unsupported = set(_UNSUPPORTED_PARAMS.get(cache_key, ()))

    headers: dict[str, str] = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "illa/0.1",
    }
    for k, v in provider.extra_headers.items():
        headers[k] = uuid.uuid4().hex if v == "$UUID" else v

    rf_enabled = use_response_format and ("response_format" not in unsupported)
    re_value = None if ("reasoning_effort" in unsupported) else reasoning_effort
    stripped_here: list[tuple[str, bool]] = []  # (param_name, explicitly_mentioned_in_error)
    transient_retries = 0
    timeout = httpx.Timeout(
        connect=15.0,
        read=settings.chunk_timeout,
        write=30.0,
        pool=15.0,
    )

    client = _get_shared_client()
    for _ in range(5):
        payload: dict[str, Any] = {
            "model": target_model,
            "temperature": temperature,
            "messages": messages,
            "stream": True,
        }
        if rf_enabled:
            payload["response_format"] = {"type": "json_object"}
        if re_value:
            payload["reasoning_effort"] = re_value

        started = time.monotonic()
        try:
            content_parts: list[str] = []
            usage: dict[str, Any] = {}
            with client.stream("POST", url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status_code == 400:
                    msg = _extract_http_error(resp)
                    msg_low = msg.lower()
                    # 优先剥离错误信息明确点名的参数，避免误拉黑另一受支持参数
                    if rf_enabled and "response_format" in msg_low:
                        stripped_here.append(("response_format", True))
                        rf_enabled = False
                        continue
                    if re_value and "reasoning_effort" in msg_low:
                        stripped_here.append(("reasoning_effort", True))
                        re_value = None
                        continue
                    if re_value:
                        stripped_here.append(("reasoning_effort", False))
                        re_value = None
                        continue
                    if rf_enabled:
                        stripped_here.append(("response_format", False))
                        rf_enabled = False
                        continue
                    raise LLMError(msg)
                if resp.status_code in (401, 403):
                    raise _ProviderAuthError(_extract_http_error(resp))
                if resp.status_code == 402:
                    raise QuotaExhaustedError(_extract_http_error(resp))
                if resp.status_code in (429, 500, 502, 503, 504):
                    msg = _extract_http_error(resp)
                    if _is_quota_exhausted(resp.status_code, msg, resp):
                        raise QuotaExhaustedError(msg)
                    if transient_retries < max_transient_retries:
                        transient_retries += 1
                        time.sleep(_retry_delay(3.0 * transient_retries, resp))
                        continue
                    raise LLMError(msg)
                if resp.status_code >= 400:
                    raise LLMError(_extract_http_error(resp))

                def _record_stripped_cache() -> None:
                    if not stripped_here:
                        return
                    to_cache = {name for name, explicit in stripped_here if explicit}
                    if not to_cache:
                        to_cache.add(stripped_here[-1][0])
                    with _UNSUPPORTED_LOCK:
                        _UNSUPPORTED_PARAMS.setdefault(cache_key, set()).update(to_cache)

                ct = (resp.headers.get("content-type") or "").lower()
                if "text/event-stream" not in ct:
                    try:
                        body = json.loads(resp.read().decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise LLMError(f"非流式响应 JSON 解析失败: {exc}") from exc
                    if not isinstance(body, dict):
                        raise LLMError("非流式响应顶层非 JSON 对象")
                    if body.get("error"):
                        raise LLMError(str(body["error"]))
                    _record_stripped_cache()
                    choices = body.get("choices") or []
                    first = choices[0] if choices and isinstance(choices[0], dict) else {}
                    msg_obj = first.get("message") if isinstance(first.get("message"), dict) else {}
                    raw_text = msg_obj.get("content") or ""
                    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                    try:
                        return parse_json_lenient(raw_text), usage
                    except ValueError as exc:
                        raise LLMError(str(exc)) from exc

                for line in resp.iter_lines():
                    if time.monotonic() - started > settings.total_timeout:
                        raise LLMError(f"流式总耗时超过 {settings.total_timeout}s")
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        ev = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("error"):
                        raise LLMError(f"SSE error event: {ev['error']}")
                    if isinstance(ev.get("usage"), dict):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta")
                        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                            content_parts.append(delta["content"])
                _record_stripped_cache()

            full_text = "".join(content_parts)
            try:
                return parse_json_lenient(full_text), usage
            except ValueError as exc:
                raise LLMError(str(exc)) from exc
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if transient_retries < max_transient_retries:
                transient_retries += 1
                time.sleep(_retry_delay(3.0 * transient_retries))
                continue
            raise LLMError(f"请求异常或超时: {exc}") from exc

    raise LLMError("LLM 调用失败，超过最大尝试次数")


def chat_json(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    reasoning_effort: str | None = None,
    use_response_format: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按配置顺位依次请求 LLM 通道，单通道失败或配额耗尽时自动回退下一通道。"""
    providers = settings.llm_providers
    if not providers:
        raise LLMError("未配置 ILLA_LLM_API_KEY")

    default_model = model or settings.llm_model
    quota_errors: list[str] = []
    other_errors: list[str] = []

    for idx, provider in enumerate(providers):
        pkey = _provider_key(provider)
        with _PROVIDER_STATE_LOCK:
            cached = _EXHAUSTED_PROVIDERS.get(pkey)
            has_more = any(
                _provider_key(p) not in _EXHAUSTED_PROVIDERS for p in providers[idx + 1 :]
            )
        if cached is not None:
            kind, cached_msg = cached
            if kind == "quota":
                quota_errors.append(cached_msg)
            else:
                other_errors.append(cached_msg)
            continue

        target_model = provider.model or default_model
        try:
            return _chat_json_single(
                settings,
                provider,
                messages,
                target_model=target_model,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                use_response_format=use_response_format,
                max_transient_retries=1 if has_more else 2,
            )
        except QuotaExhaustedError as exc:
            msg = str(exc)
            with _PROVIDER_STATE_LOCK:
                _EXHAUSTED_PROVIDERS[pkey] = ("quota", msg)
            quota_errors.append(msg)
            if has_more:
                print(
                    f"[llm][FALLBACK] {provider.name or idx} ({provider.base_url}) 配额/余额耗尽，切换下一通道: {msg}",
                    file=sys.stderr,
                )
        except _ProviderAuthError as exc:
            msg = str(exc)
            with _PROVIDER_STATE_LOCK:
                _EXHAUSTED_PROVIDERS[pkey] = ("auth", msg)
            other_errors.append(msg)
            if has_more:
                print(
                    f"[llm][FALLBACK] {provider.name or idx} ({provider.base_url}) 鉴权失败，切换下一通道: {msg}",
                    file=sys.stderr,
                )
        except LLMError as exc:
            msg = str(exc)
            other_errors.append(msg)
            if has_more:
                print(
                    f"[llm][FALLBACK] {provider.name or idx} ({provider.base_url}) 请求失败，切换下一通道: {msg}",
                    file=sys.stderr,
                )

    if quota_errors and not other_errors:
        raise QuotaExhaustedError(quota_errors[-1])
    if other_errors:
        raise LLMError(other_errors[-1])
    raise LLMError("LLM 调用失败，无可用通道")


def embed_texts(
    settings: Settings,
    texts: list[str],
    *,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """调用 OpenAI 兼容 /embeddings 批量生成 L2 归一化 float16 向量（首批探测后并发批处理）。"""
    if not texts:
        return []
    if not settings.embed_api_key:
        raise LLMError("未配置 ILLA_EMBED_API_KEY")

    url = f"{settings.embed_base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.embed_api_key}",
        "Content-Type": "application/json",
        "User-Agent": "illa/0.1",
    }
    embed_cache_key = (settings.embed_base_url, settings.embed_model)
    client = _get_shared_client()

    batches = [
        [t[:8000] if t else " " for t in texts[i : i + batch_size]]
        for i in range(0, len(texts), batch_size)
    ]

    def _run_batch(batch: list[str]) -> list[np.ndarray]:
        with _UNSUPPORTED_LOCK:
            skip_dim = embed_cache_key in _EMBED_NO_DIM
        payload: dict[str, Any] = {
            "model": settings.embed_model,
            "input": batch,
        }
        if settings.embed_dim is not None and not skip_dim:
            payload["dimensions"] = settings.embed_dim

        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        stripped_dim = False
        for attempt in range(3):
            try:
                resp = client.post(url, headers=headers, json=payload, timeout=60.0)
                if resp.status_code == 400 and "dimensions" in payload:
                    payload.pop("dimensions", None)
                    stripped_dim = True
                    resp = client.post(url, headers=headers, json=payload, timeout=60.0)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(_retry_delay(2.0 * (attempt + 1), resp))
                    continue
                if resp.status_code >= 400:
                    raise LLMError(f"Embedding HTTP {resp.status_code}: {resp.text[:200]}")
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise LLMError(f"Embedding 响应非合法 JSON: {exc}") from exc
                if stripped_dim:
                    with _UNSUPPORTED_LOCK:
                        _EMBED_NO_DIM.add(embed_cache_key)
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        if data is None:
            raise LLMError(f"Embedding 调用失败: {last_exc}")

        items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
        if len(items) != len(batch):
            raise LLMError(f"Embedding 返回条数不匹配: {len(items)} != {len(batch)}")
        out: list[np.ndarray] = []
        for item in items:
            try:
                arr = np.asarray(item["embedding"], dtype=np.float32)
            except (KeyError, TypeError, ValueError) as exc:
                raise LLMError(f"Embedding 返回字段异常: {exc}") from exc
            if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
                raise LLMError("Embedding 向量含非法维度或 NaN/Inf")
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            out.append(arr.astype(np.float16))
        return out

    # 首批同步执行，确保 dimensions 400 降级探测缓存生效后再并发剩余批次
    vectors: list[np.ndarray] = _run_batch(batches[0])
    if len(batches) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(batches) - 1)) as pool:
            for chunk_vecs in pool.map(_run_batch, batches[1:]):
                vectors.extend(chunk_vecs)
    return vectors


def decide_systemone(
    settings: Settings,
    state: str,
    questions: dict[str, dict[str, Any]],
    *,
    model: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any] | None:
    """调用 System One 协议决策模型（如 jev-1.13-free / gemini-decision-1）。

    任何网络错误、限流或格式异常均降级返回 None，由调用方无缝回退至常规 LLM，绝不中断主流水线。
    """
    eff_model = (model or getattr(settings, "decision_model", "") or "").strip()
    base_url = (getattr(settings, "decision_base_url", "") or "").strip().rstrip("/")
    if not eff_model or not base_url or not questions:
        return None

    url = base_url if base_url.endswith("/systemone") else f"{base_url}/systemone"
    api_key = (getattr(settings, "decision_api_key", "") or "").strip() or "public"
    eff_timeout = float(timeout if timeout is not None else getattr(settings, "decision_timeout", 20.0))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": eff_model,
        "state": state,
        "questions": questions,
    }

    client = _get_shared_client()
    for attempt in range(2):
        try:
            resp = client.post(url, headers=headers, json=payload, timeout=eff_timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(_retry_delay(1.0, resp))
                continue
            if resp.status_code >= 400:
                print(
                    f"[decision][WARN] HTTP {resp.status_code} ({eff_model}): {resp.text[:160]}",
                    file=sys.stderr,
                )
                return None
            data = resp.json()
            answers = data.get("answers")
            if isinstance(answers, dict):
                return answers
            print(f"[decision][WARN] 响应缺少 answers 字段 ({eff_model})", file=sys.stderr)
            return None
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == 0:
                time.sleep(1.0)
                continue
            print(f"[decision][WARN] 请求失败 ({eff_model}): {exc}", file=sys.stderr)
            return None
        except Exception as exc:
            print(f"[decision][WARN] 解析失败 ({eff_model}): {exc}", file=sys.stderr)
            return None
    return None
