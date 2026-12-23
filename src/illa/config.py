"""配置加载、UTC/本地时区转换与外部停用词读取（零本机绝对路径绑定）。"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv

from illa.rules.intel import DEFAULT_BROAD_STOP_ENTITIES

WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


@dataclass(frozen=True)
class LLMProvider:
    base_url: str
    api_key: str
    model: str = ""
    extra_headers: dict[str, str] = field(default_factory=dict)
    name: str = ""


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    content_db: Path
    facts_db: Path
    locks_dir: Path
    sources_file: Path
    timezone_name: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    translate_model: str
    extract_model: str
    correlate_model: str
    cleanup_model: str
    llm_extra_headers: dict[str, str]
    translate_reasoning: str | None
    extract_reasoning: str | None
    chunk_timeout: float
    total_timeout: float
    embed_base_url: str
    embed_api_key: str
    embed_model: str
    embed_dim: int | None
    broad_stop_entities: frozenset[str] = field(default=DEFAULT_BROAD_STOP_ENTITIES)
    # 提示词覆盖目录与集中策略阈值（均有默认安全值，保证直接实例化向后兼容）
    prompts_dir: Path | None = None
    revision_min_diff_chars: int = 1
    summary_max_chars: int = 30000
    summary_chunk_chars: int = 24000
    extract_chunk_chars: int = 28000
    speculation_chunk_chars: int = 12000
    speculation_verify_sim_threshold: float = 0.65
    speculation_verify_top_k: int = 10
    speculation_verify_max_specs: int = 40
    speculation_verify_model: str = ""
    extract_window_days: int = 30
    correlate_recent_days: int = 30
    correlate_window_days: int = 14
    correlate_sim_threshold: float = 0.72
    correlate_top_k_cross: int = 2
    correlate_top_k_same: int = 1
    correlate_max_pairs: int = 12
    correlate_low_freq_window_days: int = 15
    correlate_low_freq_max_articles: int = 5
    cleanup_embed_threshold: float = 0.72
    event_brief_cooldown_hours: float = 6.0
    llm_fallbacks: tuple[LLMProvider, ...] = ()
    # 可选决策模型（System One 协议，如 OpenCode jev-1.13-free / gemini-decision-1）
    decision_base_url: str = "https://opencode.ai/inference/systemone/v1"
    decision_api_key: str = ""
    decision_model: str = ""
    decision_timeout: float = 20.0
    decision_correlate_gate_threshold: float = 0.15
    decision_cleanup_merge_threshold: float = 0.85
    decision_cleanup_skip_threshold: float = 0.15

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    @property
    def has_decision(self) -> bool:
        return bool(self.decision_model and self.decision_base_url)

    @property
    def llm_providers(self) -> tuple[LLMProvider, ...]:
        providers: list[LLMProvider] = []
        if self.llm_api_key:
            providers.append(
                LLMProvider(
                    base_url=self.llm_base_url,
                    api_key=self.llm_api_key,
                    model="",
                    extra_headers=self.llm_extra_headers,
                    name="primary",
                )
            )
        for fb in self.llm_fallbacks:
            if fb.api_key:
                providers.append(fb)
        return tuple(providers)

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_providers)


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _pos_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) and val > 0 else default
    except ValueError:
        return default


def _nonneg_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) and val >= 0 else default
    except ValueError:
        return default


def _pos_int(key: str, default: int, *, min_val: int = 1) -> int:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= min_val else default
    except ValueError:
        return default


def _nonneg_int(key: str, default: int) -> int:
    return _pos_int(key, default, min_val=0)


def _load_broad_stop(sources_file: Path) -> frozenset[str]:
    if not sources_file.is_file():
        return DEFAULT_BROAD_STOP_ENTITIES
    try:
        raw = yaml.safe_load(sources_file.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            extra = raw.get("broad_stop_entities")
            if isinstance(extra, list) and extra:
                cleaned = frozenset(
                    str(x).strip() for x in extra if x is not None and str(x).strip()
                )
                if cleaned:
                    return cleaned
    except Exception as exc:
        print(f"[config] 读取 broad_stop_entities 失败，回退默认停用词: {exc}", file=sys.stderr)
    return DEFAULT_BROAD_STOP_ENTITIES


_FALLBACK_ENV_RE = re.compile(
    r"^ILLA_LLM_FALLBACK_([1-9]\d*)_(API_KEY|BASE_URL|MODEL|EXTRA_HEADERS_JSON)$"
)


def _parse_headers_json(raw: str, env_name: str) -> dict[str, str]:
    text = (raw or "").strip() or "{}"
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
        print(f"[config] {env_name} 非 JSON 对象，已忽略", file=sys.stderr)
    except Exception as exc:
        print(f"[config] 解析 {env_name} 失败，已忽略: {exc}", file=sys.stderr)
    return {}


def _load_llm_fallbacks(
    default_base_url: str,
    default_headers: dict[str, str],
) -> tuple[LLMProvider, ...]:
    indices: set[int] = set()
    for key in os.environ:
        m = _FALLBACK_ENV_RE.match(key)
        if m:
            indices.add(int(m.group(1)))
    providers: list[LLMProvider] = []
    for idx in sorted(indices):
        prefix = f"ILLA_LLM_FALLBACK_{idx}_"
        api_key = os.environ.get(f"{prefix}API_KEY", "").strip()
        if not api_key:
            continue
        raw_url = os.environ.get(f"{prefix}BASE_URL", "").strip().rstrip("/")
        base_url = raw_url or default_base_url
        model = os.environ.get(f"{prefix}MODEL", "").strip()
        raw_hdr = os.environ.get(f"{prefix}EXTRA_HEADERS_JSON", "").strip()
        if raw_hdr:
            extra_headers = _parse_headers_json(raw_hdr, f"{prefix}EXTRA_HEADERS_JSON")
        elif base_url == default_base_url:
            extra_headers = dict(default_headers)
        else:
            extra_headers = {}
        providers.append(
            LLMProvider(
                base_url=base_url,
                api_key=api_key,
                model=model,
                extra_headers=extra_headers,
                name=f"fallback_{idx}",
            )
        )
    return tuple(providers)


def load_settings(*, data_dir: str | Path | None = None, sources_file: str | Path | None = None) -> Settings:
    env_file = os.environ.get("ILLA_ENV_FILE", ".env")
    if Path(env_file).is_file():
        load_dotenv(env_file, override=False)

    d_dir = Path(data_dir or os.environ.get("ILLA_DATA_DIR", "./data")).expanduser().resolve()
    s_file = Path(sources_file or os.environ.get("ILLA_SOURCES_FILE", "./sources.yaml")).expanduser().resolve()

    base_model = os.environ.get("ILLA_LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    llm_base_url = (
        os.environ.get("ILLA_LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        or "https://api.openai.com/v1"
    )
    extra_headers = _parse_headers_json(
        os.environ.get("ILLA_LLM_EXTRA_HEADERS_JSON", "{}"),
        "ILLA_LLM_EXTRA_HEADERS_JSON",
    )
    llm_fallbacks = _load_llm_fallbacks(llm_base_url, extra_headers)

    raw_dim = os.environ.get("ILLA_EMBED_DIM", "").strip()
    embed_dim = int(raw_dim) if raw_dim.isdigit() and int(raw_dim) > 0 else None

    def _opt(key: str) -> str | None:
        v = os.environ.get(key, "").strip()
        return v or None

    raw_prompts_dir = _opt("ILLA_PROMPTS_DIR")
    prompts_dir = Path(raw_prompts_dir).expanduser().resolve() if raw_prompts_dir else None

    return Settings(
        data_dir=d_dir,
        content_db=d_dir / "content.db",
        facts_db=d_dir / "facts.db",
        locks_dir=d_dir / "locks",
        sources_file=s_file,
        timezone_name=os.environ.get("ILLA_TIMEZONE", "Asia/Shanghai").strip() or "Asia/Shanghai",
        llm_base_url=llm_base_url,
        llm_api_key=os.environ.get("ILLA_LLM_API_KEY", "").strip(),
        llm_model=base_model,
        translate_model=_opt("ILLA_TRANSLATE_MODEL") or base_model,
        extract_model=_opt("ILLA_EXTRACT_MODEL") or base_model,
        correlate_model=_opt("ILLA_CORRELATE_MODEL") or base_model,
        cleanup_model=_opt("ILLA_CLEANUP_MODEL") or base_model,
        llm_extra_headers=extra_headers,
        translate_reasoning=_opt("ILLA_TRANSLATE_REASONING"),
        extract_reasoning=_opt("ILLA_EXTRACT_REASONING"),
        chunk_timeout=_pos_float("ILLA_LLM_CHUNK_TIMEOUT", 45.0),
        total_timeout=_pos_float("ILLA_LLM_TOTAL_TIMEOUT", 300.0),
        embed_base_url=(os.environ.get("ILLA_EMBED_BASE_URL", "https://api.siliconflow.cn/v1").strip().rstrip("/") or "https://api.siliconflow.cn/v1"),
        embed_api_key=os.environ.get("ILLA_EMBED_API_KEY", "").strip(),
        embed_model=os.environ.get("ILLA_EMBED_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3",
        embed_dim=embed_dim,
        broad_stop_entities=_load_broad_stop(s_file),
        prompts_dir=prompts_dir,
        revision_min_diff_chars=_pos_int("ILLA_REVISION_MIN_DIFF_CHARS", 1, min_val=1),
        summary_max_chars=_pos_int("ILLA_SUMMARY_MAX_CHARS", 30000, min_val=1000),
        summary_chunk_chars=_pos_int("ILLA_SUMMARY_CHUNK_CHARS", 24000, min_val=1000),
        extract_chunk_chars=_pos_int("ILLA_EXTRACT_CHUNK_CHARS", 28000, min_val=2000),
        speculation_chunk_chars=_pos_int("ILLA_SPECULATION_CHUNK_CHARS", 12000, min_val=1000),
        speculation_verify_sim_threshold=min(1.0, _pos_float("ILLA_SPECULATION_VERIFY_SIM_THRESHOLD", 0.65)),
        speculation_verify_top_k=_pos_int("ILLA_SPECULATION_VERIFY_TOP_K", 10, min_val=1),
        speculation_verify_max_specs=_pos_int("ILLA_SPECULATION_VERIFY_MAX_SPECS", 40, min_val=1),
        speculation_verify_model=_opt("ILLA_SPECULATION_VERIFY_MODEL") or "",
        extract_window_days=_nonneg_int("ILLA_EXTRACT_WINDOW_DAYS", 30),
        correlate_recent_days=_nonneg_int("ILLA_CORRELATE_RECENT_DAYS", 30),
        correlate_window_days=_pos_int("ILLA_CORRELATE_WINDOW_DAYS", 14, min_val=1),
        correlate_sim_threshold=_pos_float("ILLA_CORRELATE_SIM_THRESHOLD", 0.72),
        correlate_top_k_cross=_pos_int("ILLA_CORRELATE_TOP_K_CROSS", 2, min_val=1),
        correlate_top_k_same=_pos_int("ILLA_CORRELATE_TOP_K_SAME", 1, min_val=0),
        correlate_max_pairs=_pos_int("ILLA_CORRELATE_MAX_PAIRS", 12, min_val=1),
        correlate_low_freq_window_days=_pos_int("ILLA_CORRELATE_LOW_FREQ_WINDOW_DAYS", 15, min_val=1),
        correlate_low_freq_max_articles=_pos_int("ILLA_CORRELATE_LOW_FREQ_MAX_ARTICLES", 5, min_val=2),
        cleanup_embed_threshold=_pos_float("ILLA_CLEANUP_EMBED_THRESHOLD", 0.72),
        event_brief_cooldown_hours=_nonneg_float("ILLA_EVENT_BRIEF_COOLDOWN_HOURS", 6.0),
        llm_fallbacks=llm_fallbacks,
        decision_base_url=(
            os.environ.get("ILLA_DECISION_BASE_URL", "https://opencode.ai/inference/systemone/v1").strip().rstrip("/")
            or "https://opencode.ai/inference/systemone/v1"
        ),
        decision_api_key=os.environ.get("ILLA_DECISION_API_KEY", "").strip(),
        decision_model=os.environ.get("ILLA_DECISION_MODEL", "").strip(),
        decision_timeout=_pos_float("ILLA_DECISION_TIMEOUT", 20.0),
        decision_correlate_gate_threshold=min(1.0, _nonneg_float("ILLA_DECISION_CORRELATE_GATE_THRESHOLD", 0.15)),
        decision_cleanup_merge_threshold=min(1.0, max(0.5, _pos_float("ILLA_DECISION_CLEANUP_MERGE_THRESHOLD", 0.85))),
        decision_cleanup_skip_threshold=min(0.5, _nonneg_float("ILLA_DECISION_CLEANUP_SKIP_THRESHOLD", 0.15)),
    )


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_utc_iso() -> str:
    return now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(raw: str | None) -> datetime:
    s = (raw or "").strip()
    if not s:
        return now_utc()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        s = s + "T00:00:00+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_utc_iso(dt: datetime | date | str | None) -> str:
    if dt is None:
        return now_utc_iso()
    if isinstance(dt, str):
        dt = parse_iso_utc(dt)
    elif isinstance(dt, date) and not isinstance(dt, datetime):
        dt = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@functools.lru_cache(maxsize=16)
def _get_tz(tz_name: str) -> ZoneInfo:
    return ZoneInfo(tz_name)


def local_date_str(utc_iso: str | None, tz_name: str = "Asia/Shanghai") -> str:
    dt = parse_iso_utc(utc_iso)
    return dt.astimezone(_get_tz(tz_name)).strftime("%Y-%m-%d")


def format_local_for_prompt(utc_iso: str | None, tz_name: str = "Asia/Shanghai") -> tuple[str, str]:
    """返回 (UTC 存储字符串, 本地化带星期提示词描述)。"""
    dt = parse_iso_utc(utc_iso)
    local_dt = dt.astimezone(_get_tz(tz_name))
    desc = f"{local_dt.strftime('%Y-%m-%d %H:%M')} ({tz_name}, {WEEKDAYS_ZH[local_dt.weekday()]})"
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), desc
