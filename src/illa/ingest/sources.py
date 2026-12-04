"""sources.yaml 按 mtime 自动幂等同步到 content.db.sources（声明式真源）。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from illa.config import Settings, now_utc_iso, to_utc_iso


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("0", "false", "no", "off"):
        return False
    if s in ("1", "true", "yes", "on"):
        return True
    return default


def load_sources_config(path: Path) -> tuple[list[dict[str, Any]], bool] | None:
    if not path.is_file():
        return None
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        print(f"[sources][WARN] 解析 {path} YAML 失败: {exc}")
        return None
    if not isinstance(raw, dict) or "sources" not in raw:
        return None
    items = raw.get("sources")
    if not isinstance(items, list):
        return None
    default_intel = _parse_bool(raw.get("default_intel_enabled"), True)
    parsed = [dict(x) for x in items if isinstance(x, dict) and str(x.get("id") or "").strip()]
    return parsed, default_intel


def load_sources_yaml(path: Path) -> list[dict[str, Any]] | None:
    res = load_sources_config(path)
    return res[0] if res is not None else None


def sync_sources_if_changed(settings: Settings, con: sqlite3.Connection, *, force: bool = False) -> int:
    """检查 sources.yaml mtime，有变化时幂等同步进 content.db.sources。返回同步条数。"""
    sfile = settings.sources_file
    if not sfile.is_file():
        return 0
    st = sfile.stat()
    mtime_str = f"{sfile.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    row = con.execute("SELECT value FROM meta WHERE key = 'sources_mtime'").fetchone()
    if not force and row and row["value"] == mtime_str:
        return 0

    loaded = load_sources_config(sfile)
    if loaded is None:
        print(f"[sources][WARN] {sfile} 缺少有效 'sources' 列表，跳过本次同步防误归档")
        return 0
    items, default_intel = loaded
    now_ts = now_utc_iso()
    seen_ids: set[str] = set()

    with con:
        for item in items:
            sid = str(item["id"]).strip()
            if not sid:
                continue
            seen_ids.add(sid)
            name = str(item.get("name") or sid).strip()
            kind = str(item.get("kind") or "rss").strip()
            url = str(item.get("url") or "").strip()
            status = str(item.get("status") or "active").strip()
            pub_mode = str(item.get("publisher_mode") or "media_or_aggregator").strip()
            cadence = str(item.get("cadence_type") or "daily").strip()
            intel_enabled = 1 if _parse_bool(item.get("intel_enabled"), default_intel) else 0
            raw_tags = item.get("scope_tags") or []
            if isinstance(raw_tags, str):
                raw_tags = [raw_tags]
            elif not isinstance(raw_tags, list):
                raw_tags = []
            scope_tags = json.dumps(list(raw_tags), ensure_ascii=False)
            raw_doms = item.get("official_domains") or []
            if isinstance(raw_doms, str):
                raw_doms = [d.strip() for d in raw_doms.split(",") if d.strip()]
            elif not isinstance(raw_doms, list):
                raw_doms = []
            official_domains = json.dumps(list(raw_doms), ensure_ascii=False)
            pub_after = to_utc_iso(item["published_after"]) if item.get("published_after") else None
            seed = item.get("official_entity")
            seed_json = json.dumps(seed, ensure_ascii=False) if isinstance(seed, dict) else None
            cfg = item.get("config")
            cfg_json = json.dumps(cfg if isinstance(cfg, dict) else {}, ensure_ascii=False)

            con.execute(
                """
                INSERT INTO sources(
                    id, name, kind, url, config_json, status, publisher_mode,
                    cadence_type, scope_tags, official_domains, official_entity_seed,
                    published_after, intel_enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    kind=excluded.kind,
                    url=excluded.url,
                    config_json=excluded.config_json,
                    status=excluded.status,
                    publisher_mode=excluded.publisher_mode,
                    cadence_type=excluded.cadence_type,
                    scope_tags=excluded.scope_tags,
                    official_domains=excluded.official_domains,
                    official_entity_seed=excluded.official_entity_seed,
                    published_after=excluded.published_after,
                    intel_enabled=excluded.intel_enabled,
                    updated_at=excluded.updated_at
                """,
                (
                    sid, name, kind, url, cfg_json, status, pub_mode,
                    cadence, scope_tags, official_domains, seed_json,
                    pub_after, intel_enabled, now_ts, now_ts,
                ),
            )
        # yaml 中移除的声明源软归档为 archived（不误伤动态 external 源，且覆盖 active/paused）
        if seen_ids:
            ph = ",".join("?" for _ in seen_ids)
            con.execute(
                f"UPDATE sources SET status='archived', updated_at=? WHERE kind != 'external' AND status IN ('active', 'paused') AND id NOT IN ({ph})",
                [now_ts, *sorted(seen_ids)],
            )
        else:
            con.execute(
                "UPDATE sources SET status='archived', updated_at=? WHERE kind != 'external' AND status IN ('active', 'paused')",
                (now_ts,),
            )
        con.execute(
            "INSERT INTO meta(key, value) VALUES ('sources_mtime', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (mtime_str,),
        )
    return len(items)
