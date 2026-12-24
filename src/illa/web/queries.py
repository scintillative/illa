"""烽火 Web 只读查询与传话链/多方对账卡聚簇（零重型依赖，仅依赖 sqlite3 与 illa.db）。"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from illa.config import Settings
from illa.db import has_attached_facts, open_combined_ro
from illa.rules.intel import (
    GENERIC_NOISE_ENTITIES,
    GENERIC_NOISE_SUFFIXES,
    looks_like_media_outlet,
    norm_media_key,
    split_parallel_speakers,
)

_SIDEBAR_CACHE_LOCK = threading.Lock()
_SIDEBAR_CACHE: dict[str, tuple[float, int, tuple[tuple[int, int], ...], dict[str, Any]]] = {}
_SIDEBAR_EPOCH = 0
_SIDEBAR_TTL_SEC = 8.0
_SIDEBAR_CACHE_MAX = 8


class _UnionFind:
    """轻量路径压缩并查集。"""

    def __init__(self) -> None:
        self._parent: dict[Any, Any] = {}

    def add(self, x: Any) -> None:
        self._parent.setdefault(x, x)

    def find(self, x: Any) -> Any:
        p = self._parent
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: Any, b: Any) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def keys(self) -> list[Any]:
        return list(self._parent.keys())


def _stat_sig(path: Path) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _db_stamp(settings: Settings) -> tuple[tuple[int, int], ...]:
    c_path = settings.content_db
    f_path = settings.facts_db
    return (
        _stat_sig(c_path),
        _stat_sig(Path(f"{c_path}-wal")),
        _stat_sig(f_path),
        _stat_sig(Path(f"{f_path}-wal")),
    )


def invalidate_sidebar_cache(settings: Settings) -> None:
    global _SIDEBAR_EPOCH
    key = str(settings.content_db.resolve())
    with _SIDEBAR_CACHE_LOCK:
        _SIDEBAR_EPOCH += 1
        _SIDEBAR_CACHE.pop(key, None)


def has_facts_table(con: sqlite3.Connection, table: str) -> bool:
    if not has_attached_facts(con):
        return False
    row = con.execute(
        "SELECT 1 FROM facts.sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def query_sidebar(settings: Settings, *, con: sqlite3.Connection | None = None) -> dict[str, Any]:
    if not settings.content_db.is_file():
        ev_cnt = 0
        cf_cnt = 0
        sp_cnt = 0
        if settings.facts_db.is_file():
            from illa.db import open_facts

            fcon = open_facts(settings, readonly=True)
            try:
                if fcon.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():
                    ev_cnt = int(fcon.execute("SELECT COUNT(*) FROM events WHERE status != 'archived'").fetchone()[0])
                if fcon.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_relations'").fetchone():
                    cf_cnt = int(fcon.execute("SELECT COUNT(*) FROM claim_relations WHERE relation_type='contradicts'").fetchone()[0])
                if fcon.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_speculations'").fetchone():
                    sp_cnt = int(fcon.execute("SELECT COUNT(*) FROM claim_speculations WHERE status='open'").fetchone()[0])
            finally:
                fcon.close()
        return {
            "counts": {"unread": 0, "total": 0, "starred": 0},
            "sources": [],
            "feed_count": 0,
            "last_fetched_at": None,
            "ai": {"pending": 0, "failed": 0},
            "event_count": ev_cnt,
            "conflict_count": cf_cnt,
            "speculation_count": sp_cnt,
        }
    cache_key = str(settings.content_db.resolve())
    stamp = _db_stamp(settings)
    now_mono = time.monotonic()
    with _SIDEBAR_CACHE_LOCK:
        start_epoch = _SIDEBAR_EPOCH
        hit = _SIDEBAR_CACHE.get(cache_key)
        if hit is not None and hit[2] == stamp and (now_mono - hit[0]) <= _SIDEBAR_TTL_SEC:
            cached = hit[3]
            return {
                **cached,
                "counts": dict(cached["counts"]),
                "ai": dict(cached["ai"]),
                "sources": list(cached["sources"]),
            }

    own_con = con is None
    if con is None:
        con = open_combined_ro(settings)
    try:
        src_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(sources)").fetchall()}
        has_show_col = "show_in_feed" in src_cols
        show_expr = "s.show_in_feed" if has_show_col else "1"
        c_row = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN {show_expr} = 1 THEN 1 ELSE 0 END) AS total,
                SUM(CASE WHEN a.is_read = 0 AND {show_expr} = 1 THEN 1 ELSE 0 END) AS unread,
                SUM(CASE WHEN a.is_starred = 1 THEN 1 ELSE 0 END) AS starred,
                SUM(CASE WHEN a.translate_status = 'pending' AND a.content_state = 'full' THEN 1 ELSE 0 END) AS ai_pending,
                SUM(CASE WHEN a.translate_status = 'failed' AND a.content_state = 'full' THEN 1 ELSE 0 END) AS ai_failed
            FROM articles a
            JOIN sources s ON s.id = a.source_id
            """
        ).fetchone()
        intel_col = "s.intel_enabled" if "intel_enabled" in src_cols else "1 AS intel_enabled"
        show_col = "s.show_in_feed" if has_show_col else "1 AS show_in_feed"
        srcs = [
            dict(r)
            for r in con.execute(
                f"""
                SELECT s.id, s.name, s.kind, s.url, s.status, s.publisher_mode, {intel_col}, {show_col}, s.last_fetched_at,
                       COUNT(a.id) AS article_count
                FROM sources s
                LEFT JOIN articles a ON a.source_id = s.id
                GROUP BY s.id
                HAVING s.status = 'active' OR COUNT(a.id) > 0
                ORDER BY CASE WHEN s.status='active' THEN 0 ELSE 1 END, s.name
                """
            ).fetchall()
        ]
        current = [s for s in srcs if s["status"] != "archived"]
        fetched = [str(s["last_fetched_at"]) for s in current if s["last_fetched_at"]]
        ev_cnt = 0
        cf_cnt = 0
        sp_cnt = 0
        if has_attached_facts(con):
            ftables = {
                str(r[0])
                for r in con.execute(
                    "SELECT name FROM facts.sqlite_master WHERE type='table' AND name IN ('events', 'claim_relations', 'claim_speculations')"
                ).fetchall()
            }
            if "events" in ftables:
                ev_cnt = int(con.execute("SELECT COUNT(*) FROM facts.events WHERE status != 'archived'").fetchone()[0])
            if "claim_relations" in ftables:
                cf_cnt = int(con.execute("SELECT COUNT(*) FROM facts.claim_relations WHERE relation_type='contradicts'").fetchone()[0])
            if "claim_speculations" in ftables:
                sp_cnt = int(con.execute("SELECT COUNT(*) FROM facts.claim_speculations WHERE status='open'").fetchone()[0])
        result = {
            "counts": {
                "unread": int(c_row["unread"] or 0),
                "total": int(c_row["total"] or 0),
                "starred": int(c_row["starred"] or 0),
            },
            "sources": srcs,
            "feed_count": len(current),
            "last_fetched_at": max(fetched) if fetched else None,
            "ai": {
                "pending": int(c_row["ai_pending"] or 0),
                "failed": int(c_row["ai_failed"] or 0),
            },
            "event_count": ev_cnt,
            "conflict_count": cf_cnt,
            "speculation_count": sp_cnt,
        }
        # 仅在查询期间未发生写失效且文件指纹未变时回填缓存，杜绝 TOCTOU 脏写回
        if _db_stamp(settings) == stamp:
            with _SIDEBAR_CACHE_LOCK:
                if _SIDEBAR_EPOCH == start_epoch:
                    if len(_SIDEBAR_CACHE) >= _SIDEBAR_CACHE_MAX and cache_key not in _SIDEBAR_CACHE:
                        _SIDEBAR_CACHE.pop(next(iter(_SIDEBAR_CACHE)))
                    _SIDEBAR_CACHE[cache_key] = (time.monotonic(), start_epoch, stamp, result)
        return {
            **result,
            "counts": dict(result["counts"]),
            "ai": dict(result["ai"]),
            "sources": list(result["sources"]),
        }
    finally:
        if own_con:
            con.close()


def attach_claims_count(con: sqlite3.Connection, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows or not has_facts_table(con, "claims"):
        return rows
    aids = [int(r["id"]) for r in rows]
    ph = ",".join("?" for _ in aids)
    cmap = {
        int(r["article_id"]): int(r["cnt"])
        for r in con.execute(
            f"SELECT article_id, COUNT(*) AS cnt FROM facts.claims WHERE article_id IN ({ph}) AND node_role != 'root' GROUP BY article_id",
            aids,
        ).fetchall()
    }
    for row in rows:
        row["claims_count"] = cmap.get(int(row["id"]), 0)
    return rows


def _prefix_sep_match(short_s: str, long_s: str) -> bool:
    if not long_s.startswith(short_s) or len(long_s) <= len(short_s):
        return False
    sep = long_s[len(short_s)]
    is_ascii_only = all(ord(ch) < 128 for ch in short_s)
    # 防止超短名（如 `X` vs `X-Lab`、`AP` vs `AP-Monitor`、单字中文）按连字符/空格误吞真实说话方
    if is_ascii_only and len(short_s) < 3:
        return long_s[len(short_s) :].lstrip().startswith(("(", "（"))
    if not is_ascii_only and len(short_s) < 2:
        return False
    return sep in (" ", "·", "-", "—", "|", "/", ":", "：", "(", "（", "[", "【")


def is_same_publisher(speaker: str, source_name: str) -> bool:
    """双向对称判断 speaker 与 source_name 是否同源（含书名号剥离与短前缀防误伤）。"""
    sp = (speaker or "").strip().strip("《》").strip()
    sn = (source_name or "").strip().strip("《》").strip()
    if not sp or not sn:
        return False
    sp_l, sn_l = sp.lower(), sn.lower()
    if sp_l == sn_l:
        return True
    return _prefix_sep_match(sp_l, sn_l) or _prefix_sep_match(sn_l, sp_l)


def _query_credibility_signals(
    con: sqlite3.Connection,
    names: set[str],
    article_ids: set[int],
    *,
    db_prefix: str = "facts.",
) -> tuple[dict[str, dict[str, int]], dict[int, int]]:
    """轻量聚合声称方过往预测核验战绩（verified/refuted）与文章改稿留痕次数，赋能可信度辅助判断。"""
    track_by_name: dict[str, dict[str, int]] = {}
    revs_by_aid: dict[int, int] = {}

    norm_names = sorted({n.strip().strip("《》").lower() for n in names if n and n.strip()})
    if norm_names:
        try:
            for i in range(0, len(norm_names), 400):
                chk = norm_names[i : i + 400]
                ph = ",".join("?" for _ in chk)
                for r in con.execute(
                    f"""
                    SELECT lower(trim(backer)) AS k,
                           SUM(CASE WHEN status = 'verified' THEN 1 ELSE 0 END) AS ok_cnt,
                           SUM(CASE WHEN status = 'refuted' THEN 1 ELSE 0 END) AS bad_cnt
                    FROM {db_prefix}claim_speculations
                    WHERE status IN ('verified', 'refuted') AND lower(trim(backer)) IN ({ph})
                    GROUP BY lower(trim(backer))
                    """,
                    chk,
                ).fetchall():
                    ok_c = int(r["ok_cnt"] or 0)
                    bad_c = int(r["bad_cnt"] or 0)
                    if ok_c > 0 or bad_c > 0:
                        track_by_name[str(r["k"])] = {"verified": ok_c, "refuted": bad_c}
        except sqlite3.OperationalError:
            pass

    aids = sorted({int(a) for a in article_ids if a})
    if aids:
        rev_table: str | None = None
        for cand_tbl in ("article_revisions", "content_ro.article_revisions"):
            try:
                con.execute(f"SELECT 1 FROM {cand_tbl} LIMIT 1")
                rev_table = cand_tbl
                break
            except sqlite3.OperationalError:
                continue
        if rev_table:
            for i in range(0, len(aids), 400):
                chk_a = aids[i : i + 400]
                ph_a = ",".join("?" for _ in chk_a)
                for r in con.execute(
                    f"SELECT article_id, COUNT(*) AS cnt FROM {rev_table} WHERE article_id IN ({ph_a}) GROUP BY article_id",
                    chk_a,
                ).fetchall():
                    revs_by_aid[int(r["article_id"])] = int(r["cnt"] or 0)

    return track_by_name, revs_by_aid


def build_claim_provenance_map(
    con: sqlite3.Connection,
    claim_ids: set[int],
    *,
    db_prefix: str = "facts.",
) -> dict[int, dict[str, Any]]:
    """使用 WITH RECURSIVE 单条 SQL 沿 claims.parent_id 精准回溯目标陈述的传话链、转述层数与证据元数据。"""
    if not claim_ids:
        return {}
    cids = sorted(claim_ids)
    by_id: dict[int, dict[str, Any]] = {}
    for i in range(0, len(cids), 400):
        chunk = cids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        rows = con.execute(
            f"""
            WITH RECURSIVE anc(id, article_id, parent_id, node_role, is_firsthand, speaker, event_time, depth) AS (
                SELECT id, article_id, parent_id, node_role, is_firsthand, speaker, event_time, 0
                FROM {db_prefix}claims
                WHERE id IN ({ph})
                UNION
                SELECT p.id, p.article_id, p.parent_id, p.node_role, p.is_firsthand, p.speaker, p.event_time, a.depth + 1
                FROM {db_prefix}claims p
                JOIN anc a ON p.id = a.parent_id
                WHERE a.depth < 16
            )
            SELECT DISTINCT a.id, a.article_id, a.parent_id, a.node_role, a.is_firsthand, a.speaker, a.event_time,
                   COALESCE(i.source_name, i.source_id, '') AS source_name,
                   COALESCE(i.title, '') AS article_title,
                   COALESCE(i.published_at, '') AS published_at,
                   COALESCE(i.article_url, '') AS article_url
            FROM anc a
            LEFT JOIN {db_prefix}ingest_log i ON i.article_id = a.article_id
            """,
            chunk,
        ).fetchall()
        for r in rows:
            by_id[int(r["id"])] = dict(r)

    out: dict[int, dict[str, Any]] = {}
    for cid in cids:
        node = by_id.get(cid)
        if not node:
            continue
        raw_chain: list[str] = []
        raw_relays: list[str] = []
        relay_hops = 0
        cur: dict[str, Any] | None = node
        seen: set[int] = set()
        while cur is not None and int(cur["id"]) not in seen:
            seen.add(int(cur["id"]))
            spk = str(cur.get("speaker") or "").strip()
            if cur.get("node_role") == "root":
                src_name = str(cur.get("source_name") or spk).strip()
                if src_name:
                    raw_chain.append(src_name)
                break
            if spk:
                raw_chain.append(spk)
            if int(cur["id"]) != cid:
                relay_hops += 1
                if spk:
                    raw_relays.append(spk)
            pid = cur.get("parent_id")
            cur = by_id.get(int(pid)) if pid is not None else None

        raw_chain.reverse()
        raw_relays.reverse()
        src_name = str(node.get("source_name") or "").strip()
        leaf_speaker = str(node.get("speaker") or "").strip()
        chain: list[str] = []
        for s in raw_chain:
            if not chain:
                chain.append(s)
            elif chain[-1] != s and not is_same_publisher(s, chain[-1]):
                chain.append(s)
        if src_name and (not chain or (chain[0] != src_name and not is_same_publisher(chain[0], src_name))):
            chain.insert(0, src_name)

        relay_chain: list[str] = []
        for rs in raw_relays:
            if not is_same_publisher(rs, src_name) and (not relay_chain or relay_chain[-1] != rs):
                relay_chain.append(rs)

        is_1st = bool(int(node.get("is_firsthand") or 0))
        same_pub = is_same_publisher(leaf_speaker, src_name)
        if is_1st:
            hops = 0
        else:
            hops = max(1, relay_hops + (0 if same_pub else (1 if src_name and leaf_speaker else 0)))
            if len(chain) >= 2:
                hops = len(chain) - 1
        out[cid] = {
            "is_firsthand": is_1st,
            "speaker": leaf_speaker,
            "source_name": src_name,
            "speaker_matches_source": same_pub,
            "event_time": str(node.get("event_time") or "").strip(),
            "article_title": str(node.get("article_title") or "").strip(),
            "published_at": str(node.get("published_at") or "").strip(),
            "article_url": str(node.get("article_url") or "").strip(),
            "relay_chain": relay_chain,
            "hops": hops,
            "chain_text": " → ".join(chain) if len(chain) >= 2 else "",
        }
    return out


def enrich_edges_with_provenance(
    con: sqlite3.Connection,
    edges: list[dict[str, Any]],
    *,
    db_prefix: str = "facts.",
) -> dict[int, dict[str, Any]]:
    cids = {
        int(c)
        for r in edges
        for c in (r.get("from_claim_id"), r.get("to_claim_id"))
        if c is not None
    }
    prov = build_claim_provenance_map(con, cids, db_prefix=db_prefix)
    cand_names: set[str] = set()
    cand_aids: set[int] = set()
    for r in edges:
        for side in ("from", "to"):
            if r.get(f"{side}_article_id"):
                cand_aids.add(int(r[f"{side}_article_id"]))
            cid = r.get(f"{side}_claim_id")
            p = prov.get(int(cid)) if cid is not None else None
            spk_s = str(r.get(f"{side}_speaker") or (p["speaker"] if p else "") or "")
            src_s = str(r.get(f"{side}_source_name") or (p["source_name"] if p else "") or "")
            if spk_s:
                cand_names.add(spk_s)
            if src_s:
                cand_names.add(src_s)
                cand_names.add(src_s.split("·", 1)[0].strip())
    track_map, rev_map = _query_credibility_signals(con, cand_names, cand_aids, db_prefix=db_prefix)

    def _lookup_track(spk: str, src: str) -> dict[str, int] | None:
        for nm in (spk, src, src.split("·", 1)[0].strip() if src else ""):
            k = (nm or "").strip().strip("《》").lower()
            if k and k in track_map:
                return track_map[k]
        return None

    for r in edges:
        for side in ("from", "to"):
            cid = r.get(f"{side}_claim_id")
            aid_val = int(r[f"{side}_article_id"]) if r.get(f"{side}_article_id") else 0
            p = prov.get(int(cid)) if cid is not None else None
            if p:
                r[f"{side}_is_firsthand"] = p["is_firsthand"]
                r[f"{side}_hops"] = p["hops"]
                r[f"{side}_chain"] = p["chain_text"]
                r[f"{side}_relay_chain"] = p["relay_chain"]
                r[f"{side}_event_time"] = p["event_time"]
                r[f"{side}_article_title"] = p["article_title"]
                r[f"{side}_published_at"] = p["published_at"]
                r[f"{side}_article_url"] = p["article_url"]
                if not r.get(f"{side}_speaker"):
                    r[f"{side}_speaker"] = p["speaker"]
                spk_now = str(r.get(f"{side}_speaker") or "")
                src_now = str(r.get(f"{side}_source_name") or p["source_name"])
                r[f"{side}_speaker_matches_source"] = is_same_publisher(spk_now, src_now)
                r[f"{side}_track_record"] = _lookup_track(spk_now, src_now)
                r[f"{side}_revisions_count"] = rev_map.get(aid_val, 0)
            else:
                spk_now = str(r.get(f"{side}_speaker") or "")
                src_now = str(r.get(f"{side}_source_name") or "")
                r[f"{side}_is_firsthand"] = False
                r[f"{side}_hops"] = 0
                r[f"{side}_chain"] = ""
                r[f"{side}_relay_chain"] = []
                r[f"{side}_event_time"] = ""
                r[f"{side}_article_title"] = ""
                r[f"{side}_published_at"] = ""
                r[f"{side}_article_url"] = ""
                r[f"{side}_speaker_matches_source"] = is_same_publisher(spk_now, src_now)
                r[f"{side}_track_record"] = _lookup_track(spk_now, src_now)
                r[f"{side}_revisions_count"] = rev_map.get(aid_val, 0)
    return prov


def _resolve_origin_key(
    *,
    is_firsthand: bool,
    source_name: str,
    speaker: str,
    speaker_matches_source: bool,
    relay_chain: list[str],
) -> str:
    """提取一条陈述的最初采写/首发机构归一化键（区分受访当事人与报道媒体）。"""
    if relay_chain:
        last_rel = relay_chain[-1]
        parts = split_parallel_speakers(last_rel)
        return norm_media_key(parts[0] if parts else last_rel) or norm_media_key(source_name)
    if not is_firsthand and speaker and not speaker_matches_source:
        for p in split_parallel_speakers(speaker):
            if looks_like_media_outlet(p):
                nk = norm_media_key(p)
                if nk:
                    return nk
    return norm_media_key(source_name) or norm_media_key(speaker)


def _extract_named_claimant(st: dict[str, Any]) -> tuple[str, str] | None:
    """提取非媒体、非匿名泛指的具体受访/声称主体（返回 (归一化名, 展示名)），供“均引述某某”提示使用。"""
    spk = str(st.get("speaker") or "").strip()
    if not spk or len(spk) > 24:
        return None
    if st.get("speaker_matches_source"):
        return None
    if spk in GENERIC_NOISE_ENTITIES or spk.endswith(GENERIC_NOISE_SUFFIXES):
        return None
    if looks_like_media_outlet(spk) or len(split_parallel_speakers(spk)) > 1:
        return None
    clean = spk.strip("《》()（） ")
    if not clean:
        return None
    return clean.lower(), spk


def group_relation_cards(
    con: sqlite3.Connection,
    rel_edges: list[dict[str, Any]],
    prov_map: dict[int, dict[str, Any]],
    *,
    db_prefix: str = "facts.",
) -> list[dict[str, Any]]:
    """将互相连通的两两关系边（冲突或多方印证）合并为多方对账卡，并按最初报道源折叠重复转述。"""
    if not rel_edges:
        return []

    comp_uf = _UnionFind()
    edge_keys: list[tuple[dict[str, Any], Any, Any]] = []
    for idx, r in enumerate(rel_edges):
        k1: Any = ("c", int(r["from_claim_id"])) if r.get("from_claim_id") is not None else ("e", idx, "from")
        k2: Any = ("c", int(r["to_claim_id"])) if r.get("to_claim_id") is not None else ("e", idx, "to")
        comp_uf.union(k1, k2)
        edge_keys.append((r, k1, k2))

    all_cids = sorted({k[1] for k in comp_uf.keys() if k[0] == "c"})
    same_uf = _UnionFind()
    for cid in all_cids:
        same_uf.add(cid)

    if len(all_cids) >= 2:
        ph = ",".join("?" for _ in all_cids)
        for sr in con.execute(
            f"""
            SELECT from_claim_id, to_claim_id FROM {db_prefix}claim_relations
            WHERE relation_type IN ('same_origin', 'chain_closure')
              AND from_claim_id IN ({ph}) AND to_claim_id IN ({ph})
            """,
            all_cids + all_cids,
        ).fetchall():
            same_uf.union(int(sr["from_claim_id"]), int(sr["to_claim_id"]))

    comp_edges: dict[Any, list[tuple[dict[str, Any], Any, Any]]] = {}
    for item in edge_keys:
        comp_edges.setdefault(comp_uf.find(item[1]), []).append(item)

    cards: list[dict[str, Any]] = []
    for group in comp_edges.values():
        nodes_info: dict[Any, dict[str, Any]] = {}
        focus_list: list[str] = []
        rationales: list[str] = []
        locked = False
        latest_eff = ""
        event_id = None
        event_title = None
        is_corroborates = all(str(r.get("relation_type") or "") == "corroborates" for r, _, _ in group)

        for r, k1, k2 in group:
            if r.get("effective_at") and str(r["effective_at"]) > latest_eff:
                latest_eff = str(r["effective_at"])
            if r.get("locked"):
                locked = True
            if r.get("event_id") and event_id is None:
                event_id = r["event_id"]
                event_title = r.get("event_title")
            fp = str(r.get("focus_point") or "").strip()
            if fp and fp not in focus_list:
                focus_list.append(fp)
            rat = str(r.get("rationale") or "").strip()
            if rat and rat not in rationales:
                rationales.append(rat)

            for key, side in ((k1, "from"), (k2, "to")):
                if key in nodes_info:
                    continue
                cid = int(r[f"{side}_claim_id"]) if r.get(f"{side}_claim_id") is not None else None
                p = prov_map.get(cid) if cid is not None else None
                src_val = str(r.get(f"{side}_source_name") or (p["source_name"] if p else "") or "来源")
                spk_val = str(r.get(f"{side}_speaker") or (p["speaker"] if p else ""))
                same_pub = is_same_publisher(spk_val, src_val)
                is_1st = bool(p["is_firsthand"]) if p else False
                rel_chain = list(p["relay_chain"]) if p else []
                orig_key = _resolve_origin_key(
                    is_firsthand=is_1st,
                    source_name=src_val,
                    speaker=spk_val,
                    speaker_matches_source=same_pub,
                    relay_chain=rel_chain,
                )
                nodes_info[key] = {
                    "claim_id": cid,
                    "article_id": int(r[f"{side}_article_id"]),
                    "source_name": src_val,
                    "source_key": norm_media_key(src_val),
                    "origin_key": orig_key,
                    "speaker": spk_val,
                    "speaker_matches_source": same_pub,
                    "is_firsthand": is_1st,
                    "hops": int(p["hops"]) if p else 0,
                    "chain_text": str(p["chain_text"]) if p else "",
                    "relay_chain": rel_chain,
                    "event_time": str(p["event_time"]) if p else "",
                    "article_title": str(p["article_title"]) if p else "",
                    "published_at": str(p["published_at"]) if p else "",
                    "article_url": str(p["article_url"]) if p else "",
                    "track_record": r.get(f"{side}_track_record"),
                    "revisions_count": int(r.get(f"{side}_revisions_count") or 0),
                    "quote": str(r.get(f"{side}_quote") or ""),
                    "effective_at": str(r.get("effective_at") or ""),
                }

        stance_buckets: dict[Any, list[dict[str, Any]]] = {}
        key_to_bucket: dict[Any, Any] = {}
        for key, info in nodes_info.items():
            if is_corroborates:
                # 多源一致报道：严格按“最初报道方（origin_key）”归并，同源多篇只占 1 个源位
                bkey: Any = ("orig", info["origin_key"] or str(key))
            else:
                bkey = ("s", same_uf.find(info["claim_id"])) if info["claim_id"] is not None else key
            key_to_bucket[key] = bkey
            stance_buckets.setdefault(bkey, []).append(info)

        # 多源一致报道中，若某订阅媒体已作为外部上游源的转述管道出场，剔除该订阅媒体无外部出处的纯旁白复述桶
        if is_corroborates and len(stance_buckets) >= 2:
            relayer_feed_keys = {
                info["source_key"]
                for info in nodes_info.values()
                if info["source_key"] and info["origin_key"] and info["origin_key"] != info["source_key"]
            }
            if relayer_feed_keys:
                for bkey_del in [
                    bk
                    for bk, members in stance_buckets.items()
                    if all(
                        m["source_key"] in relayer_feed_keys
                        and m["origin_key"] == m["source_key"]
                        and not m["is_firsthand"]
                        and (not m["speaker"] or m["speaker_matches_source"])
                        for m in members
                    )
                ]:
                    if len(stance_buckets) > 1:
                        stance_buckets.pop(bkey_del, None)

        if is_corroborates and len(stance_buckets) < 2:
            # 只有 1 个最初报道方时绝不展示为“多源一致报道”
            continue

        stances: list[dict[str, Any]] = []
        primary_cids: set[int] = set()
        for members in stance_buckets.values():
            members.sort(key=lambda x: (0 if x["is_firsthand"] else 1, x["hops"], x["effective_at"], x["article_id"]))
            primary = dict(members[0])
            if primary.get("claim_id") is not None:
                primary_cids.add(int(primary["claim_id"]))
            relayed: list[dict[str, Any]] = []
            seen_rel_src: set[str] = {primary["source_name"]}
            for m in members[1:]:
                if m["source_name"] not in seen_rel_src:
                    seen_rel_src.add(m["source_name"])
                    relayed.append({"source_name": m["source_name"], "article_id": m["article_id"]})
            primary["relayed_by"] = relayed
            stances.append(primary)

        stances.sort(key=lambda x: (0 if x["is_firsthand"] else 1, x["hops"], x["article_id"]))

        # 仅从仍保留在卡片上的立场桶对中提取 focus 与去重 rationale，且优先命中代表节点直接相连的边，防止文不对框
        surviving_edges = [
            (r, k1, k2)
            for r, k1, k2 in group
            if key_to_bucket.get(k1, k1) in stance_buckets
            and key_to_bucket.get(k2, k2) in stance_buckets
            and (not is_corroborates or key_to_bucket.get(k1, k1) != key_to_bucket.get(k2, k2))
        ]
        surviving_edges.sort(
            key=lambda item: (
                0
                if (
                    item[0].get("from_claim_id") in primary_cids
                    and item[0].get("to_claim_id") in primary_cids
                )
                else 1
            )
        )
        active_focuses: list[str] = []
        dedup_rationales: list[str] = []
        seen_pair_sigs: set[tuple[str, str]] = set()
        for r, k1, k2 in surviving_edges:
            fp_s = str(r.get("focus_point") or "").strip()
            if fp_s and fp_s not in active_focuses:
                active_focuses.append(fp_s)
            rat = str(r.get("rationale") or "").strip()
            if not rat or rat in dedup_rationales:
                continue
            b1 = str(key_to_bucket.get(k1, k1))
            b2 = str(key_to_bucket.get(k2, k2))
            psig = (b1, b2) if b1 <= b2 else (b2, b1)
            if psig in seen_pair_sigs:
                continue
            seen_pair_sigs.add(psig)
            dedup_rationales.append(rat)
        max_rats = 1 if len(stance_buckets) <= 2 else 2
        shared_claimant = ""
        if is_corroborates and len(stances) >= 2:
            claimants = [_extract_named_claimant(st) for st in stances]
            if all(c is not None for c in claimants):
                norm_set = {c[0] for c in claimants if c is not None}
                if len(norm_set) == 1 and claimants[0] is not None:
                    shared_claimant = claimants[0][1]

        source_count = (
            len(stances)
            if is_corroborates
            else (len({st["origin_key"] for st in stances if st.get("origin_key")}) or len(stances))
        )
        cards.append({
            "focus": (active_focuses[0] if active_focuses else (focus_list[0] if focus_list else "")),
            "stances": stances,
            "source_count": source_count,
            "shared_claimant": shared_claimant,
            "rationales": (dedup_rationales or rationales)[:max_rats],
            "effective_at": latest_eff,
            "locked": locked,
            "event_id": event_id,
            "event_title": event_title,
            "edge_count": len(group),
            "edge_ids": [int(r["id"]) for r, _, _ in group if r.get("id") is not None],
        })
    cards.sort(key=lambda c: str(c["effective_at"]), reverse=True)
    return cards
