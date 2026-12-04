"""主体池管理、官方种子自举、低区分度裸词单篇隔离与可溯源软合并森林。"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from illa.config import now_utc_iso
from illa.rules.intel import (
    AMBIGUOUS_PRODUCT_WORDS,
    ANON_ZH_RE as _ANON_ZH_RE,
    RESEARCHER_ANON_RE as _RESEARCHER_ANON_RE,
    SCOPED_SUFFIX_RE as _SCOPED_SUFFIX_RE,
    SINGLE_LATIN_RE as _SINGLE_LATIN_RE,
)


def is_ambiguous_bare_name(name: str, entity_type: str) -> bool:
    s = name.strip()
    if not s:
        return False
    if _RESEARCHER_ANON_RE.search(s):
        return True
    if entity_type == "person":
        if _ANON_ZH_RE.match(s) or _SINGLE_LATIN_RE.match(s):
            return True
    if entity_type == "product" and s.lower() in AMBIGUOUS_PRODUCT_WORDS:
        return True
    return False


def resolve_root_entity(con: sqlite3.Connection, eid: int) -> int:
    seen: set[int] = set()
    cur = eid
    while cur not in seen:
        seen.add(cur)
        row = con.execute("SELECT merged_into_id FROM entities WHERE id = ?", (cur,)).fetchone()
        if not row or row["merged_into_id"] is None:
            return cur
        cur = int(row["merged_into_id"])
    return cur


def get_or_create_entity(
    con: sqlite3.Connection,
    raw_name: str,
    entity_type: str = "org",
    source: str = "auto_extract",
    *,
    upgrade_type: bool = False,
    lookup_aliases: list[str] | None = None,
    scope_article_id: int | None = None,
    official_domains: list[str] | None = None,
) -> int:
    name = (raw_name or "").strip()
    if not name:
        raise ValueError("empty entity name")

    ambiguous = is_ambiguous_bare_name(name, entity_type)
    candidates = [name] + [a.strip() for a in (lookup_aliases or []) if a and a.strip() and a.strip() != name]
    for cand in candidates:
        row = con.execute(
            """
            SELECT entity_id, locked FROM entity_aliases
            WHERE lower(alias) = lower(?)
            ORDER BY locked DESC,
                     CASE WHEN source = 'official_seed' THEN 0 ELSE 1 END,
                     CASE WHEN alias = ? THEN 0 ELSE 1 END,
                     alias ASC
            LIMIT 1
            """,
            (cand, cand),
        ).fetchone()
        if row:
            if ambiguous and cand == name and not row["locked"]:
                continue
            eid = resolve_root_entity(con, int(row["entity_id"]))
            erow = con.execute("SELECT entity_type FROM entities WHERE id = ?", (eid,)).fetchone()
            if not erow:
                continue
            if cand != name and erow["entity_type"] != entity_type and erow["entity_type"] != "org":
                continue
            if upgrade_type and entity_type != "org" and not ambiguous:
                con.execute(
                    """
                    UPDATE entities SET entity_type = ?
                    WHERE id = ? AND entity_type = 'org'
                      AND NOT EXISTS (SELECT 1 FROM entity_aliases WHERE entity_id = ? AND locked = 1)
                    """,
                    (entity_type, eid, eid),
                )
            if cand != name and not ambiguous:
                con.execute(
                    "INSERT OR IGNORE INTO entity_aliases(alias, entity_id, source, locked, created_at) VALUES (?, ?, ?, 0, ?)",
                    (name, eid, source, now_utc_iso()),
                )
            return eid

    if ambiguous and scope_article_id is not None:
        scoped_name = f"{name} [art#{scope_article_id}]"
        row = con.execute("SELECT id, merged_into_id FROM entities WHERE canonical_name = ?", (scoped_name,)).fetchone()
        if row:
            return resolve_root_entity(con, int(row["id"]))
        cur = con.execute(
            "INSERT INTO entities(canonical_name, entity_type, note) VALUES (?, ?, 'scoped:low_uniqueness')",
            (scoped_name, entity_type),
        )
        return int(cur.lastrowid or 0)

    row = con.execute(
        "SELECT id, entity_type FROM entities WHERE lower(canonical_name) = lower(?)", (name,)
    ).fetchone()
    if row:
        eid = resolve_root_entity(con, int(row["id"]))
        erow = con.execute("SELECT entity_type FROM entities WHERE id = ?", (eid,)).fetchone()
        if upgrade_type and erow and erow["entity_type"] == "org" and entity_type != "org":
            con.execute(
                """
                UPDATE entities SET entity_type = ?
                WHERE id = ? AND NOT EXISTS (SELECT 1 FROM entity_aliases WHERE entity_id = ? AND locked = 1)
                """,
                (entity_type, eid, eid),
            )
    else:
        dom_json = json.dumps(official_domains or [], ensure_ascii=False)
        cur = con.execute(
            "INSERT INTO entities(canonical_name, entity_type, official_domains) VALUES (?, ?, ?)",
            (name, entity_type, dom_json),
        )
        eid = int(cur.lastrowid or 0)

    con.execute(
        "INSERT OR IGNORE INTO entity_aliases(alias, entity_id, source, locked, created_at) VALUES (?, ?, ?, 0, ?)",
        (name, eid, source, now_utc_iso()),
    )
    return eid


def bootstrap_official_entities(facts: sqlite3.Connection, content_ro: sqlite3.Connection) -> None:
    """从 content.db.sources 读取声明式种子，确保 facts.db 重建后零失忆自举。"""
    rows = content_ro.execute(
        "SELECT id, official_domains, official_entity_seed FROM sources WHERE official_entity_seed IS NOT NULL AND intel_enabled = 1"
    ).fetchall()
    if not rows:
        return
    now_ts = now_utc_iso()
    with facts:
        for r in rows:
            try:
                seed = json.loads(str(r["official_entity_seed"]))
            except Exception:
                continue
            cname = str(seed.get("name") or "").strip()
            if not cname:
                continue
            etype = str(seed.get("type") or "org").strip()
            aliases = [str(a).strip() for a in (seed.get("aliases") or []) if str(a).strip()]
            try:
                raw_domains = json.loads(r["official_domains"] or "[]")
            except Exception:
                raw_domains = []
            if isinstance(raw_domains, str):
                raw_domains = [raw_domains]
            domains = [str(d).strip() for d in raw_domains if str(d).strip()] if isinstance(raw_domains, list) else []
            eid = get_or_create_entity(
                facts, cname, etype, source="official_seed", upgrade_type=True, official_domains=domains
            )
            if domains:
                existing_dom_row = facts.execute("SELECT official_domains FROM entities WHERE id = ?", (eid,)).fetchone()
                try:
                    existing_doms = json.loads((existing_dom_row["official_domains"] if existing_dom_row else None) or "[]")
                    if not isinstance(existing_doms, list):
                        existing_doms = []
                except Exception:
                    existing_doms = []
                merged_doms = list(dict.fromkeys([str(d).strip() for d in existing_doms if str(d).strip()] + domains))
                facts.execute("UPDATE entities SET official_domains = ? WHERE id = ?", (json.dumps(merged_doms, ensure_ascii=False), eid))
            facts.execute(
                "UPDATE entity_aliases SET source='official_seed', locked=1 WHERE entity_id=? AND lower(alias)=lower(?)",
                (eid, cname),
            )
            for al in aliases:
                facts.execute(
                    """
                    INSERT INTO entity_aliases(alias, entity_id, source, locked, created_at)
                    VALUES (?, ?, 'official_seed', 1, ?)
                    ON CONFLICT(alias) DO UPDATE SET entity_id=excluded.entity_id, source='official_seed', locked=1
                    """,
                    (al, eid, now_ts),
                )
            facts.execute(
                "INSERT OR IGNORE INTO source_entities(source_id, entity_id, role) VALUES (?, ?, 'official')",
                (str(r["id"]), eid),
            )


def prune_orphan_entities(con: sqlite3.Connection) -> int:
    """只清理既无引用、也非官方绑定、也非合并链跳板的孤儿实体。"""
    def _run() -> int:
        orphans = [
            int(r[0])
            for r in con.execute(
                """
                SELECT id FROM entities e
                WHERE e.merged_into_id IS NULL
                  AND NOT EXISTS (SELECT 1 FROM claim_entities ce WHERE ce.entity_id = e.id OR ce.initial_entity_id = e.id)
                  AND NOT EXISTS (SELECT 1 FROM source_entities se WHERE se.entity_id = e.id)
                  AND NOT EXISTS (SELECT 1 FROM entity_aliases ea WHERE ea.entity_id = e.id AND ea.locked = 1)
                  AND NOT EXISTS (SELECT 1 FROM entities child WHERE child.merged_into_id = e.id)
                  AND NOT EXISTS (SELECT 1 FROM entities child2 WHERE child2.affiliation_entity_id = e.id)
                """
            ).fetchall()
        ]
        if not orphans:
            return 0
        for i in range(0, len(orphans), 400):
            chunk = orphans[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            con.execute(f"DELETE FROM entity_aliases WHERE entity_id IN ({ph})", chunk)
            con.execute(f"DELETE FROM entities WHERE id IN ({ph})", chunk)
        return len(orphans)

    if con.in_transaction:
        return _run()
    with con:
        return _run()


def merge_entity_into(
    con: sqlite3.Connection,
    old_id: int,
    target_id: int,
    *,
    source: str = "cleanup_agent",
    lock_aliases: bool = False,
) -> dict[str, Any]:
    """软合并留壳：迁移活跃引用与别名，在 entities 上记 merged_into_id 与 merged_effective_at，并置空受影响文章 correlated_hash。"""

    def _run() -> dict[str, Any]:
        root_old = resolve_root_entity(con, old_id)
        root_tgt = resolve_root_entity(con, target_id)
        if root_old == root_tgt:
            return {"affected_articles": [], "merged": False}
        exists_cnt = con.execute(
            "SELECT COUNT(*) FROM entities WHERE id IN (?, ?)", (root_old, root_tgt)
        ).fetchone()[0]
        if exists_cnt != 2:
            raise ValueError(f"实体不存在: old_id={old_id} (root={root_old}), target_id={target_id} (root={root_tgt})")

        locked_row = con.execute(
            "SELECT 1 FROM entity_aliases WHERE entity_id = ? AND locked = 1 LIMIT 1", (root_old,)
        ).fetchone()
        if locked_row and source != "manual":
            raise RuntimeError(f"entity_id={root_old} 存在锁定别名，拒绝由 {source} 合并")

        affected_rows = con.execute(
            """
            SELECT DISTINCT c.article_id, i.effective_at
            FROM claim_entities ce
            JOIN claims c ON c.id = ce.claim_id
            JOIN ingest_log i ON i.article_id = c.article_id
            WHERE ce.entity_id = ?
            """,
            (root_old,),
        ).fetchall()
        affected_articles = sorted({int(r["article_id"]) for r in affected_rows})

        target_rows = con.execute(
            """
            SELECT DISTINCT c.article_id, i.effective_at
            FROM claim_entities ce
            JOIN claims c ON c.id = ce.claim_id
            JOIN ingest_log i ON i.article_id = c.article_id
            WHERE ce.entity_id = ?
            """,
            (root_tgt,),
        ).fetchall()
        target_articles = sorted({int(r["article_id"]) for r in target_rows})

        eff_dates = [str(r["effective_at"]) for r in affected_rows] + [str(r["effective_at"]) for r in target_rows]
        merged_eff = max(eff_dates) if eff_dates else now_utc_iso()
        now_ts = now_utc_iso()
        lock_flag = 1 if lock_aliases else 0

        # 合并 official_domains 并按需继承 affiliation_entity_id
        ent_pair = {
            int(r["id"]): r
            for r in con.execute(
                "SELECT id, official_domains, affiliation_entity_id FROM entities WHERE id IN (?, ?)",
                (root_old, root_tgt),
            ).fetchall()
        }
        old_ent = ent_pair.get(root_old)
        tgt_ent = ent_pair.get(root_tgt)
        if old_ent and tgt_ent:
            try:
                old_doms = json.loads(old_ent["official_domains"] or "[]")
                if not isinstance(old_doms, list):
                    old_doms = []
            except Exception:
                old_doms = []
            try:
                tgt_doms = json.loads(tgt_ent["official_domains"] or "[]")
                if not isinstance(tgt_doms, list):
                    tgt_doms = []
            except Exception:
                tgt_doms = []
            merged_doms = list(dict.fromkeys([str(d).strip() for d in tgt_doms + old_doms if str(d).strip()]))
            if merged_doms != tgt_doms:
                con.execute(
                    "UPDATE entities SET official_domains = ? WHERE id = ?",
                    (json.dumps(merged_doms, ensure_ascii=False), root_tgt),
                )
            old_aff = old_ent["affiliation_entity_id"]
            if tgt_ent["affiliation_entity_id"] is None and old_aff is not None and int(old_aff) != root_tgt:
                con.execute(
                    "UPDATE entities SET affiliation_entity_id = ? WHERE id = ?",
                    (int(old_aff), root_tgt),
                )

        # 迁移活跃指针（initial_entity_id 永久不动）
        con.execute(
            "UPDATE entity_aliases SET entity_id = ?, source = ?, locked = MAX(locked, ?) WHERE entity_id = ?",
            (root_tgt, source, lock_flag, root_old),
        )
        con.execute(
            "UPDATE entities SET affiliation_entity_id = CASE WHEN id = ? THEN NULL ELSE ? END WHERE affiliation_entity_id = ?",
            (root_tgt, root_tgt, root_old),
        )
        con.execute("UPDATE claim_entities SET entity_id = ? WHERE entity_id = ?", (root_tgt, root_old))
        con.execute(
            "UPDATE OR IGNORE source_entities SET entity_id = ? WHERE entity_id = ?",
            (root_tgt, root_old),
        )
        con.execute("DELETE FROM source_entities WHERE entity_id = ?", (root_old,))
        con.execute(
            "UPDATE OR IGNORE event_entities SET entity_id = ? WHERE entity_id = ?",
            (root_tgt, root_old),
        )
        con.execute("DELETE FROM event_entities WHERE entity_id = ?", (root_old,))

        # 仅失效跨越两批文章的 0 边台账（分批防超出 SQLite 参数上限），并将受影响文章的 correlated_hash 置 NULL
        if affected_articles and target_articles:
            chunk_sz = 200
            for i in range(0, len(affected_articles), chunk_sz):
                a_chunk = affected_articles[i : i + chunk_sz]
                ph_old = ",".join("?" for _ in a_chunk)
                for j in range(0, len(target_articles), chunk_sz):
                    t_chunk = target_articles[j : j + chunk_sz]
                    ph_tgt = ",".join("?" for _ in t_chunk)
                    con.execute(
                        f"""
                        DELETE FROM evaluated_pairs
                        WHERE (art_a IN ({ph_old}) AND art_b IN ({ph_tgt}))
                           OR (art_a IN ({ph_tgt}) AND art_b IN ({ph_old}))
                        """,
                        a_chunk + t_chunk + t_chunk + a_chunk,
                    )
        if affected_articles:
            for i in range(0, len(affected_articles), 400):
                chunk = affected_articles[i : i + 400]
                ph_a = ",".join("?" for _ in chunk)
                con.execute(f"UPDATE ingest_log SET correlated_hash = NULL WHERE article_id IN ({ph_a})", chunk)

        # 若 target 带单篇作用域后缀且已跨篇复用，去后缀转正并登记别名
        tgt_info = con.execute("SELECT canonical_name FROM entities WHERE id = ?", (root_tgt,)).fetchone()
        if tgt_info and _SCOPED_SUFFIX_RE.search(str(tgt_info["canonical_name"])):
            base_name = _SCOPED_SUFFIX_RE.sub("", str(tgt_info["canonical_name"])).strip()
            conflict = con.execute(
                "SELECT id FROM entities WHERE lower(canonical_name) = lower(?) AND id != ?",
                (base_name, root_tgt),
            ).fetchone()
            alias_conflict = con.execute(
                "SELECT 1 FROM entity_aliases WHERE lower(alias) = lower(?) AND entity_id != ?",
                (base_name, root_tgt),
            ).fetchone()
            if not conflict and not alias_conflict and base_name:
                con.execute(
                    "UPDATE entities SET canonical_name = ?, note = 'promoted_from_scoped' WHERE id = ?",
                    (base_name, root_tgt),
                )
                con.execute(
                    "INSERT OR IGNORE INTO entity_aliases(alias, entity_id, source, locked, created_at) VALUES (?, ?, ?, ?, ?)",
                    (base_name, root_tgt, source, lock_flag, now_ts),
                )

        # 在旧实体上留壳记下指向与双时间轴合并点，并清空旧隶属指针（不物理 DELETE，保护历史回放与外键）
        con.execute(
            "UPDATE entities SET merged_into_id = ?, merged_effective_at = ?, merged_at = ?, affiliation_entity_id = NULL WHERE id = ?",
            (root_tgt, merged_eff, now_ts, root_old),
        )
        return {"affected_articles": affected_articles, "merged": True}

    if con.in_transaction:
        return _run()
    with con:
        return _run()
