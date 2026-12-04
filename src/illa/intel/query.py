"""跨库只读联合检索、数据列级瘦身/硬删墓碑及人工纠偏操作。"""

from __future__ import annotations

import sqlite3
from datetime import timedelta

from illa.config import Settings, now_utc, now_utc_iso
from illa.db import acquire_lock, has_attached_facts, open_combined_ro, open_content, open_facts
from illa.intel.correlate import SYMMETRIC_REL_TYPES, VALID_REL_TYPES, _compute_edge_effective_at
from illa.intel.entities import merge_entity_into, prune_orphan_entities, resolve_root_entity
from illa.reader.search import _escape_like, search_articles  # noqa: F401 复用于 CLI 与 API 导出


def format_article_detail(settings: Settings, article_id: int) -> str:
    con = open_combined_ro(settings)
    try:
        has_facts = has_attached_facts(con)
        art = con.execute(
            "SELECT a.*, s.name AS source_name, s.publisher_mode FROM articles a JOIN sources s ON s.id = a.source_id WHERE a.id = ?",
            (article_id,),
        ).fetchone()
        lines: list[str] = []
        if art:
            lines.append(f"=== Article #{article_id} ({art['source_name']} | {art['publisher_mode']}) ===")
            lines.append(f"标题: {art['title']}")
            lines.append(f"链接: {art['link']}")
            lines.append(f"发布: {art['published_at']} | 公开基准: {art['effective_at']} | 状态: {art['content_state']}")
            if art["summary_human"]:
                lines.append(f"人类速览: {art['summary_human']}")
            if art["summary_ai"]:
                lines.append(f"AI速览:\n{art['summary_ai']}")
            revs = con.execute("SELECT recorded_at, old_hash FROM article_revisions WHERE article_id = ?", (article_id,)).fetchall()
            if revs:
                lines.append(f"改稿快照: {len(revs)} 次")
        elif has_facts:
            ing = con.execute("SELECT * FROM facts.ingest_log WHERE article_id = ?", (article_id,)).fetchone()
            if not ing:
                return f"未找到 article_id={article_id}"
            lines.append(f"=== Article #{article_id} [仅事实库留存] ({ing['source_name']}) ===")
            lines.append(f"标题: {ing['title']} | 公开基准: {ing['effective_at']}")
        else:
            return f"未找到 article_id={article_id}"

        if has_facts:
            nodes = con.execute(
                "SELECT * FROM facts.claims WHERE article_id = ? ORDER BY id", (article_id,)
            ).fetchall()
            if nodes:
                lines.append("\n--- 事实树 ---")
                by_parent: dict[int | None, list[sqlite3.Row]] = {}
                for n in nodes:
                    by_parent.setdefault(n["parent_id"], []).append(n)
                rels = con.execute(
                    """
                    SELECT r.*
                    FROM facts.claim_relations r
                    WHERE r.from_article_id = ? OR r.to_article_id = ?
                    ORDER BY r.id
                    """,
                    (article_id, article_id),
                ).fetchall()
                rels_by_cid: dict[int, list[str]] = {}
                for rel in rels:
                    fcid, tcid = rel["from_claim_id"], rel["to_claim_id"]
                    rtype = str(rel["relation_type"])
                    focus = f" [焦点: {rel['focus_point']}]" if rel["focus_point"] else ""
                    lock_tag = "[锁]" if rel["locked"] else ""
                    if rel["from_article_id"] == article_id and fcid is not None:
                        rels_by_cid.setdefault(int(fcid), []).append(
                            f"[edge#{rel['id']}{lock_tag}] ->({rtype})-> art#{rel['to_article_id']}{focus} | {rel['rationale']}"
                        )
                    if rel["to_article_id"] == article_id and tcid is not None:
                        rels_by_cid.setdefault(int(tcid), []).append(
                            f"[edge#{rel['id']}{lock_tag}] <-({rtype})<- art#{rel['from_article_id']}{focus} | {rel['rationale']}"
                        )

                visited_nodes: set[int] = set()

                def _walk(pid: int | None, depth: int) -> None:
                    for n in by_parent.get(pid, []):
                        cid = int(n["id"])
                        if cid in visited_nodes:
                            continue
                        visited_nodes.add(cid)
                        indent = "  " * depth
                        tag = "发布动作" if n["node_role"] == "root" else ("一手发布" if n["is_firsthand"] else "媒体转述")
                        et = n["event_time"] or "-"
                        lines.append(f"{indent}[{n['node_code']} #{cid} | {tag} | {et} | {n['speaker']}] {n['content']}")
                        for msg in rels_by_cid.get(cid, []):
                            lines.append(f"{indent}   ↳ {msg}")
                        _walk(cid, depth + 1)

                _walk(None, 0)
        return "\n".join(lines)
    finally:
        con.close()


def format_entity_timeline(settings: Settings, query: str) -> str:
    facts = open_facts(settings, readonly=True)
    try:
        if query.isdigit():
            ents = facts.execute("SELECT * FROM entities WHERE id = ?", (int(query),)).fetchall()
        else:
            like_q = f"%{_escape_like(query)}%"
            ents = facts.execute(
                """
                SELECT DISTINCT e.*
                FROM entities e LEFT JOIN entity_aliases ea ON ea.entity_id = e.id
                WHERE (lower(e.canonical_name) LIKE lower(?) ESCAPE '\\' OR lower(ea.alias) LIKE lower(?) ESCAPE '\\')
                  AND e.merged_into_id IS NULL
                """,
                (like_q, like_q),
            ).fetchall()
        if not ents:
            return f"未找到匹配实体: {query}"
        lines: list[str] = []
        seen_roots: set[int] = set()
        for e in ents:
            raw_eid = int(e["id"])
            eid = resolve_root_entity(facts, raw_eid)
            if eid in seen_roots:
                continue
            seen_roots.add(eid)
            root_row = e if eid == raw_eid else (facts.execute("SELECT * FROM entities WHERE id = ?", (eid,)).fetchone() or e)
            merged_note = f" (由 #{raw_eid} 合并至此)" if eid != raw_eid else ""
            lines.append(f"=== 实体 #{eid}: {root_row['canonical_name']} ({root_row['entity_type']}){merged_note} ===")
            rows = facts.execute(
                """
                SELECT DISTINCT c.*, i.effective_at, ce.role AS ent_role
                FROM claim_entities ce
                JOIN claims c ON c.id = ce.claim_id
                JOIN ingest_log i ON i.article_id = c.article_id
                WHERE ce.entity_id = ?
                ORDER BY i.effective_at DESC, c.id ASC
                """,
                (eid,),
            ).fetchall()
            for r in rows:
                tag = "一手" if r["is_firsthand"] else "转述"
                et = r["event_time"] or "-"
                lines.append(f"  [art#{r['article_id']} {r['effective_at'][:10]} | #{r['id']}({r['node_code']}) {tag} | {r['ent_role']} | {et} | {r['speaker']}] {r['content']}")
        return "\n".join(lines)
    finally:
        facts.close()


def format_edges(settings: Settings, *, rel_type: str = "contradicts", limit: int = 30) -> str:
    facts = open_facts(settings, readonly=True)
    try:
        sql = """
            SELECT r.*
            FROM claim_relations r
        """
        params: list = []
        if rel_type != "all":
            sql += " WHERE r.relation_type = ?"
            params.append(rel_type)
        sql += " ORDER BY r.effective_at DESC, r.id DESC LIMIT ?"
        params.append(limit)
        rows = facts.execute(sql, params).fetchall()
        if not rows:
            return f"暂无 {rel_type} 关系边"
        lines: list[str] = []
        for r in rows:
            focus = f" [焦点: {r['focus_point']}]" if r["focus_point"] else ""
            lock_tag = "[锁]" if r["locked"] else ""
            lines.append(
                f"[edge#{r['id']}{lock_tag} {r['relation_type']} | {r['effective_at'][:10]}]{focus}\n"
                f"  A(art#{r['from_article_id']}): {r['from_quote']}\n"
                f"  B(art#{r['to_article_id']}): {r['to_quote']}\n"
                f"  依据: {r['rationale']}"
            )
        return "\n".join(lines)
    finally:
        facts.close()


def add_manual_edge(
    settings: Settings,
    from_cid: int,
    to_cid: int,
    rel_type: str,
    rationale: str,
    *,
    focus: str | None = None,
) -> int:
    if rel_type not in VALID_REL_TYPES:
        raise ValueError(f"非法关系类型: {rel_type}")
    if from_cid == to_cid:
        raise ValueError("禁止建立指向自身的自环关系边")
    facts = open_facts(settings)
    try:
        c1 = facts.execute("SELECT c.*, i.effective_at FROM claims c JOIN ingest_log i ON i.article_id=c.article_id WHERE c.id=?", (from_cid,)).fetchone()
        c2 = facts.execute("SELECT c.*, i.effective_at FROM claims c JOIN ingest_log i ON i.article_id=c.article_id WHERE c.id=?", (to_cid,)).fetchone()
        if not c1 or not c2:
            raise ValueError("from_claim_id 或 to_claim_id 不存在")
        if str(c1["node_role"]) == "root" or str(c2["node_role"]) == "root":
            raise ValueError("严禁对 root 根节点建立关系边")
        if rel_type == "chain_closure":
            if int(c1["is_firsthand"]) == 0 and int(c2["is_firsthand"]) == 1:
                from_cid, to_cid = to_cid, from_cid
                c1, c2 = c2, c1
            elif not (int(c1["is_firsthand"]) == 1 and int(c2["is_firsthand"]) == 0):
                raise ValueError("chain_closure 必须由一手官方节点指向二手转述节点")
        if rel_type == "supersedes":
            from illa.intel.correlate import _is_supersedes_inverted

            if _is_supersedes_inverted(dict(c1), dict(c2)):
                from_cid, to_cid = to_cid, from_cid
                c1, c2 = c2, c1
            if int(c1["is_firsthand"]) == 0 and int(c2["is_firsthand"]) == 1:
                raise ValueError("严禁建立二手转述推翻一手官方公告的 supersedes 边")
        if rel_type in SYMMETRIC_REL_TYPES and from_cid > to_cid:
            from_cid, to_cid = to_cid, from_cid
            c1, c2 = c2, c1
        aid_a, aid_b = int(c1["article_id"]), int(c2["article_id"])
        eff = _compute_edge_effective_at(facts, aid_a, aid_b, str(c1["effective_at"]), str(c2["effective_at"]))
        now_ts = now_utc_iso()
        with facts:
            facts.execute(
                """
                INSERT INTO claim_relations(
                    from_claim_id, to_claim_id, from_article_id, to_article_id,
                    from_quote, to_quote, relation_type, focus_point, rationale,
                    created_by, locked, effective_at, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual', 1, ?, ?)
                ON CONFLICT(from_claim_id, to_claim_id, relation_type)
                WHERE from_claim_id IS NOT NULL AND to_claim_id IS NOT NULL
                DO UPDATE SET
                    created_by = 'manual',
                    locked = 1,
                    focus_point = COALESCE(excluded.focus_point, claim_relations.focus_point),
                    rationale = excluded.rationale,
                    effective_at = MAX(claim_relations.effective_at, excluded.effective_at)
                """,
                (
                    from_cid, to_cid, aid_a, aid_b,
                    str(c1["content"])[:200], str(c2["content"])[:200],
                    rel_type, focus, rationale, eff, now_ts,
                ),
            )
            row = facts.execute(
                "SELECT id FROM claim_relations WHERE from_claim_id=? AND to_claim_id=? AND relation_type=?",
                (from_cid, to_cid, rel_type),
            ).fetchone()
            return int(row["id"]) if row else 0
    finally:
        facts.close()


def lock_or_delete_edge(settings: Settings, edge_id: int, *, delete: bool = False) -> bool:
    from illa.intel.events import recalc_events_for_claims

    facts = open_facts(settings)
    try:
        with facts:
            if delete:
                row = facts.execute(
                    "SELECT from_claim_id, to_claim_id FROM claim_relations WHERE id = ?",
                    (edge_id,),
                ).fetchone()
                cur = facts.execute("DELETE FROM claim_relations WHERE id = ?", (edge_id,))
                if cur.rowcount > 0 and row:
                    cids = [int(c) for c in (row["from_claim_id"], row["to_claim_id"]) if c is not None]
                    if cids:
                        recalc_events_for_claims(facts, cids)
            else:
                cur = facts.execute("UPDATE claim_relations SET locked = 1 WHERE id = ?", (edge_id,))
            return cur.rowcount > 0
    finally:
        facts.close()


def manual_merge_entity(settings: Settings, old_id: int, target_id: int, *, lock: bool = True) -> dict:
    facts = open_facts(settings)
    try:
        if not facts.execute("SELECT 1 FROM entities WHERE id = ?", (old_id,)).fetchone():
            raise ValueError(f"待合并实体 #{old_id} 不存在")
        if not facts.execute("SELECT 1 FROM entities WHERE id = ?", (target_id,)).fetchone():
            raise ValueError(f"目标实体 #{target_id} 不存在")
        return merge_entity_into(facts, old_id, target_id, source="manual", lock_aliases=lock)
    finally:
        facts.close()


def lock_alias(settings: Settings, alias: str, entity_id: int) -> None:
    facts = open_facts(settings)
    try:
        if not facts.execute("SELECT 1 FROM entities WHERE id = ?", (entity_id,)).fetchone():
            raise ValueError(f"实体 #{entity_id} 不存在")
        root_eid = resolve_root_entity(facts, entity_id)
        with facts:
            facts.execute(
                """
                INSERT INTO entity_aliases(alias, entity_id, source, locked, created_at)
                VALUES (?, ?, 'manual', 1, ?)
                ON CONFLICT(alias) DO UPDATE SET entity_id=excluded.entity_id, source='manual', locked=1
                """,
                (alias.strip(), root_eid, now_utc_iso()),
            )
    finally:
        facts.close()


def _cleanup_events_after_purge(fcon: sqlite3.Connection, affected_event_ids: list[int] | None = None) -> None:
    """硬删文章/信源后，同步清理受影响的已变空或计数失真的 events 残壳。"""
    if affected_event_ids is not None and not affected_event_ids:
        return
    now_ts = now_utc_iso()
    if affected_event_ids is not None:
        uniq_eids = sorted(set(affected_event_ids))
        ph = ",".join("?" for _ in uniq_eids)
        ev_rows = fcon.execute(
            f"""
            SELECT e.id, e.verdict,
                   (SELECT COUNT(*) FROM event_claims ec WHERE ec.event_id = e.id) AS cc,
                   (SELECT COUNT(DISTINCT ec.source_id) FROM event_claims ec WHERE ec.event_id = e.id) AS us
            FROM events e
            WHERE e.id IN ({ph})
            """,
            uniq_eids,
        ).fetchall()
    else:
        ev_rows = fcon.execute(
            """
            SELECT e.id, e.verdict,
                   (SELECT COUNT(*) FROM event_claims ec WHERE ec.event_id = e.id) AS cc,
                   (SELECT COUNT(DISTINCT ec.source_id) FROM event_claims ec WHERE ec.event_id = e.id) AS us
            FROM events e
            """
        ).fetchall()
    for ev in ev_rows:
        ev_id = int(ev["id"])
        cc = int(ev["cc"] or 0)
        us = int(ev["us"] or 0)
        if cc == 0 or (us < 2 and not ev["verdict"]):
            if not ev["verdict"]:
                fcon.execute("DELETE FROM events WHERE id = ?", (ev_id,))
            else:
                fcon.execute(
                    "UPDATE events SET claim_count = 0, unique_sources = 0, contradiction_count = 0, status = 'archived', updated_at = ? WHERE id = ?",
                    (now_ts, ev_id),
                )
        else:
            contra_cnt = fcon.execute(
                """
                SELECT COUNT(*) FROM claim_relations r
                WHERE r.relation_type = 'contradicts'
                  AND r.from_article_id != r.to_article_id
                  AND EXISTS (SELECT 1 FROM event_claims ec1 WHERE ec1.event_id = ? AND ec1.claim_id = r.from_claim_id)
                  AND EXISTS (SELECT 1 FROM event_claims ec2 WHERE ec2.event_id = ? AND ec2.claim_id = r.to_claim_id)
                """,
                (ev_id, ev_id),
            ).fetchone()[0]
            fcon.execute(
                """
                DELETE FROM event_entities
                WHERE event_id = ?
                  AND entity_id NOT IN (
                      SELECT DISTINCT ce.entity_id
                      FROM event_claims ec
                      JOIN claim_entities ce ON ce.claim_id = ec.claim_id
                      WHERE ec.event_id = ?
                  )
                """,
                (ev_id, ev_id),
            )
            fcon.execute(
                "UPDATE events SET claim_count = ?, unique_sources = ?, contradiction_count = ? WHERE id = ?",
                (cc, us, int(contra_cnt), ev_id),
            )


def prune_content(
    settings: Settings,
    *,
    before_days: int = 90,
    drop_text: bool = False,
) -> int:
    """列级瘦身：保留壳行、跳过收藏；仅 --drop-text（限已入 facts.ingest_log）才清 content_text 并置 pruned。"""
    cutoff = (now_utc() - timedelta(days=before_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with acquire_lock(settings, "prune"):
        extracted_ids: set[int] = set()
        if drop_text and settings.facts_db.is_file():
            fcon = open_facts(settings, readonly=True)
            try:
                extracted_ids = {int(r[0]) for r in fcon.execute("SELECT article_id FROM ingest_log WHERE content_hash IS NOT NULL").fetchall()}
            finally:
                fcon.close()

        con = open_content(settings)
        try:
            if drop_text:
                rows = con.execute(
                    "SELECT id, title, content_text, summary_human, summary_ai FROM articles WHERE is_starred = 0 AND effective_at < ? AND content_state != 'pruned'",
                    (cutoff,),
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT id, title, content_text, summary_human, summary_ai FROM articles
                    WHERE is_starred = 0 AND effective_at < ? AND content_state != 'pruned'
                      AND (raw_content IS NOT NULL OR content_html IS NOT NULL OR raw_rss_content IS NOT NULL OR translated_html IS NOT NULL)
                    """,
                    (cutoff,),
                ).fetchall()
            target_rows = [r for r in rows if (not drop_text or int(r["id"]) in extracted_ids)]
            count = len(target_rows)
            if count > 0:
                with con:
                    for i in range(0, count, 500):
                        chunk = target_rows[i : i + 500]
                        aids = [int(r["id"]) for r in chunk]
                        ph = ",".join("?" for _ in aids)
                        if drop_text:
                            con.execute(
                                f"""
                                UPDATE articles
                                SET raw_content=NULL, content_html=NULL, content_text=NULL,
                                    raw_rss_content=NULL, translated_html=NULL, content_state='pruned'
                                WHERE id IN ({ph})
                                """,
                                aids,
                            )
                            con.execute(f"DELETE FROM articles_fts WHERE article_id IN ({ph})", aids)
                        else:
                            con.execute(
                                f"""
                                UPDATE articles
                                SET raw_content=NULL, content_html=NULL, raw_rss_content=NULL, translated_html=NULL
                                WHERE id IN ({ph})
                                """,
                                aids,
                            )
                            con.execute(f"DELETE FROM articles_fts WHERE article_id IN ({ph})", aids)
                            con.executemany(
                                "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (?, ?, ?, '', ?, ?)",
                                [
                                    (int(r["id"]), str(r["title"] or ""), str(r["content_text"] or ""), str(r["summary_human"] or ""), str(r["summary_ai"] or ""))
                                    for r in chunk
                                ],
                            )
                        con.execute(f"DELETE FROM article_revisions WHERE article_id IN ({ph})", aids)
                    con.execute("INSERT INTO articles_fts(articles_fts) VALUES('optimize')")
            return count
        finally:
            con.close()


def purge_article_hard(settings: Settings, article_id: int) -> bool:
    """人工硬删单篇垃圾：先写 ignored_items 墓碑防诈尸，再清理 content.db 与 facts.db。"""
    with acquire_lock(settings, "prune"):
        con = open_content(settings)
        try:
            art = con.execute("SELECT source_id, guid, link FROM articles WHERE id = ?", (article_id,)).fetchone()
            if art:
                now_ts = now_utc_iso()
                with con:
                    con.execute(
                        "INSERT OR IGNORE INTO ignored_items(source_id, item_key, reason, created_at) VALUES (?, ?, 'purge_hard', ?)",
                        (str(art["source_id"]), str(art["guid"]), now_ts),
                    )
                    if art["link"]:
                        con.execute(
                            "INSERT OR IGNORE INTO ignored_items(source_id, item_key, reason, created_at) VALUES (?, ?, 'purge_hard', ?)",
                            (str(art["source_id"]), str(art["link"]), now_ts),
                        )
                    con.execute("DELETE FROM articles_fts WHERE article_id = ?", (article_id,))
                    con.execute("DELETE FROM articles WHERE id = ?", (article_id,))
        finally:
            con.close()

        deleted_facts = False
        if settings.facts_db.is_file():
            fcon = open_facts(settings)
            try:
                with fcon:
                    aff_eids = [
                        int(r[0])
                        for r in fcon.execute(
                            "SELECT DISTINCT event_id FROM event_claims WHERE article_id = ?", (article_id,)
                        ).fetchall()
                    ]
                    cur = fcon.execute("DELETE FROM ingest_log WHERE article_id = ?", (article_id,))
                    deleted_facts = cur.rowcount > 0
                    _cleanup_events_after_purge(fcon, aff_eids)
                    prune_orphan_entities(fcon)
            finally:
                fcon.close()
        return bool(art) or deleted_facts


def purge_source_hard(settings: Settings, source_id: str) -> int:
    """人工硬删纯垃圾源（先写墓碑防 sources.yaml 重同步复活，且严禁清空 source_daily_health 历史心跳）。"""
    with acquire_lock(settings, "prune"):
        con = open_content(settings)
        try:
            arts = con.execute("SELECT id, guid, link FROM articles WHERE source_id = ?", (source_id,)).fetchall()
            now_ts = now_utc_iso()
            tombstones: list[tuple[str, str, str]] = []
            for r in arts:
                tombstones.append((source_id, str(r["guid"]), now_ts))
                if r["link"]:
                    tombstones.append((source_id, str(r["link"]), now_ts))
            with con:
                if tombstones:
                    con.executemany(
                        "INSERT OR IGNORE INTO ignored_items(source_id, item_key, reason, created_at) VALUES (?, ?, 'purge_source_hard', ?)",
                        tombstones,
                    )
                con.execute("DELETE FROM articles_fts WHERE article_id IN (SELECT id FROM articles WHERE source_id = ?)", (source_id,))
                con.execute("DELETE FROM articles WHERE source_id = ?", (source_id,))
                con.execute("UPDATE sources SET status = 'archived', updated_at = ? WHERE id = ?", (now_ts, source_id))
        finally:
            con.close()

        if settings.facts_db.is_file():
            fcon = open_facts(settings)
            try:
                with fcon:
                    aff_eids = [
                        int(r[0])
                        for r in fcon.execute(
                            "SELECT DISTINCT event_id FROM event_claims WHERE source_id = ?", (source_id,)
                        ).fetchall()
                    ]
                    fcon.execute("DELETE FROM source_entities WHERE source_id = ?", (source_id,))
                    fcon.execute("DELETE FROM ingest_log WHERE source_id = ?", (source_id,))
                    _cleanup_events_after_purge(fcon, aff_eids)
                    prune_orphan_entities(fcon)
            finally:
                fcon.close()
        return len(arts)
