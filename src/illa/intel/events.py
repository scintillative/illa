"""基于一级主题分支的事件级聚簇（防早报/孤立假冲突跨话题粘连）、跨窗全量冷却防抖与归因式简报。"""

from __future__ import annotations

import concurrent.futures
import math
import sqlite3
from collections import defaultdict
from datetime import timedelta
from typing import Any

from illa.config import Settings, now_utc, now_utc_iso, parse_iso_utc, sha256_text
from illa.db import acquire_lock, open_facts
from illa.intel.refs import is_specific_ref
from illa.prompts import load_prompt
from illa.rules.intel import MULTI_TOPIC_BRANCH_THRESHOLD, ROUNDUP_KEYWORDS_LOWER

VALID_EVENT_STATUSES = frozenset({"open", "resolved", "archived"})
_CO_EVENT_REL_TYPES = frozenset({"same_origin", "corroborates", "chain_closure", "supersedes"})


def _compute_cluster_heat(
    source_latest: dict[str, str],
    ref_now,
    firsthand_sources: int,
    contradiction_count: int,
) -> float:
    """每独立信源至多 1 票（48h 指数衰减），叠加一手与冲突焦点权重。"""
    base = 0.0
    for ts in source_latest.values():
        age_hours = max(0.0, (ref_now - parse_iso_utc(ts)).total_seconds() / 3600.0)
        base += math.exp(-age_hours / 48.0)
    return round(base + 0.35 * firsthand_sources + 0.25 * min(contradiction_count, 4), 4)


def recalc_events_for_claims(con: sqlite3.Connection, claim_ids: set[int] | list[int]) -> list[int]:
    """删边或变更关系边后，同步重算受影响事件的跨源冲突数与热度分。"""
    cids = sorted({int(x) for x in claim_ids if x is not None})
    if not cids:
        return []
    affected_eids: set[int] = set()
    for i in range(0, len(cids), 400):
        chk = cids[i : i + 400]
        ph = ",".join("?" for _ in chk)
        for r in con.execute(f"SELECT DISTINCT event_id FROM event_claims WHERE claim_id IN ({ph})", chk).fetchall():
            affected_eids.add(int(r[0]))
    if not affected_eids:
        return []

    ref_now = now_utc()
    now_ts = ref_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    for eid in sorted(affected_eids):
        contra_cnt = int(
            con.execute(
                """
                SELECT COUNT(*) FROM claim_relations r
                JOIN event_claims ec1 ON ec1.event_id = ? AND ec1.claim_id = r.from_claim_id
                JOIN event_claims ec2 ON ec2.event_id = ? AND ec2.claim_id = r.to_claim_id
                WHERE r.relation_type = 'contradicts' AND r.from_article_id != r.to_article_id
                """,
                (eid, eid),
            ).fetchone()[0]
        )
        src_latest: dict[str, str] = {}
        firsthand: set[str] = set()
        for rf in con.execute(
            """
            SELECT ec.source_id, i.effective_at, c.is_firsthand
            FROM event_claims ec
            JOIN ingest_log i ON i.article_id = ec.article_id
            JOIN claims c ON c.id = ec.claim_id
            WHERE ec.event_id = ?
            """,
            (eid,),
        ).fetchall():
            sid = str(rf["source_id"])
            eff = str(rf["effective_at"])
            if sid not in src_latest or eff > src_latest[sid]:
                src_latest[sid] = eff
            if int(rf["is_firsthand"] or 0) == 1:
                firsthand.add(sid)
        new_heat = _compute_cluster_heat(src_latest, ref_now, len(firsthand), contra_cnt)
        con.execute(
            "UPDATE events SET contradiction_count = ?, heat_score = ?, updated_at = ? WHERE id = ?",
            (contra_cnt, new_heat, now_ts, eid),
        )
    return sorted(affected_eids)


def _select_claims_for_briefing(
    claims: list[Any],
    rels: list[Any],
    art_map: dict[int, Any],
    *,
    limit: int = 12,
) -> list[Any]:
    """事件简报陈述采样：优先冲突/演进边涉及节点与最新进展节点，避免热点滚雪球后新反转被旧 ID 截断。"""
    if len(claims) <= limit:
        return list(claims)

    conflict_cids: set[int] = set()
    for r in rels:
        if r["relation_type"] in ("contradicts", "supersedes"):
            if r["from_claim_id"] is not None:
                conflict_cids.add(int(r["from_claim_id"]))
            if r["to_claim_id"] is not None:
                conflict_cids.add(int(r["to_claim_id"]))

    def _eff(c: Any) -> str:
        art = art_map.get(int(c["article_id"]))
        return str(art["effective_at"]) if art is not None else ""

    selected: list[Any] = []
    seen_ids: set[int] = set()

    def _take(pool: list[Any], max_n: int) -> None:
        for c in pool:
            if len(selected) >= limit or max_n <= 0:
                break
            cid = int(c["id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            selected.append(c)
            max_n -= 1

    conflict_pool = sorted(
        [c for c in claims if int(c["id"]) in conflict_cids],
        key=lambda c: (_eff(c), int(c["is_firsthand"]), int(c["id"])),
        reverse=True,
    )
    _take(conflict_pool, max(4, limit // 2))

    latest_pool = sorted(
        claims,
        key=lambda c: (_eff(c), int(c["id"])),
        reverse=True,
    )
    _take(latest_pool, max(4, limit // 3))

    firsthand_pool = sorted(
        [c for c in claims if int(c["is_firsthand"]) == 1],
        key=lambda c: (_eff(c), int(c["id"])),
        reverse=True,
    )
    _take(firsthand_pool, limit - len(selected))
    _take(latest_pool, limit - len(selected))
    return selected


def _is_roundup_title(title: str) -> bool:
    t = (title or "").strip()
    t_low = t.lower()
    return any(k in t_low for k in ROUNDUP_KEYWORDS_LOWER) or (
        len(t) <= 12 and t.replace("-", "").isdigit()
    )


def _apply_live_heat(row: dict[str, Any], ref_now) -> dict[str, Any]:
    """基于上次落库时刻 updated_at 做单次增量 48h 指数衰减，避免与入库衰减双重叠加。"""
    base_ts = str(row.get("updated_at") or row.get("last_effective_at") or "")
    elapsed_hours = max(0.0, (ref_now - parse_iso_utc(base_ts)).total_seconds() / 3600.0)
    row["heat_score"] = round(float(row.get("heat_score") or 0.0) * math.exp(-elapsed_hours / 48.0), 4)
    return row


def _deterministic_title_summary(
    art_rows: list[Any],
    leaf_rows: list[Any],
    contradictions: int,
) -> tuple[str, str]:
    ordered = sorted(
        art_rows,
        key=lambda r: (0 if r["publisher_mode"] == "self_published" else 1, str(r["effective_at"])),
    )
    title = str(ordered[0]["title"]).strip()[:60] if ordered else "未命名事件"
    if len(ordered) >= 2 and _is_roundup_title(title) and leaf_rows:
        lead = str(leaf_rows[0]["content"]).strip()
        if len(lead) >= 8:
            title = lead[:36] + ("..." if len(lead) > 36 else "")

    snippets: list[str] = []
    seen_s: set[str] = set()
    for r in leaf_rows:
        cnt = str(r["content"] or "").strip()
        if not cnt or cnt in seen_s:
            continue
        seen_s.add(cnt)
        spk = str(r["speaker"] or "").strip()
        # 保留声称方归因前缀，避免无主语上帝视角定真伪
        item_txt = f"{spk}称：{cnt[:90]}" if spk and not cnt.startswith(spk) else cnt[:100]
        snippets.append(item_txt)
        if len(snippets) >= 3:
            break

    body = "；".join(snippets)
    if not body:
        srcs = list(dict.fromkeys(str(r["source_name"] or r["source_id"]) for r in art_rows))
        body = f"由 {'、'.join(srcs[:3])} 等来源报道"
    if contradictions:
        summary = f"{body}。（另有 {contradictions} 处来源间说法分歧）"
    else:
        summary = body if body.endswith(("。", "！", "？")) else f"{body}。"
    return title, summary[:400]


def build_events(
    settings: Settings,
    *,
    days: int = 7,
    min_sources: int = 2,
    use_llm: bool = True,
    workers: int = 3,
) -> int:
    """按一级主题分支聚簇（零 SQLite 大变量展开 + 防孤立跨话题冲突粘连 + 跨窗全量冷却防抖）。"""
    with acquire_lock(settings, "event"):
        cutoff = (now_utc() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        con = open_facts(settings)
        try:
            arts = con.execute(
                """
                SELECT * FROM ingest_log
                WHERE content_hash IS NOT NULL AND effective_at >= ?
                ORDER BY effective_at DESC, article_id DESC
                """,
                (cutoff,),
            ).fetchall()
            if not arts:
                return 0

            art_map: dict[int, Any] = {int(r["article_id"]): r for r in arts}

            all_claims = con.execute(
                """
                SELECT c.id, c.article_id, c.parent_id, c.node_code, c.node_role, c.is_firsthand, c.speaker, c.content
                FROM claims c
                JOIN ingest_log i ON i.article_id = c.article_id
                WHERE i.content_hash IS NOT NULL AND i.effective_at >= ?
                ORDER BY c.id
                """,
                (cutoff,),
            ).fetchall()
            if not all_claims:
                return 0

            claim_by_id = {int(c["id"]): c for c in all_claims}
            claims_by_art: dict[int, list[sqlite3.Row]] = defaultdict(list)
            for c in all_claims:
                claims_by_art[int(c["article_id"])].append(c)

            claim_to_unit: dict[int, int] = {}
            unit_claims: dict[int, list[sqlite3.Row]] = defaultdict(list)

            def _top_branch_id(cid: int) -> int:
                cur = cid
                seen: set[int] = set()
                while cur in claim_by_id and cur not in seen:
                    seen.add(cur)
                    pid = claim_by_id[cur]["parent_id"]
                    if pid is None or int(pid) not in claim_by_id:
                        return cur
                    pnode = claim_by_id[int(pid)]
                    if pnode["node_role"] == "root":
                        return cur
                    cur = int(pid)
                return cid

            for aid, clist in claims_by_art.items():
                art_row = art_map[aid]
                root_nodes = [c for c in clist if c["node_role"] == "root"]
                non_root = [c for c in clist if c["node_role"] != "root"]
                if not non_root:
                    continue
                top_branches = {_top_branch_id(int(c["id"])) for c in non_root}
                distinct_speakers = {str(c["speaker"] or "").strip() for c in non_root if str(c["speaker"] or "").strip()}
                is_roundup = _is_roundup_title(str(art_row["title"] or "")) or (
                    len(top_branches) >= MULTI_TOPIC_BRANCH_THRESHOLD
                    and (str(art_row["publisher_mode"]) == "media_or_aggregator" or len(distinct_speakers) >= 5)
                )
                if not is_roundup:
                    rep_unit = int(non_root[0]["id"])
                    for rn in root_nodes:
                        claim_to_unit[int(rn["id"])] = rep_unit
                    for c in non_root:
                        cid = int(c["id"])
                        claim_to_unit[cid] = rep_unit
                        unit_claims[rep_unit].append(c)
                else:
                    for c in non_root:
                        cid = int(c["id"])
                        uid = _top_branch_id(cid)
                        claim_to_unit[cid] = uid
                        unit_claims[uid].append(c)

            units = list(unit_claims.keys())
            if not units:
                return 0

            # 预加载窗口内实体（供 root_eids 与孤立冲突边同题校验复用）
            built_cids = set(claim_to_unit.keys())
            ent_merge_map: dict[int, int] = {}
            ent_name_by_id: dict[int, str] = {}
            for r in con.execute("SELECT id, canonical_name, merged_into_id FROM entities").fetchall():
                eid_i = int(r["id"])
                ent_name_by_id[eid_i] = str(r["canonical_name"] or "")
                if r["merged_into_id"] is not None:
                    ent_merge_map[eid_i] = int(r["merged_into_id"])

            def _resolve_root_mem(eid: int) -> int:
                cur = eid
                seen: set[int] = set()
                while cur in ent_merge_map and cur not in seen:
                    seen.add(cur)
                    cur = ent_merge_map[cur]
                return cur

            claim_root_ents: dict[int, set[int]] = defaultdict(set)
            unit_all_ents: dict[int, set[int]] = defaultdict(set)
            unit_specific_ents: dict[int, set[int]] = defaultdict(set)
            for r in con.execute(
                """
                SELECT ce.claim_id, ce.entity_id
                FROM claim_entities ce
                JOIN claims c ON c.id = ce.claim_id
                JOIN ingest_log i ON i.article_id = c.article_id
                WHERE i.content_hash IS NOT NULL AND i.effective_at >= ?
                """,
                (cutoff,),
            ).fetchall():
                cid_i = int(r["claim_id"])
                reid = _resolve_root_mem(int(r["entity_id"]))
                claim_root_ents[cid_i].add(reid)
                uid_i = claim_to_unit.get(cid_i)
                if uid_i is not None:
                    unit_all_ents[uid_i].add(reid)
                    if ent_name_by_id.get(reid, "") not in settings.broad_stop_entities:
                        unit_specific_ents[uid_i].add(reid)

            parent = {u: u for u in units}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a: int, b: int) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb

            rels = con.execute(
                """
                SELECT r.id, r.from_claim_id, r.to_claim_id, r.from_article_id, r.to_article_id,
                       r.relation_type, r.focus_point, r.rationale
                FROM claim_relations r
                JOIN ingest_log i1 ON i1.article_id = r.from_article_id
                JOIN ingest_log i2 ON i2.article_id = r.to_article_id
                WHERE r.from_article_id != r.to_article_id
                  AND i1.content_hash IS NOT NULL AND i1.effective_at >= ?
                  AND i2.content_hash IS NOT NULL AND i2.effective_at >= ?
                  AND r.from_claim_id IS NOT NULL AND r.to_claim_id IS NOT NULL
                """,
                (cutoff, cutoff),
            ).fetchall()

            # 通道 1a：强同事件边直接连通
            contradict_rels: list[sqlite3.Row] = []
            pair_edge_counts: dict[tuple[int, int], int] = defaultdict(int)
            for r in rels:
                u1 = claim_to_unit.get(int(r["from_claim_id"]))
                u2 = claim_to_unit.get(int(r["to_claim_id"]))
                if u1 is None or u2 is None:
                    continue
                pk = (u1, u2) if u1 <= u2 else (u2, u1)
                pair_edge_counts[pk] += 1
                if str(r["relation_type"]) in _CO_EVENT_REL_TYPES:
                    union(u1, u2)
                else:
                    contradict_rels.append(r)

            # 通道 2：共享跨源特定硬锚点
            ref_rows = con.execute(
                """
                SELECT r.ref_type, r.ref_value, r.claim_id, r.article_id, i.source_id
                FROM claim_refs r
                JOIN ingest_log i ON i.article_id = r.article_id
                WHERE i.content_hash IS NOT NULL AND i.effective_at >= ?
                """,
                (cutoff,),
            ).fetchall()
            ref_buckets: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
            for rr in ref_rows:
                rt, rv = str(rr["ref_type"]), str(rr["ref_value"])
                if not is_specific_ref(rt, rv):
                    continue
                if rt == "url" and any(seg in rv.lower() for seg in ("/specials/", "/topic/", "/tag/", "/category/")):
                    continue
                uid = claim_to_unit.get(int(rr["claim_id"]))
                if uid is not None:
                    ref_buckets[(rt, rv)].append((uid, str(rr["source_id"])))
            for _, group in ref_buckets.items():
                distinct_srcs = {s for _, s in group}
                distinct_units = sorted({u for u, _ in group})
                if len(distinct_srcs) >= 2 and 2 <= len(distinct_units) <= 15:
                    head = distinct_units[0]
                    for other_u in distinct_units[1:]:
                        union(head, other_u)

            # 通道 1b：孤立单条 contradicts 边同题门控——若两端均抽出了实体却连 1 个非宽泛专有实体都不共享，拒绝跨话题硬粘
            for r in contradict_rels:
                u1 = claim_to_unit.get(int(r["from_claim_id"]))
                u2 = claim_to_unit.get(int(r["to_claim_id"]))
                if u1 is None or u2 is None:
                    continue
                if find(u1) == find(u2):
                    continue
                pk = (u1, u2) if u1 <= u2 else (u2, u1)
                if pair_edge_counts[pk] >= 2:
                    union(u1, u2)
                    continue
                has_both_ents = bool(unit_all_ents.get(u1)) and bool(unit_all_ents.get(u2))
                if not has_both_ents or bool(unit_specific_ents.get(u1, set()) & unit_specific_ents.get(u2, set())):
                    union(u1, u2)

            comps: dict[int, list[int]] = defaultdict(list)
            for u in units:
                comps[find(u)].append(u)

            rels_by_root: dict[int, list[sqlite3.Row]] = defaultdict(list)
            for r in rels:
                u1 = claim_to_unit.get(int(r["from_claim_id"]))
                u2 = claim_to_unit.get(int(r["to_claim_id"]))
                if u1 is not None and u2 is not None:
                    r1, r2 = find(u1), find(u2)
                    if r1 == r2:
                        rels_by_root[r1].append(r)

            existing_events = con.execute("SELECT * FROM events WHERE status != 'archived'").fetchall()
            existing_by_key = {str(e["cluster_key"]): e for e in existing_events}
            existing_by_id = {int(e["id"]): e for e in existing_events}
            existing_claims_by_eid: dict[int, set[int]] = defaultdict(set)
            claim_to_existing_eids: dict[int, list[int]] = defaultdict(list)
            for ec in con.execute(
                """
                SELECT ec.event_id, ec.claim_id
                FROM event_claims ec
                JOIN events e ON e.id = ec.event_id
                WHERE e.status != 'archived'
                """
            ).fetchall():
                ev_id = int(ec["event_id"])
                cid = int(ec["claim_id"])
                existing_claims_by_eid[ev_id].add(cid)
                claim_to_existing_eids[cid].append(ev_id)

            cluster_jobs: list[dict[str, Any]] = []
            claimed_event_ids: set[int] = set()
            ref_now = now_utc()

            for root_u, comp_units in sorted(comps.items(), key=lambda kv: -len(kv[1])):
                comp_claims: list[Any] = []
                for u in comp_units:
                    comp_claims.extend(unit_claims[u])
                comp_claims.sort(key=lambda c: (-int(c["is_firsthand"]), int(c["id"])))
                comp_aids = sorted({int(c["article_id"]) for c in comp_claims})
                comp_arts: list[Any] = [art_map[a] for a in comp_aids]
                unique_srcs = {str(r["source_id"]) for r in comp_arts}

                if len(unique_srcs) < min_sources:
                    continue

                comp_cids = {int(c["id"]) for c in comp_claims}
                comp_rels: list[Any] = list(rels_by_root.get(root_u, []))

                root_eids_set: set[int] = set()
                for cid in comp_cids:
                    root_eids_set.update(claim_root_ents.get(cid, ()))
                root_eids = sorted(root_eids_set)

                new_ckey = sha256_text(",".join(str(cid) for cid in sorted(comp_cids)))[:24]
                ckey = new_ckey

                matched_ev = existing_by_key.get(ckey)
                if matched_ev and int(matched_ev["id"]) in claimed_event_ids:
                    matched_ev = None
                if not matched_ev:
                    overlap_counts: dict[int, int] = defaultdict(int)
                    for cid in comp_cids:
                        for ev_id in claim_to_existing_eids.get(cid, ()):
                            if ev_id not in claimed_event_ids:
                                overlap_counts[ev_id] += 1
                    best_ov = 0.0
                    for ev_id, inter_cnt in overlap_counts.items():
                        ev_set = existing_claims_by_eid.get(ev_id)
                        if not ev_set:
                            continue
                        ev_in_win = ev_set & built_cids
                        denom = max(len(comp_cids), len(ev_in_win) if ev_in_win else len(ev_set))
                        ov = inter_cnt / denom
                        if ov >= 0.5 and (inter_cnt >= 2 or inter_cnt == len(ev_in_win)) and ov > best_ov:
                            best_ov = ov
                            matched_ev = existing_by_id.get(ev_id)

                incremental_merge = False
                ev_existing_cids: set[int] = set()
                summary_arts = comp_arts
                summary_claims = comp_claims
                summary_rels = comp_rels
                eff_unique_srcs = unique_srcs

                if matched_ev:
                    ev_id_m = int(matched_ev["id"])
                    claimed_event_ids.add(ev_id_m)
                    ckey = str(matched_ev["cluster_key"])
                    ev_existing_cids = existing_claims_by_eid.get(ev_id_m, set())
                    older_cids = sorted(ev_existing_cids - built_cids)
                    if older_cids:
                        incremental_merge = True
                        # 补齐窗外历史成员、一手报道与跨窗冲突边，确保冷却比较与重算简报基于完整事实全景
                        extra_claims: list[sqlite3.Row] = []
                        for i in range(0, len(older_cids), 400):
                            chk = older_cids[i : i + 400]
                            ph_o = ",".join("?" for _ in chk)
                            extra_claims.extend(
                                con.execute(
                                    f"SELECT id, article_id, parent_id, node_code, node_role, is_firsthand, speaker, content FROM claims WHERE id IN ({ph_o})",
                                    chk,
                                ).fetchall()
                            )
                        older_aids = sorted({int(c["article_id"]) for c in extra_claims if int(c["article_id"]) not in art_map})
                        for i in range(0, len(older_aids), 400):
                            chk_a = older_aids[i : i + 400]
                            ph_oa = ",".join("?" for _ in chk_a)
                            for ar in con.execute(f"SELECT * FROM ingest_log WHERE article_id IN ({ph_oa})", chk_a).fetchall():
                                art_map[int(ar["article_id"])] = ar

                        merged_cids_sorted = sorted(ev_existing_cids | comp_cids)
                        merged_claims_map = {int(c["id"]): c for c in extra_claims}
                        for c in comp_claims:
                            merged_claims_map[int(c["id"])] = c
                        summary_claims = sorted(
                            merged_claims_map.values(),
                            key=lambda c: (-int(c["is_firsthand"]), int(c["id"])),
                        )
                        merged_aids = sorted({int(c["article_id"]) for c in summary_claims if int(c["article_id"]) in art_map})
                        summary_arts = [art_map[a] for a in merged_aids]
                        eff_unique_srcs = {str(r["source_id"]) for r in summary_arts}

                        # 拉取涉及全量成员的跨篇边（含新报道撞旧一手声明的跨窗边）
                        rel_seen: set[int] = set()
                        full_rels: list[sqlite3.Row] = []
                        cids_set_all = set(merged_cids_sorted)
                        for i in range(0, len(merged_cids_sorted), 400):
                            chk_r = merged_cids_sorted[i : i + 400]
                            ph_r = ",".join("?" for _ in chk_r)
                            for rr in con.execute(
                                f"""
                                SELECT id, from_claim_id, to_claim_id, from_article_id, to_article_id,
                                       relation_type, focus_point, rationale
                                FROM claim_relations
                                WHERE from_article_id != to_article_id
                                  AND from_claim_id IN ({ph_r}) AND to_claim_id IS NOT NULL
                                """,
                                chk_r,
                            ).fetchall():
                                rid_i = int(rr["id"])
                                if rid_i not in rel_seen and int(rr["to_claim_id"]) in cids_set_all:
                                    rel_seen.add(rid_i)
                                    full_rels.append(rr)
                        summary_rels = full_rels

                contradiction_cnt = sum(1 for r in summary_rels if r["relation_type"] == "contradicts")
                if incremental_merge and matched_ev is not None:
                    prev_contra_early = int(matched_ev["contradiction_count"] or 0)
                    if not (comp_cids - ev_existing_cids) and contradiction_cnt == prev_contra_early:
                        continue

                source_latest: dict[str, str] = {}
                firsthand_srcs: set[str] = set()
                for r in summary_arts:
                    sid = str(r["source_id"])
                    eff = str(r["effective_at"])
                    if sid not in source_latest or eff > source_latest[sid]:
                        source_latest[sid] = eff
                for c in summary_claims:
                    if int(c["is_firsthand"]) == 1 and int(c["article_id"]) in art_map:
                        firsthand_srcs.add(str(art_map[int(c["article_id"])]["source_id"]))

                effs = [str(r["effective_at"]) for r in summary_arts]
                first_eff, last_eff = min(effs), max(effs)
                if incremental_merge and matched_ev is not None:
                    first_eff = min(first_eff, str(matched_ev["first_effective_at"]))
                    last_eff = max(last_eff, str(matched_ev["last_effective_at"]))
                heat = _compute_cluster_heat(source_latest, ref_now, len(firsthand_srcs), contradiction_cnt)

                has_existing_summary = (
                    matched_ev is not None
                    and bool(str(matched_ev["title"] or "").strip())
                    and bool(str(matched_ev["summary"] or "").strip())
                )
                exact_unchanged = (
                    has_existing_summary
                    and not incremental_merge
                    and ev_existing_cids == comp_cids
                    and int(matched_ev["claim_count"] or 0) == len(summary_claims)
                    and int(matched_ev["contradiction_count"] or 0) == contradiction_cnt
                )
                cooldown_hours = float(getattr(settings, "event_brief_cooldown_hours", 6.0))
                cooldown_reuse = False
                prev_summary_updated_at: str | None = None
                if has_existing_summary and matched_ev is not None:
                    prev_summary_updated_at = (
                        matched_ev["summary_updated_at"]
                        if "summary_updated_at" in matched_ev.keys() and matched_ev["summary_updated_at"]
                        else matched_ev["updated_at"]
                    )
                    if not exact_unchanged and cooldown_hours > 0 and prev_summary_updated_at:
                        elapsed_h = max(0.0, (ref_now - parse_iso_utc(str(prev_summary_updated_at))).total_seconds() / 3600.0)
                        prev_contra = int(matched_ev["contradiction_count"] or 0)
                        prev_srcs = int(matched_ev["unique_sources"] or 0)
                        has_major_update = (contradiction_cnt > prev_contra) or (len(eff_unique_srcs) >= prev_srcs + 2)
                        if elapsed_h < cooldown_hours and not has_major_update:
                            cooldown_reuse = True

                reuse_existing_summary = exact_unchanged or cooldown_reuse
                if reuse_existing_summary and matched_ev is not None:
                    fallback_title = str(matched_ev["title"])
                    fallback_sum = str(matched_ev["summary"])
                else:
                    fallback_title, fallback_sum = _deterministic_title_summary(summary_arts, summary_claims, contradiction_cnt)

                cluster_jobs.append(
                    {
                        "cluster_key": ckey,
                        "incremental_merge": incremental_merge,
                        "arts": summary_arts,
                        "claims": summary_claims,
                        "new_claims": comp_claims,
                        "rels": summary_rels,
                        "eids": root_eids,
                        "first_eff": first_eff,
                        "last_eff": last_eff,
                        "unique_sources": len(eff_unique_srcs),
                        "claim_count": len(summary_claims),
                        "contradiction_count": contradiction_cnt,
                        "heat_score": heat,
                        "fallback_title": fallback_title,
                        "fallback_summary": fallback_sum,
                        "reuse_title": str(matched_ev["title"]) if (matched_ev is not None and reuse_existing_summary) else None,
                        "reuse_summary": str(matched_ev["summary"]) if (matched_ev is not None and reuse_existing_summary) else None,
                        "prev_summary_updated_at": prev_summary_updated_at if reuse_existing_summary else None,
                        "existing_verdict": matched_ev["verdict"] if matched_ev else None,
                        "existing_status": str(matched_ev["status"]) if matched_ev else "open",
                    }
                )
        finally:
            con.close()

        import threading

        ev_prompt = load_prompt("event_summary", settings.prompts_dir)
        quota_hit = threading.Event()

        def _summarize_job(job: dict[str, Any]) -> tuple[str, str, bool]:
            if job.get("reuse_title") and job.get("reuse_summary"):
                return str(job["reuse_title"]), str(job["reuse_summary"]), True
            if not (use_llm and settings.llm_api_key) or quota_hit.is_set():
                return job["fallback_title"], job["fallback_summary"], False
            from illa.llm import QuotaExhaustedError, chat_json

            sorted_arts = sorted(job["arts"], key=lambda r: str(r["effective_at"]), reverse=True)
            lines = ["【关联报道】"]
            for r in sorted_arts[:8]:
                lines.append(f"- [{r['source_name'] or r['source_id']}] {r['title']} ({str(r['effective_at'])[:10]})")
            sampled_claims = _select_claims_for_briefing(job["claims"], job["rels"], art_map, limit=12)
            lines.append("\n【各方事实陈述摘录】")
            for c in sampled_claims:
                tag = "一手" if int(c["is_firsthand"]) else "转述"
                lines.append(f"- [{tag} | {c['speaker']}] {c['content']}")
            if job["rels"]:
                sorted_rels = sorted(
                    job["rels"],
                    key=lambda r: (0 if r["relation_type"] == "contradicts" else (1 if r["relation_type"] == "supersedes" else 2), -int(r["id"])),
                )
                lines.append("\n【跨源核验与分歧边】")
                for rel in sorted_rels[:8]:
                    focus = f"（焦点: {rel['focus_point']}）" if rel["focus_point"] else ""
                    lines.append(f"- {rel['relation_type']}{focus}: {rel['rationale']}")
            try:
                obj, _ = chat_json(
                    settings,
                    [
                        {"role": "system", "content": ev_prompt},
                        {"role": "user", "content": "\n".join(lines)},
                    ],
                    model=settings.llm_model,
                    temperature=0.2,
                )
                t = str(obj.get("title") or "").strip()
                s = str(obj.get("summary") or "").strip()
                if t and s:
                    return t[:120], s[:600], False
            except QuotaExhaustedError as qexc:
                if not quota_hit.is_set():
                    quota_hit.set()
                    print(f"[event][WARN] 上游配额耗尽，本轮剩余事件直接回退确定性汇总: {qexc}")
            except Exception as exc:
                print(f"[event][WARN] LLM 摘要失败，回退确定性汇总: {exc}")
            return job["fallback_title"], job["fallback_summary"], False

        if cluster_jobs:
            if use_llm and settings.llm_api_key and workers > 1 and len(cluster_jobs) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
                    summaries = list(pool.map(_summarize_job, cluster_jobs))
            else:
                summaries = [_summarize_job(j) for j in cluster_jobs]
        else:
            summaries = []

        con = open_facts(settings)
        try:
            now_ts = now_utc_iso()
            with con:
                for job, (title, summary, reused) in zip(cluster_jobs, summaries):
                    sum_ts = (
                        str(job["prev_summary_updated_at"])
                        if reused and job.get("prev_summary_updated_at")
                        else now_ts
                    )
                    con.execute(
                        """
                        INSERT INTO events(
                            cluster_key, title, summary, first_effective_at, last_effective_at,
                            unique_sources, claim_count, contradiction_count, heat_score,
                            status, verdict, summary_updated_at, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(cluster_key) DO UPDATE SET
                            title = excluded.title,
                            summary = excluded.summary,
                            first_effective_at = excluded.first_effective_at,
                            last_effective_at = excluded.last_effective_at,
                            unique_sources = excluded.unique_sources,
                            claim_count = excluded.claim_count,
                            contradiction_count = excluded.contradiction_count,
                            heat_score = excluded.heat_score,
                            summary_updated_at = excluded.summary_updated_at,
                            updated_at = excluded.updated_at
                        """,
                        (
                            job["cluster_key"], title, summary, job["first_eff"], job["last_eff"],
                            job["unique_sources"], job["claim_count"], job["contradiction_count"],
                            job["heat_score"], job["existing_status"], job["existing_verdict"],
                            sum_ts, now_ts, now_ts,
                        ),
                    )
                    ev_row = con.execute("SELECT id FROM events WHERE cluster_key = ?", (job["cluster_key"],)).fetchone()
                    if not ev_row:
                        continue
                    eid = int(ev_row["id"])
                    if not job.get("incremental_merge"):
                        con.execute("DELETE FROM event_claims WHERE event_id = ?", (eid,))
                        con.execute("DELETE FROM event_entities WHERE event_id = ?", (eid,))
                    write_claims = job["new_claims"] if job.get("incremental_merge") else job["claims"]
                    if write_claims:
                        con.executemany(
                            "INSERT OR IGNORE INTO event_claims(event_id, claim_id, article_id, source_id) VALUES (?, ?, ?, ?)",
                            [(eid, int(c["id"]), int(c["article_id"]), str(art_map[int(c["article_id"])]["source_id"])) for c in write_claims],
                        )
                    if job["eids"]:
                        con.executemany(
                            "INSERT OR IGNORE INTO event_entities(event_id, entity_id) VALUES (?, ?)",
                            [(eid, ent_id) for ent_id in job["eids"]],
                        )
                    if job.get("incremental_merge"):
                        recalc_events_for_claims(con, [int(write_claims[0]["id"])] if write_claims else [])
                        cnt_row = con.execute(
                            "SELECT COUNT(*) AS cc, COUNT(DISTINCT source_id) AS us FROM event_claims WHERE event_id = ?",
                            (eid,),
                        ).fetchone()
                        if cnt_row:
                            con.execute(
                                "UPDATE events SET claim_count = ?, unique_sources = ? WHERE id = ?",
                                (int(cnt_row["cc"]), int(cnt_row["us"]), eid),
                            )
                active_keys = {job["cluster_key"] for job in cluster_jobs}
                for ev in existing_events:
                    ev_id = int(ev["id"])
                    if str(ev["cluster_key"]) in active_keys or ev_id in claimed_event_ids:
                        continue
                    ev_cids = existing_claims_by_eid.get(ev_id, set())
                    if ev_cids <= built_cids:
                        cur_del = con.execute(
                            "DELETE FROM events WHERE id = ? AND (verdict IS NULL OR verdict = '')",
                            (ev_id,),
                        )
                        if cur_del.rowcount == 0:
                            con.execute(
                                "UPDATE events SET status = 'archived', updated_at = ? WHERE id = ? AND verdict IS NOT NULL AND verdict != ''",
                                (now_ts, ev_id),
                            )
            return len(cluster_jobs)
        finally:
            con.close()


def list_events(
    settings: Settings,
    *,
    status: str | None = None,
    limit: int = 20,
    only_conflicts: bool = False,
    since: str | None = None,
) -> list[dict[str, Any]]:
    if not settings.facts_db.is_file() or limit <= 0:
        return []
    con = open_facts(settings, readonly=True)
    try:
        where_sql = "WHERE 1=1"
        params: list[Any] = []
        if status and status != "all":
            where_sql += " AND status = ?"
            params.append(status)
        elif status != "all":
            where_sql += " AND status != 'archived'"
        if only_conflicts:
            where_sql += " AND contradiction_count > 0"
        if since:
            where_sql += " AND last_effective_at >= ?"
            params.append(since)
        ref_now = now_utc()
        light_rows = [
            _apply_live_heat(dict(r), ref_now)
            for r in con.execute(
                f"SELECT id, heat_score, updated_at, last_effective_at FROM events {where_sql}",
                params,
            ).fetchall()
        ]
        light_rows.sort(key=lambda r: (r["heat_score"], str(r["last_effective_at"])), reverse=True)
        top_rows = light_rows[:limit]
        if not top_rows:
            return []
        top_ids = [int(r["id"]) for r in top_rows]
        heat_by_id = {int(r["id"]): float(r["heat_score"]) for r in top_rows}
        full_map: dict[int, dict[str, Any]] = {}
        for i in range(0, len(top_ids), 400):
            chk = top_ids[i : i + 400]
            ph = ",".join("?" for _ in chk)
            for r in con.execute(f"SELECT * FROM events WHERE id IN ({ph})", chk).fetchall():
                full_map[int(r["id"])] = dict(r)
        out: list[dict[str, Any]] = []
        for eid in top_ids:
            row = full_map.get(eid)
            if row is not None:
                row["heat_score"] = heat_by_id[eid]
                out.append(row)
        return out
    finally:
        con.close()


def get_event_detail(settings: Settings, event_id: int, *, con: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    if con is None and not settings.facts_db.is_file():
        return None
    own_con = con is None
    if con is None:
        con = open_facts(settings, readonly=True)
    try:
        ev = con.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if not ev:
            return None
        d = _apply_live_heat(dict(ev), now_utc())
        d["articles"] = [
            dict(r)
            for r in con.execute(
                """
                SELECT DISTINCT i.article_id, i.source_id, i.source_name, i.publisher_mode,
                       i.title, i.article_url, i.effective_at
                FROM event_claims ec
                JOIN ingest_log i ON i.article_id = ec.article_id
                WHERE ec.event_id = ?
                ORDER BY i.effective_at DESC
                """,
                (event_id,),
            ).fetchall()
        ]
        # 零参数展开查询事件内部关系边，直走 event_claims 索引，绝不触 SQLite 参数上限
        d["relations"] = [
            dict(r)
            for r in con.execute(
                """
                SELECT r.*,
                       COALESCE(i1.source_name, i1.source_id, '') AS from_source_name,
                       COALESCE(i1.title, '') AS from_title,
                       COALESCE(c1.speaker, '') AS from_speaker,
                       COALESCE(i2.source_name, i2.source_id, '') AS to_source_name,
                       COALESCE(i2.title, '') AS to_title,
                       COALESCE(c2.speaker, '') AS to_speaker
                FROM claim_relations r
                JOIN event_claims ec1 ON ec1.event_id = ? AND ec1.claim_id = r.from_claim_id
                JOIN event_claims ec2 ON ec2.event_id = ? AND ec2.claim_id = r.to_claim_id
                LEFT JOIN ingest_log i1 ON i1.article_id = r.from_article_id
                LEFT JOIN ingest_log i2 ON i2.article_id = r.to_article_id
                LEFT JOIN claims c1 ON c1.id = r.from_claim_id
                LEFT JOIN claims c2 ON c2.id = r.to_claim_id
                ORDER BY r.id DESC
                """,
                (event_id, event_id),
            ).fetchall()
        ]
        conflict_cids = {
            int(c)
            for r in d["relations"]
            if r.get("relation_type") == "contradicts"
            for c in (r.get("from_claim_id"), r.get("to_claim_id"))
            if c is not None
        }
        # 过滤无实质内容的空壳 relay，按冲突优先 + 一手 + 最新时间倒序展示
        raw_claims = [
            dict(r)
            for r in con.execute(
                """
                SELECT c.*, ec.source_id, COALESCE(i.source_name, ec.source_id) AS source_name,
                       COALESCE(i.effective_at, '') AS article_effective_at
                FROM event_claims ec
                JOIN claims c ON c.id = ec.claim_id
                LEFT JOIN ingest_log i ON i.article_id = c.article_id
                WHERE ec.event_id = ? AND c.node_role != 'relay'
                ORDER BY i.effective_at DESC, c.id DESC
                """,
                (event_id,),
            ).fetchall()
        ]
        raw_claims.sort(
            key=lambda c: (
                1 if int(c["id"]) in conflict_cids else 0,
                int(c["is_firsthand"] or 0),
                str(c.get("article_effective_at") or ""),
                int(c["id"]),
            ),
            reverse=True,
        )
        d["claims"] = raw_claims
        d["entities"] = [
            dict(r)
            for r in con.execute(
                """
                SELECT e.id, e.canonical_name, e.entity_type
                FROM event_entities ee
                JOIN entities e ON e.id = ee.entity_id
                WHERE ee.event_id = ?
                ORDER BY e.id
                """,
                (event_id,),
            ).fetchall()
        ]
        return d
    finally:
        if own_con:
            con.close()


def format_event_detail(settings: Settings, event_id: int) -> str:
    d = get_event_detail(settings, event_id)
    if not d:
        return f"未找到事件 #{event_id}"
    lines = [
        f"=== Event #{d['id']} [heat={d['heat_score']} | {d['status']}] ===",
        f"标题: {d['title']}",
        f"时间窗: {d['first_effective_at'][:10]} ~ {d['last_effective_at'][:10]} | 独立信源: {d['unique_sources']} | 陈述: {d['claim_count']} | 冲突: {d['contradiction_count']}",
        f"摘要: {d['summary']}",
    ]
    if d.get("verdict"):
        lines.append(f"人工裁定: {d['verdict']}")
    if d["articles"]:
        lines.append("\n--- 关联报道 ---")
        for a in d["articles"]:
            lines.append(f"  [art#{a['article_id']}] ({a['source_name'] or a['source_id']}) {a['effective_at'][:10]} | {a['title']}")
    if d["claims"]:
        lines.append("\n--- 各方陈述 ---")
        for c in d["claims"][:20]:
            tag = "一手" if c["is_firsthand"] else "转述"
            lines.append(f"  [#{c['id']} art#{c['article_id']} | {tag} | {c['speaker']}] {c['content']}")
    if d["relations"]:
        lines.append("\n--- 跨源边 ---")
        for rel in d["relations"]:
            focus = f" [焦点: {rel['focus_point']}]" if rel["focus_point"] else ""
            lines.append(f"  [edge#{rel['id']} {rel['relation_type']}]{focus} {rel['rationale']}")
    return "\n".join(lines)


def render_briefing(settings: Settings, *, days: int = 3, limit: int = 10) -> str:
    if not settings.facts_db.is_file():
        return "暂无事件数据（facts.db 尚未初始化）"
    cutoff = (now_utc() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = list_events(settings, limit=limit, since=cutoff)
    if not rows:
        return f"最近 {days} 天内暂无跨源聚簇事件（可先运行 `illa event build` 生成）。"
    lines = [f"=== 灼见近期客观热点简报（近 {days} 天 Top {len(rows)}） ==="]
    for idx, r in enumerate(rows, 1):
        c_tag = f" | ⚠ 冲突 {r['contradiction_count']}" if int(r["contradiction_count"]) > 0 else ""
        lines.append(
            f"\n{idx}. [#{r['id']} | 热度 {r['heat_score']:.2f} | {r['unique_sources']} 源{c_tag}] {r['title']}\n"
            f"   {r['summary']}"
        )
        if r["verdict"]:
            lines.append(f"   [裁定] {r['verdict']}")
    return "\n".join(lines)


def set_event_verdict(settings: Settings, event_id: int, verdict: str | None, *, status: str = "resolved") -> bool:
    if status not in VALID_EVENT_STATUSES:
        raise ValueError(f"非法事件状态: {status}")
    if not settings.facts_db.is_file():
        return False
    con = open_facts(settings)
    try:
        with con:
            row = con.execute("SELECT heat_score, updated_at, last_effective_at, verdict FROM events WHERE id = ?", (event_id,)).fetchone()
            if not row:
                return False
            ref_now = now_utc()
            decayed = _apply_live_heat(dict(row), ref_now)["heat_score"]
            new_verdict = row["verdict"] if verdict is None else (verdict.strip() or None)
            cur = con.execute(
                "UPDATE events SET verdict = ?, status = ?, heat_score = ?, updated_at = ? WHERE id = ?",
                (new_verdict, status, decayed, ref_now.strftime("%Y-%m-%dT%H:%M:%SZ"), event_id),
            )
            return cur.rowcount > 0
    finally:
        con.close()
