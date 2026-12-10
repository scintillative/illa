"""跨源与篇内碰撞校验：硬锚点 + Contextualized Leaf MaxSim + 局部低频实体补充 + 同源降级护栏 + 乐观 CAS 写边。"""

from __future__ import annotations

import concurrent.futures
import re
import sqlite3
import threading
from datetime import timedelta
from typing import Any

import numpy as np

from illa.config import Settings, now_utc, now_utc_iso, parse_iso_utc
from illa.db import acquire_lock, open_facts
from illa.intel.refs import is_specific_ref
from illa.llm import QuotaExhaustedError, chat_json, decide_systemone
from illa.prompts import load_prompt
from illa.rules.intel import (
    GENERIC_NOISE_ENTITIES,
    looks_like_media_outlet,
    norm_media_key as _norm_media_key,
    split_parallel_speakers,
)

VALID_REL_TYPES = frozenset({"chain_closure", "same_origin", "corroborates", "contradicts", "supersedes"})
SYMMETRIC_REL_TYPES = frozenset({"same_origin", "corroborates", "contradicts"})

_BARE_HASH_ID_RE = re.compile(r"(?:#|id\s*=\s*)\d{1,9}\b", re.IGNORECASE)


def _strip_leaked_node_ids(text: str | None, candidate_ids: tuple[int, int]) -> str:
    if not text:
        return ""
    s = _BARE_HASH_ID_RE.sub("", text)
    for cid in candidate_ids:
        if cid >= 10:
            # 仅剥离明显当成节点代号裸写的数字（避免误删年份 2026 等：年份若等于 cid 极罕见，限定后接动词/冒号或位于句首/分号后）
            s = re.sub(rf"(?:^|(?<=[；;，,（(]))\s*{cid}\s*(?=明确|补充|指出|表示|称|报道|提到|：|:)", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ；;，,")
    return s


def _render_tree_for_llm(
    con: sqlite3.Connection, article_id: int
) -> tuple[str, dict[int, dict[str, Any]], tuple[str, str, str]]:
    ing = con.execute(
        "SELECT article_id, source_id, source_name, title, publisher_mode, effective_at, content_hash, extractor_id, processed_at FROM ingest_log WHERE article_id = ?",
        (article_id,),
    ).fetchone()
    if not ing or not ing["content_hash"]:
        return "", {}, ("", "", "")
    nodes = con.execute(
        "SELECT id, parent_id, node_code, node_role, is_firsthand, speaker, event_time, content FROM claims WHERE article_id = ? ORDER BY id",
        (article_id,),
    ).fetchall()
    by_parent: dict[int | None, list[sqlite3.Row]] = {}
    node_ids = {int(n["id"]) for n in nodes}
    for n in nodes:
        pid = int(n["parent_id"]) if n["parent_id"] is not None and int(n["parent_id"]) in node_ids else None
        by_parent.setdefault(pid, []).append(n)
    ordered_nodes: list[sqlite3.Row] = []
    visited_nids: set[int] = set()

    def _walk(pid: int | None) -> None:
        for child in by_parent.get(pid, ()):
            cid_w = int(child["id"])
            if cid_w in visited_nids:
                continue
            visited_nids.add(cid_w)
            ordered_nodes.append(child)
            _walk(cid_w)

    _walk(None)
    for n in nodes:
        if int(n["id"]) not in visited_nids:
            ordered_nodes.append(n)
    nodes = ordered_nodes
    refs = con.execute("SELECT claim_id, ref_type, ref_value FROM claim_refs WHERE article_id = ?", (article_id,)).fetchall()
    refs_by_cid: dict[int, list[str]] = {}
    specific_refs_by_cid: dict[int, set[tuple[str, str]]] = {}
    for r in refs:
        cid_r = int(r["claim_id"])
        rt, rv = str(r["ref_type"]), str(r["ref_value"])
        refs_by_cid.setdefault(cid_r, []).append(f"{rt}:{rv}")
        if is_specific_ref(rt, rv):
            specific_refs_by_cid.setdefault(cid_r, set()).add((rt, rv))

    src_name = str(ing["source_name"] or ing["source_id"])
    art_title = str(ing["title"] or "")
    lines = [
        f"### 文章 article_id={article_id} | 来源: {src_name} ({ing['publisher_mode']}) | 标题: 《{art_title}》 | 公开时间: {ing['effective_at']}"
    ]
    meta: dict[int, dict[str, Any]] = {}
    for n in nodes:
        cid = int(n["id"])
        meta[cid] = {
            "article_id": article_id,
            "parent_id": int(n["parent_id"]) if n["parent_id"] is not None else None,
            "source_id": str(ing["source_id"]),
            "source_name": src_name,
            "title": art_title,
            "publisher_mode": str(ing["publisher_mode"]),
            "node_role": str(n["node_role"]),
            "is_firsthand": int(n["is_firsthand"]),
            "speaker": str(n["speaker"] or "").strip(),
            "event_time": n["event_time"],
            "effective_at": str(ing["effective_at"]),
            "content": str(n["content"]),
            "refs": specific_refs_by_cid.get(cid, set()),
        }
        pid = n["parent_id"] or "NULL"
        et = n["event_time"] or "-"
        rf = f" | refs={','.join(refs_by_cid[cid])}" if cid in refs_by_cid else ""
        lines.append(
            f"- id={cid} (code={n['node_code']}, parent={pid}, role={n['node_role']}, 1st={n['is_firsthand']}, time={et}, speaker={n['speaker']}): {n['content']}{rf}"
        )
    snap = (str(ing["content_hash"]), str(ing["extractor_id"] or ""), str(ing["processed_at"] or ""))
    return "\n".join(lines), meta, snap


def _decode_vec_matrix(blobs: list[bytes], dim: int) -> np.ndarray:
    """一次性连续内存反序列化 float16 BLOB 列表为 float32 矩阵（避免逐行 np.vstack）。"""
    return np.frombuffer(b"".join(blobs), dtype=np.float16).reshape(len(blobs), dim).astype(np.float32)


def _build_window_emb_pool(
    con: sqlite3.Connection,
    model_id: str,
    min_iso: str,
    max_iso: str,
) -> dict[str, Any] | None:
    """批处理共享时间窗向量池：一次拉取窗口内候选向量并按 effective_at 排序，供多篇目标复用。"""
    rows = con.execute(
        """
        SELECT e.article_id, e.claim_id, i.source_id, e.effective_at, e.vec
        FROM claim_embeddings e
        JOIN ingest_log i ON i.article_id = e.article_id AND i.content_hash IS NOT NULL
        WHERE e.model_id = ? AND e.effective_at BETWEEN ? AND ?
        ORDER BY e.effective_at ASC
        LIMIT 25001
        """,
        (model_id, min_iso, max_iso),
    ).fetchall()
    if not rows or len(rows) > 25000:
        return None
    dim = len(rows[0]["vec"]) // 2
    if dim <= 0:
        return None
    valid = [r for r in rows if len(r["vec"]) == dim * 2]
    if not valid:
        return None
    eff_strs = [str(r["effective_at"]) for r in valid]
    ts_arr = np.fromiter((parse_iso_utc(s).timestamp() for s in eff_strs), dtype=np.float64, count=len(valid))
    aid_arr = np.fromiter((int(r["article_id"]) for r in valid), dtype=np.int64, count=len(valid))
    cid_arr = np.fromiter((int(r["claim_id"]) for r in valid), dtype=np.int64, count=len(valid))
    srcs = [str(r["source_id"]) for r in valid]
    mat = _decode_vec_matrix([bytes(r["vec"]) for r in valid], dim)
    return {
        "dim": dim,
        "eff_strs": eff_strs,
        "ts": ts_arr,
        "aids": aid_arr,
        "cids": cid_arr,
        "srcs": srcs,
        "mat": mat,
    }


def find_candidates_for_article(
    settings: Settings,
    con: sqlite3.Connection,
    article_id: int,
    *,
    window_days: int | None = None,
    sim_threshold: float | None = None,
    max_pairs: int | None = None,
    top_k_cross: int | None = None,
    top_k_same: int | None = None,
    low_freq_window_days: int | None = None,
    low_freq_max_articles: int | None = None,
    emb_pool: dict[str, Any] | None = None,
    pair_seed_cids: dict[tuple[int, int], set[int]] | None = None,
) -> list[tuple[int, int, str]]:
    """三路召回：1) 硬锚点直撞；2) Leaf Embedding Per-Leaf MaxSim；3) 局部时间窗低频实体补充（全阈值可配置）。"""
    eff_window_days = int(window_days if window_days is not None else getattr(settings, "correlate_window_days", 14))
    eff_sim_threshold = float(sim_threshold if sim_threshold is not None else getattr(settings, "correlate_sim_threshold", 0.72))
    eff_max_pairs = int(max_pairs if max_pairs is not None else getattr(settings, "correlate_max_pairs", 12))
    eff_top_k_cross = int(top_k_cross if top_k_cross is not None else getattr(settings, "correlate_top_k_cross", 2))
    eff_top_k_same = int(top_k_same if top_k_same is not None else getattr(settings, "correlate_top_k_same", 1))
    eff_lf_days = int(low_freq_window_days if low_freq_window_days is not None else getattr(settings, "correlate_low_freq_window_days", 15))
    eff_lf_max = int(low_freq_max_articles if low_freq_max_articles is not None else getattr(settings, "correlate_low_freq_max_articles", 5))

    ing = con.execute(
        "SELECT article_id, source_id, effective_at, content_hash FROM ingest_log WHERE article_id = ?",
        (article_id,),
    ).fetchone()
    if not ing or not ing["content_hash"]:
        return []

    eff_dt = parse_iso_utc(str(ing["effective_at"]))
    w_start = (eff_dt - timedelta(days=eff_window_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    w_end = (eff_dt + timedelta(days=eff_window_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    src_self = str(ing["source_id"])

    reasons: dict[tuple[int, int], set[str]] = {}
    pair_sims: dict[tuple[int, int], float] = {}
    hard_anchor_pairs: set[tuple[int, int]] = set()

    def add_pair(other: int, reason: str, sim: float = 0.0, *, hard: bool = False, seeds: tuple[int, ...] = ()) -> None:
        if other == article_id:
            return
        k = (article_id, other) if article_id < other else (other, article_id)
        reasons.setdefault(k, set()).add(reason)
        if hard:
            hard_anchor_pairs.add(k)
        if sim > pair_sims.get(k, 0.0):
            pair_sims[k] = sim
        if pair_seed_cids is not None and seeds:
            pair_seed_cids.setdefault(k, set()).update(seeds)

    # 路一：确定性硬锚点直撞
    ref_rows = con.execute(
        """
        SELECT DISTINCT r2.article_id AS other_id, r1.claim_id AS self_cid, r2.claim_id AS other_cid, r1.ref_type, r1.ref_value
        FROM claim_refs r1
        JOIN claim_refs r2 ON r1.ref_type = r2.ref_type AND r1.ref_value = r2.ref_value
        JOIN ingest_log i2 ON i2.article_id = r2.article_id AND i2.content_hash IS NOT NULL
        WHERE r1.article_id = ? AND r2.article_id != ?
        ORDER BY CASE r1.ref_type WHEN 'cve' THEN 0 WHEN 'doc_no' THEN 1 WHEN 'repo_release' THEN 2 ELSE 3 END
        LIMIT 500
        """,
        (article_id, article_id),
    ).fetchall()
    for r in ref_rows:
        if is_specific_ref(str(r["ref_type"]), str(r["ref_value"])):
            add_pair(
                int(r["other_id"]),
                f"硬锚点({r['ref_type']}:{str(r['ref_value'])[:48]})",
                hard=True,
                seeds=(int(r["self_cid"]), int(r["other_cid"])),
            )

    # 路二：Leaf Embedding Per-Leaf MaxSim
    q_rows = con.execute(
        "SELECT claim_id, vec FROM claim_embeddings WHERE article_id = ? AND model_id = ?",
        (article_id, settings.embed_model),
    ).fetchall()
    if q_rows:
        dim = len(q_rows[0]["vec"]) // 2
        q_valid = [(int(r["claim_id"]), bytes(r["vec"])) for r in q_rows if len(r["vec"]) == dim * 2]
        if dim > 0 and q_valid:
            q_cids = [x[0] for x in q_valid]
            q_mat = _decode_vec_matrix([x[1] for x in q_valid], dim)
            c_mat: np.ndarray | None = None
            c_aids: list[int] = []
            c_cids: list[int] = []
            c_srcs: list[str] = []

            if emb_pool is not None and emb_pool["dim"] == dim:
                import bisect

                eff_strs = emb_pool["eff_strs"]
                lo = bisect.bisect_left(eff_strs, w_start)
                hi = bisect.bisect_right(eff_strs, w_end)
                if hi > lo:
                    sub_aids = emb_pool["aids"][lo:hi]
                    keep_idx = np.where(sub_aids != article_id)[0]
                    if keep_idx.size > 0:
                        if keep_idx.size > 4000:
                            sub_ts = emb_pool["ts"][lo:hi][keep_idx]
                            diffs = np.abs(sub_ts - eff_dt.timestamp())
                            top_k = np.argpartition(diffs, 4000)[:4000]
                            keep_idx = keep_idx[top_k]
                        abs_idx = keep_idx + lo
                        c_mat = emb_pool["mat"][abs_idx]
                        c_aids = emb_pool["aids"][abs_idx].tolist()
                        c_cids = emb_pool["cids"][abs_idx].tolist() if "cids" in emb_pool else [0] * len(c_aids)
                        c_srcs = [emb_pool["srcs"][i] for i in abs_idx]
            else:
                eff_str = str(ing["effective_at"])
                cand_after = con.execute(
                    """
                    SELECT e.article_id, e.claim_id, i.source_id, e.vec
                    FROM claim_embeddings e
                    JOIN ingest_log i ON i.article_id = e.article_id AND i.content_hash IS NOT NULL
                    WHERE e.model_id = ? AND e.article_id != ? AND e.effective_at >= ? AND e.effective_at <= ?
                    ORDER BY e.effective_at ASC
                    LIMIT 2000
                    """,
                    (settings.embed_model, article_id, eff_str, w_end),
                ).fetchall()
                cand_before = con.execute(
                    """
                    SELECT e.article_id, e.claim_id, i.source_id, e.vec
                    FROM claim_embeddings e
                    JOIN ingest_log i ON i.article_id = e.article_id AND i.content_hash IS NOT NULL
                    WHERE e.model_id = ? AND e.article_id != ? AND e.effective_at >= ? AND e.effective_at < ?
                    ORDER BY e.effective_at DESC
                    LIMIT 2000
                    """,
                    (settings.embed_model, article_id, w_start, eff_str),
                ).fetchall()
                cand_rows = list(cand_after) + list(cand_before)
                c_filtered = [r for r in cand_rows if len(r["vec"]) == dim * 2]
                if c_filtered:
                    c_mat = _decode_vec_matrix([bytes(r["vec"]) for r in c_filtered], dim)
                    c_aids = [int(r["article_id"]) for r in c_filtered]
                    c_cids = [int(r["claim_id"]) for r in c_filtered]
                    c_srcs = [str(r["source_id"]) for r in c_filtered]

            if c_mat is not None and len(c_aids) > 0:
                sims = q_mat @ c_mat.T
                best_score: dict[int, float] = {}
                hit_seeds_by_oid: dict[int, set[int]] = {}
                for qi in range(sims.shape[0]):
                    row_sims = sims[qi]
                    hit_idx = np.where(row_sims >= eff_sim_threshold)[0]
                    if hit_idx.size == 0:
                        continue
                    q_cid = q_cids[qi]
                    cross_best: dict[int, tuple[float, int]] = {}
                    same_best: dict[int, tuple[float, int]] = {}
                    for ci_raw in hit_idx:
                        ci = int(ci_raw)
                        sc = float(row_sims[ci])
                        oid = c_aids[ci]
                        ocid = c_cids[ci]
                        bucket = same_best if c_srcs[ci] == src_self else cross_best
                        prev = bucket.get(oid)
                        if prev is None or sc > prev[0]:
                            bucket[oid] = (sc, ocid)
                    for oid, (sc, ocid) in sorted(cross_best.items(), key=lambda x: x[1][0], reverse=True)[:eff_top_k_cross]:
                        best_score[oid] = max(best_score.get(oid, 0.0), sc)
                        s_set = hit_seeds_by_oid.setdefault(oid, set())
                        s_set.add(q_cid)
                        if ocid:
                            s_set.add(ocid)
                    if eff_top_k_same > 0:
                        for oid, (sc, ocid) in sorted(same_best.items(), key=lambda x: x[1][0], reverse=True)[:eff_top_k_same]:
                            best_score[oid] = max(best_score.get(oid, 0.0), sc)
                            s_set = hit_seeds_by_oid.setdefault(oid, set())
                            s_set.add(q_cid)
                            if ocid:
                                s_set.add(ocid)
                for oid, sc in sorted(best_score.items(), key=lambda x: x[1], reverse=True)[:eff_max_pairs]:
                    add_pair(oid, f"向量语义({sc:.3f})", sim=sc, seeds=tuple(hit_seeds_by_oid.get(oid, ())))

    # 路三：局部时间窗低频非泛化实体补充通道
    loc_start = (eff_dt - timedelta(days=eff_lf_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    loc_end = (eff_dt + timedelta(days=eff_lf_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    self_ents = con.execute(
        """
        SELECT ce.entity_id, e.canonical_name, c.id AS self_cid,
               CASE WHEN ce.role = 'subject' THEN 1 ELSE 0 END AS is_subj
        FROM claim_entities ce
        JOIN claims c ON c.id = ce.claim_id
        JOIN entities e ON e.id = ce.entity_id
        WHERE c.article_id = ? AND c.node_role != 'root'
        """,
        (article_id,),
    ).fetchall()
    ent_name_map: dict[int, str] = {}
    ent_subj_map: dict[int, bool] = {}
    ent_self_cids: dict[int, set[int]] = {}
    for r in self_ents:
        cname = str(r["canonical_name"])
        if cname in settings.broad_stop_entities:
            continue
        eid_i = int(r["entity_id"])
        if eid_i not in ent_name_map and len(ent_name_map) >= 200:
            continue
        ent_name_map[eid_i] = cname
        if bool(r["is_subj"]):
            ent_subj_map[eid_i] = True
        else:
            ent_subj_map.setdefault(eid_i, False)
        ent_self_cids.setdefault(eid_i, set()).add(int(r["self_cid"]))

    if ent_name_map:
        eids = list(ent_name_map.keys())
        ph_e = ",".join("?" for _ in eids)
        low_freq_eids = [
            int(r["entity_id"])
            for r in con.execute(
                f"""
                SELECT ce.entity_id
                FROM claim_entities ce
                JOIN claims c ON c.id = ce.claim_id
                JOIN ingest_log i ON i.article_id = c.article_id AND i.content_hash IS NOT NULL
                WHERE ce.entity_id IN ({ph_e}) AND i.effective_at BETWEEN ? AND ?
                GROUP BY ce.entity_id
                HAVING COUNT(DISTINCT c.article_id) <= ?
                """,
                [*eids, loc_start, loc_end, eff_lf_max],
            ).fetchall()
        ]
        if low_freq_eids:
            ph_lf = ",".join("?" for _ in low_freq_eids)
            for r in con.execute(
                f"""
                SELECT DISTINCT ce2.entity_id, c2.article_id AS other_id, c2.id AS other_cid, ce2.role AS other_role
                FROM claim_entities ce2
                JOIN claims c2 ON c2.id = ce2.claim_id
                JOIN ingest_log i2 ON i2.article_id = c2.article_id AND i2.content_hash IS NOT NULL
                WHERE ce2.entity_id IN ({ph_lf}) AND c2.article_id != ? AND c2.node_role != 'root'
                  AND i2.effective_at BETWEEN ? AND ?
                """,
                [*low_freq_eids, article_id, loc_start, loc_end],
            ).fetchall():
                eid_val = int(r["entity_id"])
                if ent_subj_map.get(eid_val) or str(r["other_role"]) == "subject":
                    seeds_lf = tuple(ent_self_cids.get(eid_val, ())) + (int(r["other_cid"]),)
                    add_pair(int(r["other_id"]), f"局部低频实体({ent_name_map[eid_val]})", seeds=seeds_lf)

    ranked = sorted(
        reasons.items(),
        key=lambda kv: (0 if kv[0] in hard_anchor_pairs else 1, -len(kv[1]), -pair_sims.get(kv[0], 0.0), -kv[0][0], -kv[0][1]),
    )
    out = [(k[0], k[1], "; ".join(sorted(rs))) for k, rs in ranked[: eff_max_pairs + 6]]
    return out


def _collect_upstream_relays_and_refs(
    cid: int,
    meta: dict[int, dict[str, Any]],
    known_sources: set[str] | None = None,
) -> tuple[set[str], str, set[tuple[str, str]]]:
    """收集节点及祖先链上的外部上游转述媒体集合、本篇信源主名与特定硬锚点（含 root 锚点）。"""
    upstreams: set[str] = set()
    refs: set[tuple[str, str]] = set()
    m0 = meta.get(cid) or {}
    own_src = _norm_media_key(str(m0.get("source_name") or m0.get("source_id") or ""))

    cur: int | None = cid
    seen: set[int] = set()
    while cur is not None and cur in meta and cur not in seen:
        seen.add(cur)
        m = meta[cur]
        node_refs = m.get("refs")
        if node_refs:
            refs.update(node_refs)
        if m.get("node_role") == "root":
            break
        if cur != cid and m.get("node_role") == "relay":
            spk = str(m.get("speaker") or "").strip()
            if spk and spk not in GENERIC_NOISE_ENTITIES:
                for p in split_parallel_speakers(spk):
                    nk = _norm_media_key(p)
                    if nk and nk != own_src:
                        upstreams.add(nk)
        cur = m.get("parent_id")

    # 若无显式 relay 父节点，且二手叶节点的 speaker 本身是外部媒体/通讯社（单句转述不建空壳 relay 场景），记为上游媒体；
    # 若 speaker 是受访个人或当事机构（如两家媒体各自独立采访同一当事人），则最初采写方仍为各自本篇媒体 own_src
    if not upstreams and int(m0.get("is_firsthand") or 0) == 0 and m0.get("node_role") == "leaf":
        leaf_spk = str(m0.get("speaker") or "").strip()
        if leaf_spk and leaf_spk not in GENERIC_NOISE_ENTITIES:
            for p in split_parallel_speakers(leaf_spk):
                nk = _norm_media_key(p)
                if nk and nk != own_src and (looks_like_media_outlet(p) or (known_sources and nk in known_sources)):
                    upstreams.add(nk)

    return upstreams, own_src, refs


def _shares_upstream_or_anchor(fcid: int, tcid: int, meta: dict[int, dict[str, Any]]) -> bool:
    """判断两节点是否属于同一最初报道媒体、同一媒体的多篇自述回顾、或共享同一特定硬锚点。"""
    known_sources = {
        _norm_media_key(str(v.get("source_name") or v.get("source_id") or ""))
        for v in meta.values()
        if v.get("source_name") or v.get("source_id")
    }
    up_a, src_a, refs_a = _collect_upstream_relays_and_refs(fcid, meta, known_sources)
    up_b, src_b, refs_b = _collect_upstream_relays_and_refs(tcid, meta, known_sources)
    if refs_a and refs_b and (refs_a & refs_b):
        return True
    orig_a = up_a if up_a else ({src_a} if src_a else set())
    orig_b = up_b if up_b else ({src_b} if src_b else set())
    if orig_a and orig_b and (orig_a & orig_b):
        return True
    # 同一订阅媒体内部：若任一侧是该媒体未标外部出处的本报综述/旁白回顾，不与本媒体的另一篇报道算作独立多源印证
    if src_a and src_a == src_b:
        m_a = meta.get(fcid) or {}
        m_b = meta.get(tcid) or {}
        spk_a = _norm_media_key(str(m_a.get("speaker") or ""))
        spk_b = _norm_media_key(str(m_b.get("speaker") or ""))
        if (not up_a and (not spk_a or spk_a == src_a)) or (not up_b and (not spk_b or spk_b == src_b)):
            return True
    return False


def _is_supersedes_inverted(m_from: dict[str, Any], m_to: dict[str, Any]) -> bool:
    """检测 supersedes 是否填反了新旧方向（要求 from 新、to 旧）。"""
    et_f = str(m_from.get("event_time") or "").strip()
    et_t = str(m_to.get("event_time") or "").strip()
    if et_f and et_t and len(et_f) == len(et_t) and et_f != et_t:
        return et_f < et_t
    if not et_f and not et_t:
        eff_f = str(m_from.get("effective_at") or "").strip()
        eff_t = str(m_to.get("effective_at") or "").strip()
        if eff_f and eff_t:
            try:
                return parse_iso_utc(eff_f) + timedelta(hours=24) < parse_iso_utc(eff_t)
            except Exception:
                return False
    return False


def _validate_and_normalize_edge(
    rel: dict[str, Any],
    meta: dict[int, dict[str, Any]],
    *,
    require_cross_article: bool = False,
    flip_symmetric: bool = True,
) -> tuple[int, int, str, str | None, str] | None:
    try:
        fcid = int(rel["from_claim_id"])
        tcid = int(rel["to_claim_id"])
    except (KeyError, TypeError, ValueError):
        return None
    if fcid == tcid or fcid not in meta or tcid not in meta:
        return None
    m_from, m_to = meta[fcid], meta[tcid]
    if m_from.get("node_role") == "root" or m_to.get("node_role") == "root":
        return None
    if require_cross_article and m_from["article_id"] == m_to["article_id"]:
        return None
    rtype = str(rel.get("relation_type") or "").strip()
    if rtype not in VALID_REL_TYPES:
        return None
    raw_rat = str(rel.get("rationale") or "").strip()
    rationale = _strip_leaked_node_ids(raw_rat, (fcid, tcid))
    if not rationale:
        return None
    raw_focus = str(rel.get("focus_point")).strip() if rel.get("focus_point") else ""
    focus = _strip_leaked_node_ids(raw_focus, (fcid, tcid)) or None

    if rtype == "corroborates" and _shares_upstream_or_anchor(fcid, tcid, meta):
        # 程序层强制拦截：共享同一上游转述源或硬锚点时一律归为 same_origin
        rtype = "same_origin"

    if rtype == "chain_closure":
        if not (m_from["is_firsthand"] == 1 and m_to["is_firsthand"] == 0):
            if m_to["is_firsthand"] == 1 and m_from["is_firsthand"] == 0:
                fcid, tcid = tcid, fcid
            else:
                return None
    elif rtype == "supersedes":
        if _is_supersedes_inverted(meta[fcid], meta[tcid]):
            fcid, tcid = tcid, fcid
        # 严禁二手转述推翻一手官方公告
        if meta[fcid]["is_firsthand"] == 0 and meta[tcid]["is_firsthand"] == 1:
            return None
    elif flip_symmetric and rtype in SYMMETRIC_REL_TYPES and fcid > tcid:
        fcid, tcid = tcid, fcid

    return fcid, tcid, rtype, focus, rationale


def _compute_edge_effective_at(con: sqlite3.Connection, aid_a: int, aid_b: int, eff_a: str, eff_b: str) -> str:
    """沿着 initial_entity_id -> merged_into_id 合并链收集全部 merged_effective_at，严防双时间轴穿越。"""
    rows = con.execute(
        """
        SELECT DISTINCT COALESCE(ce.initial_entity_id, ce.entity_id) AS start_eid, ce.entity_id AS cur_eid
        FROM claim_entities ce
        JOIN claims c ON c.id = ce.claim_id
        WHERE c.article_id IN (?, ?)
        """,
        (aid_a, aid_b),
    ).fetchall()
    candidates = [eff_a, eff_b]
    frontier: set[int] = set()
    for r in rows:
        if r["start_eid"] is not None:
            frontier.add(int(r["start_eid"]))
        if r["cur_eid"] is not None:
            frontier.add(int(r["cur_eid"]))

    visited: set[int] = set()
    while frontier:
        batch = sorted(frontier - visited)
        if not batch:
            break
        visited.update(batch)
        frontier.clear()
        ph = ",".join("?" for _ in batch)
        for er in con.execute(
            f"SELECT id, merged_into_id, merged_effective_at FROM entities WHERE id IN ({ph})",
            batch,
        ).fetchall():
            if er["merged_effective_at"]:
                candidates.append(str(er["merged_effective_at"]))
            nxt = er["merged_into_id"]
            if nxt is not None and int(nxt) not in visited:
                frontier.add(int(nxt))
    return max(candidates)


def _count_top_branches(meta: dict[int, dict[str, Any]]) -> int:
    root_cids = {cid for cid, m in meta.items() if m.get("node_role") == "root"}
    top_cnt = 0
    for cid, m in meta.items():
        if m.get("node_role") == "root":
            continue
        pid = m.get("parent_id")
        if pid is None or pid in root_cids or pid not in meta:
            top_cnt += 1
    return top_cnt


def _prune_context_trees_for_verify(
    context_trees: str,
    meta: dict[int, dict[str, Any]],
    seed_cids: set[int],
) -> str:
    """长文局部子树裁剪：保留候选节点完整祖先链与所属一级主题分支，砍掉早报/合集无关分支 Token。"""
    if len(meta) <= 15 or not seed_cids:
        return context_trees
    children: dict[int | None, list[int]] = {}
    root_cids: set[int] = set()
    for cid, m in meta.items():
        pid = m.get("parent_id")
        children.setdefault(pid, []).append(cid)
        if m.get("node_role") == "root":
            root_cids.add(cid)

    keep_cids: set[int] = set(root_cids)
    branch_roots: set[int] = set()
    for scid in seed_cids:
        if scid not in meta:
            continue
        cur: int | None = scid
        seen: set[int] = set()
        top_non_root = scid
        while cur is not None and cur in meta and cur not in seen:
            seen.add(cur)
            keep_cids.add(cur)
            pid = meta[cur].get("parent_id")
            if pid is None or pid in root_cids:
                top_non_root = cur
                break
            cur = pid
        branch_roots.add(top_non_root)

    if not branch_roots:
        return context_trees

    stack = list(branch_roots)
    while stack:
        cur = stack.pop()
        if cur not in keep_cids:
            keep_cids.add(cur)
        for ch in children.get(cur, ()):
            if ch not in keep_cids:
                keep_cids.add(ch)
                stack.append(ch)

    pruned_lines: list[str] = []
    for line in context_trees.splitlines():
        if line.startswith("### "):
            pruned_lines.append(line)
        elif line.startswith("- id="):
            head = line[5:].split(" ", 1)[0]
            if head.isdigit() and int(head) in keep_cids:
                pruned_lines.append(line)
        elif not line.strip():
            pruned_lines.append(line)
    return "\n".join(pruned_lines) if pruned_lines else context_trees


def _verify_contradictions(
    settings: Settings,
    rels: list[dict[str, Any]],
    meta: dict[int, dict[str, Any]],
    context_trees: str,
    *,
    require_cross_article: bool,
) -> list[dict[str, Any]]:
    """对初判为 contradicts 的候选边执行反方辩护二审复核（保持原始 A/B 顺序对齐初审 rationale）。"""
    if not rels:
        return rels
    kept: list[dict[str, Any]] = []
    candidates: list[tuple[dict[str, Any], tuple[int, int, str, str | None, str]]] = []
    for rel in rels:
        if not isinstance(rel, dict):
            continue
        if str(rel.get("relation_type") or "").strip() != "contradicts":
            kept.append(rel)
            continue
        norm = _validate_and_normalize_edge(
            rel, meta, require_cross_article=require_cross_article, flip_symmetric=False
        )
        if norm is not None:
            candidates.append((rel, norm))
    if not candidates:
        return kept

    cand_lines: list[str] = ["【待复核的 contradicts 候选边】"]
    for idx, (_orig, (fcid, tcid, _rtype, focus, rationale)) in enumerate(candidates):
        mf = meta[fcid]
        mt = meta[tcid]
        src_f = mf.get("source_name") or mf.get("source_id") or "-"
        src_t = mt.get("source_name") or mt.get("source_id") or "-"
        ttl_f = mf.get("title") or "-"
        ttl_t = mt.get("title") or "-"
        cand_lines.append(
            f"[idx={idx}] 焦点: {focus or '-'}\n"
            f"  陈述A [来源={src_f}, 标题=《{ttl_f}》, 公开时间={mf['effective_at']}, 事件时间={mf['event_time'] or '-'}, 说话方={mf.get('speaker','-')}, 1st={mf['is_firsthand']}]: {mf['content']}\n"
            f"  陈述B [来源={src_t}, 标题=《{ttl_t}》, 公开时间={mt['effective_at']}, 事件时间={mt['event_time'] or '-'}, 说话方={mt.get('speaker','-')}, 1st={mt['is_firsthand']}]: {mt['content']}\n"
            f"  初审依据: {rationale}"
        )

    seed_cids = {cid for _, (fcid, tcid, _, _, _) in candidates for cid in (fcid, tcid)}
    pruned_trees = _prune_context_trees_for_verify(context_trees, meta, seed_cids)

    obj, _ = chat_json(
        settings,
        [
            {"role": "system", "content": load_prompt("verify_contradiction", settings.prompts_dir)},
            {"role": "user", "content": "\n".join(cand_lines) + "\n\n【完整事实树上下文】\n" + pruned_trees},
        ],
        model=settings.correlate_model,
        temperature=0.0,
        reasoning_effort=settings.extract_reasoning,
    )
    verdicts = obj.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("二审复核 verdicts 字段非数组")

    by_idx: dict[int, dict[str, Any]] = {}
    for v in verdicts:
        if isinstance(v, dict) and v.get("idx") is not None:
            try:
                by_idx[int(v["idx"])] = v
            except (TypeError, ValueError):
                continue

    for idx, (orig, (fcid, tcid, _rtype, focus, _rationale)) in enumerate(candidates):
        v = by_idx.get(idx)
        if not v or v.get("keep") is not True:
            reason = str((v or {}).get("compatible_scenario") or (v or {}).get("rationale") or "未通过反方辩护二审")[:140]
            print(f"[correlate][VERIFY-DROP] claims=({fcid},{tcid}) focus={focus or '-'}: {reason}")
            continue
        updated = dict(orig)
        new_focus = _strip_leaked_node_ids(str(v.get("focus_point") or "").strip(), (fcid, tcid))
        new_rat = _strip_leaked_node_ids(str(v.get("rationale") or "").strip(), (fcid, tcid))
        if new_focus:
            updated["focus_point"] = new_focus
        if new_rat:
            updated["rationale"] = new_rat
        kept.append(updated)
    return kept


def run_correlate(
    settings: Settings,
    *,
    article_ids: list[int] | None = None,
    limit: int = 20,
    workers: int = 3,
    force: bool = False,
    recent_days: int | None = None,
) -> int:
    """运行跨篇与篇内碰撞，LLM 请求期无写锁，写入执行乐观 content_hash CAS 校验与严格失败保护。"""
    with acquire_lock(settings, "correlate"):
        con = open_facts(settings)
        try:
            before_row = con.execute(
                "SELECT COUNT(*), COALESCE(MAX(merged_at), '') FROM entities WHERE merged_into_id IS NOT NULL"
            ).fetchone()
            before_merged_cnt = int(before_row[0])
            before_max_merged = str(before_row[1] or "")

            disabled_sids: set[str] = set()
            if not article_ids and settings.content_db.is_file():
                from illa.db import open_content

                c_ro = open_content(settings, readonly=True)
                try:
                    cols = {str(r["name"]) for r in c_ro.execute("PRAGMA table_info(sources)").fetchall()}
                    if "intel_enabled" in cols:
                        disabled_sids = {
                            str(r[0])
                            for r in c_ro.execute("SELECT id FROM sources WHERE intel_enabled = 0").fetchall()
                        }
                finally:
                    c_ro.close()

            if article_ids:
                targets = list(dict.fromkeys(article_ids))
            else:
                raw_recent = getattr(settings, "correlate_recent_days", 30)
                eff_recent = (30 if raw_recent is None else int(raw_recent)) if recent_days is None else int(recent_days)
                cutoff_iso = (
                    (now_utc() - timedelta(days=eff_recent)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if eff_recent > 0
                    else None
                )
                window_sql = " AND effective_at >= ?" if cutoff_iso else ""
                window_params: tuple[Any, ...] = (cutoff_iso,) if cutoff_iso else ()

                fetch_cap = max(limit * 4, limit + len(disabled_sids) * 10, 100)
                if force:
                    cand_t = con.execute(
                        f"SELECT article_id, source_id FROM ingest_log WHERE content_hash IS NOT NULL{window_sql} ORDER BY effective_at DESC LIMIT ?",
                        (*window_params, fetch_cap),
                    ).fetchall()
                else:
                    cand_t = con.execute(
                        f"""
                        SELECT article_id, source_id FROM ingest_log
                        WHERE content_hash IS NOT NULL AND correlated_hash IS NOT content_hash{window_sql}
                        ORDER BY effective_at DESC LIMIT ?
                        """,
                        (*window_params, fetch_cap),
                    ).fetchall()
                targets = []
                for r in cand_t:
                    if str(r["source_id"]) in disabled_sids:
                        continue
                    targets.append(int(r["article_id"]))
                    if len(targets) >= limit:
                        break
            if not targets:
                return 0

            target_meta_rows: list[sqlite3.Row] = []
            target_emb_counts: dict[int, int] = {}
            target_leaf_counts: dict[int, int] = {}
            for i in range(0, len(targets), 400):
                chk = targets[i : i + 400]
                ph_t = ",".join("?" for _ in chk)
                target_meta_rows.extend(
                    con.execute(
                        f"SELECT article_id, content_hash, correlated_hash, publisher_mode, effective_at FROM ingest_log WHERE article_id IN ({ph_t}) AND content_hash IS NOT NULL",
                        chk,
                    ).fetchall()
                )
                for r in con.execute(
                    f"SELECT article_id, COUNT(*) AS cnt FROM claim_embeddings WHERE article_id IN ({ph_t}) AND model_id = ? GROUP BY article_id",
                    [*chk, settings.embed_model],
                ).fetchall():
                    target_emb_counts[int(r["article_id"])] = int(r["cnt"])
                for r in con.execute(
                    f"SELECT article_id, COUNT(*) AS cnt FROM claims WHERE article_id IN ({ph_t}) AND node_role = 'leaf' GROUP BY article_id",
                    chk,
                ).fetchall():
                    target_leaf_counts[int(r["article_id"])] = int(r["cnt"])

            target_snapshots: dict[int, tuple[str, str | None]] = {
                int(r["article_id"]): (str(r["content_hash"]), r["correlated_hash"]) for r in target_meta_rows
            }

            emb_pool: dict[str, Any] | None = None
            if len(target_meta_rows) > 1:
                eff_dts = [parse_iso_utc(str(r["effective_at"])) for r in target_meta_rows if r["effective_at"]]
                pool_win = int(getattr(settings, "correlate_window_days", 14))
                if eff_dts and (max(eff_dts) - min(eff_dts)).days <= 60:
                    pool_start = (min(eff_dts) - timedelta(days=pool_win)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    pool_end = (max(eff_dts) + timedelta(days=pool_win)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    emb_pool = _build_window_emb_pool(con, settings.embed_model, pool_start, pool_end)

            media_aids = [int(r["article_id"]) for r in target_meta_rows if r["publisher_mode"] == "media_or_aggregator"]
            intra_targets: list[int] = []
            if media_aids:
                multi_spk: set[int] = set()
                for i in range(0, len(media_aids), 400):
                    chk_m = media_aids[i : i + 400]
                    ph_m = ",".join("?" for _ in chk_m)
                    multi_spk.update(
                        int(r["article_id"])
                        for r in con.execute(
                            f"SELECT article_id FROM claims WHERE article_id IN ({ph_m}) AND node_role != 'root' GROUP BY article_id HAVING COUNT(DISTINCT speaker) >= 2",
                            chk_m,
                        ).fetchall()
                    )
                if multi_spk:
                    cand_m_all = sorted(multi_spk)
                    overlap_set: set[int] = set()
                    stop_list = sorted(settings.broad_stop_entities)
                    for i in range(0, len(cand_m_all), 200):
                        cand_m = cand_m_all[i : i + 200]
                        ph_c = ",".join("?" for _ in cand_m)
                        # 过滤宽泛停用实体（如“中国”“美国”“AI”“OpenAI”），防止每期早报都白跑一次篇内自检 LLM
                        for r in con.execute(
                            f"""
                            SELECT DISTINCT c.article_id, e.canonical_name
                            FROM claims c
                            JOIN claim_entities ce ON ce.claim_id = c.id
                            JOIN entities e ON e.id = ce.entity_id
                            WHERE c.article_id IN ({ph_c}) AND c.node_role != 'root'
                            GROUP BY c.article_id, ce.entity_id, e.canonical_name
                            HAVING COUNT(DISTINCT c.id) >= 2
                            """,
                            cand_m,
                        ).fetchall():
                            if str(r["canonical_name"]) not in settings.broad_stop_entities:
                                overlap_set.add(int(r["article_id"]))
                        del stop_list
                        overlap_set.update(
                            int(r[0])
                            for r in con.execute(
                                f"""
                                SELECT c.article_id
                                FROM claims c
                                JOIN claim_refs cr ON cr.claim_id = c.id
                                WHERE c.article_id IN ({ph_c}) AND c.node_role != 'root'
                                GROUP BY c.article_id, cr.ref_type, cr.ref_value
                                HAVING COUNT(DISTINCT c.id) >= 2
                                UNION
                                SELECT article_id
                                FROM claims
                                WHERE article_id IN ({ph_c}) AND node_role != 'root' AND event_time IS NOT NULL AND event_time != ''
                                GROUP BY article_id, speaker
                                HAVING COUNT(DISTINCT event_time) >= 2
                                """,
                                cand_m * 2,
                            ).fetchall()
                        )
                    intra_targets = [a for a in media_aids if a in overlap_set]

            all_pairs: dict[tuple[int, int], set[str]] = {}
            pair_seed_cids: dict[tuple[int, int], set[int]] = {}
            for aid in targets:
                for a, b, rsn in find_candidates_for_article(
                    settings, con, aid, emb_pool=emb_pool, pair_seed_cids=pair_seed_cids
                ):
                    all_pairs.setdefault((a, b), set()).add(rsn)

            tree_cache: dict[int, tuple[str, dict[int, dict[str, Any]], tuple[str, str, str]]] = {}

            def _get_tree(art_id: int) -> tuple[str, dict[int, dict[str, Any]], tuple[str, str, str]]:
                if art_id not in tree_cache:
                    tree_cache[art_id] = _render_tree_for_llm(con, art_id)
                return tree_cache[art_id]

            needed_aids = sorted({x for pair in all_pairs for x in pair} | set(intra_targets))
            hash_map: dict[int, str] = {}
            eval_map: dict[tuple[int, int], tuple[str, str]] = {}
            if needed_aids:
                for i in range(0, len(needed_aids), 400):
                    chunk = needed_aids[i : i + 400]
                    ph_n = ",".join("?" for _ in chunk)
                    for r in con.execute(
                        f"SELECT article_id, content_hash FROM ingest_log WHERE article_id IN ({ph_n}) AND content_hash IS NOT NULL",
                        chunk,
                    ).fetchall():
                        hash_map[int(r["article_id"])] = str(r["content_hash"])
                if not force:
                    pair_lefts = sorted({a for a, _ in all_pairs} | set(intra_targets))
                    for i in range(0, len(pair_lefts), 400):
                        chunk = pair_lefts[i : i + 400]
                        ph_l = ",".join("?" for _ in chunk)
                        for r in con.execute(
                            f"SELECT art_a, art_b, hash_a, hash_b FROM evaluated_pairs WHERE art_a IN ({ph_l})",
                            chunk,
                        ).fetchall():
                            eval_map[(int(r["art_a"]), int(r["art_b"]))] = (str(r["hash_a"]), str(r["hash_b"]))

            pair_jobs: list[tuple[int, int, str, str, str, tuple[str, str, str], tuple[str, str, str], dict[int, dict[str, Any]]]] = []
            for (a, b), rsn_set in sorted(all_pairs.items()):
                ha_pre = hash_map.get(a)
                hb_pre = hash_map.get(b)
                if not ha_pre or not hb_pre:
                    continue
                if not force and eval_map.get((a, b)) == (ha_pre, hb_pre):
                    continue
                ta, ma, snap_a = _get_tree(a)
                tb, mb, snap_b = _get_tree(b)
                if not ta or not tb:
                    continue
                # 早报/多主题合集（一级分支 >= 8）初审裁剪无关分支，立省 60%+ Token
                seeds = pair_seed_cids.get((a, b), set())
                ta_eval = (
                    _prune_context_trees_for_verify(ta, ma, seeds & set(ma.keys()))
                    if _count_top_branches(ma) >= 8 and (seeds & set(ma.keys()))
                    else ta
                )
                tb_eval = (
                    _prune_context_trees_for_verify(tb, mb, seeds & set(mb.keys()))
                    if _count_top_branches(mb) >= 8 and (seeds & set(mb.keys()))
                    else tb
                )
                merged_meta = {**ma, **mb}
                pair_jobs.append((a, b, "; ".join(sorted(rsn_set)), ta_eval, tb_eval, snap_a, snap_b, merged_meta))

            intra_jobs: list[tuple[int, str, tuple[str, str, str], dict[int, dict[str, Any]]]] = []
            for aid in intra_targets:
                h_pre = hash_map.get(aid)
                if not h_pre:
                    continue
                if not force and eval_map.get((aid, aid)) == (h_pre, h_pre):
                    continue
                t, m, snap = _get_tree(aid)
                if not t:
                    continue
                intra_jobs.append((aid, t, snap, m))
        finally:
            con.close()

        pair_results: list[tuple[int, int, tuple[str, str, str], tuple[str, str, str], str, dict[int, dict[str, Any]], list[dict[str, Any]] | None, str | None]] = []
        cross_prompt = load_prompt("correlate_cross", settings.prompts_dir)
        intra_prompt = load_prompt("correlate_intra", settings.prompts_dir)
        quota_exc: QuotaExhaustedError | None = None
        gate_lock = threading.Lock()
        gate_stats = {"checked": 0, "dropped": 0}
        gate_threshold = float(getattr(settings, "decision_correlate_gate_threshold", 0.15))

        def _decision_gate_allows(rsn: str, ta: str, tb: str) -> bool:
            if not getattr(settings, "has_decision", False) or gate_threshold <= 0.0:
                return True
            # 确定性硬锚点（CVE/公文文号/版本标签/特定 URL）始终放行给大模型精判
            if "硬锚点(" in rsn:
                return True
            ta_s = ta[:3500] + ("\n...(truncated)" if len(ta) > 3500 else "")
            tb_s = tb[:3500] + ("\n...(truncated)" if len(tb) > 3500 else "")
            answers = decide_systemone(
                settings,
                f"{ta_s}\n\n---\n\n{tb_s}",
                {
                    "has_relation": {
                        "type": "noul",
                        "instructions": (
                            "这两篇文章的事实节点是否涉及同一具体新闻事件或同一客观事实"
                            "（包括一手发布与媒体转述、同源报道、多源印证、后续进展更新或事实冲突），"
                            "而不是毫无关联的两件事？"
                        ),
                    }
                },
            )
            if not answers:
                return True
            raw_p = (answers.get("has_relation") or {}).get("noul")
            try:
                prob = float(raw_p)
            except (TypeError, ValueError):
                return True
            with gate_lock:
                gate_stats["checked"] += 1
                if prob < gate_threshold:
                    gate_stats["dropped"] += 1
                    return False
            return True

        def _eval_pair(job: tuple[int, int, str, str, str, tuple[str, str, str], tuple[str, str, str], dict[int, dict[str, Any]]]):
            a, b, rsn, ta, tb, snap_a, snap_b, meta = job
            try:
                if not _decision_gate_allows(rsn, ta, tb):
                    return a, b, snap_a, snap_b, rsn, meta, [], None, None
                obj, _ = chat_json(
                    settings,
                    [
                        {"role": "system", "content": cross_prompt},
                        {"role": "user", "content": f"触发线索：{rsn}\n\n{ta}\n\n{tb}"},
                    ],
                    model=settings.correlate_model,
                    temperature=0.1,
                )
                rels = obj.get("relations", [])
                if not isinstance(rels, list):
                    raise ValueError("relations 字段非数组")
                rels = _verify_contradictions(
                    settings, rels, meta, f"{ta}\n\n{tb}", require_cross_article=True
                )
                return a, b, snap_a, snap_b, rsn, meta, rels, None, None
            except QuotaExhaustedError as qexc:
                return a, b, snap_a, snap_b, rsn, meta, None, str(qexc)[:300], qexc
            except Exception as exc:
                return a, b, snap_a, snap_b, rsn, meta, None, str(exc)[:300], None

        intra_results: list[tuple[int, tuple[str, str, str], dict[int, dict[str, Any]], list[dict[str, Any]] | None, str | None]] = []

        def _eval_intra(job: tuple[int, str, tuple[str, str, str], dict[int, dict[str, Any]]]):
            aid, t, snap, meta = job
            try:
                obj, _ = chat_json(
                    settings,
                    [{"role": "system", "content": intra_prompt}, {"role": "user", "content": t}],
                    model=settings.correlate_model,
                    temperature=0.1,
                )
                rels = obj.get("relations", [])
                if not isinstance(rels, list):
                    raise ValueError("relations 字段非数组")
                rels = _verify_contradictions(
                    settings, rels, meta, t, require_cross_article=False
                )
                return aid, snap, meta, rels, None, None
            except QuotaExhaustedError as qexc:
                return aid, snap, meta, None, str(qexc)[:300], qexc
            except Exception as exc:
                return aid, snap, meta, None, str(exc)[:300], None

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 5)))
        fut_kinds: dict[concurrent.futures.Future[Any], str] = {}
        for job in pair_jobs:
            fut_kinds[pool.submit(_eval_pair, job)] = "pair"
        for job in intra_jobs:
            fut_kinds[pool.submit(_eval_intra, job)] = "intra"
        aborted = False
        try:
            for fut in concurrent.futures.as_completed(fut_kinds):
                kind = fut_kinds[fut]
                res = fut.result()
                qexc = res[-1]
                if qexc is not None:
                    quota_exc = qexc
                    for other in fut_kinds:
                        other.cancel()
                    aborted = True
                    break
                if kind == "pair":
                    pair_results.append(res[:-1])
                else:
                    intra_results.append(res[:-1])
        finally:
            pool.shutdown(wait=not aborted, cancel_futures=aborted)

        if gate_stats["checked"] > 0:
            print(
                f"[correlate][decision] 门卫拦截 {gate_stats['dropped']}/{gate_stats['checked']} 对无关候选"
                f" (model={settings.decision_model}, th<{gate_threshold:.2f})"
            )

        def _insert_relations(
            conn: sqlite3.Connection,
            raw_rels: list[dict[str, Any]],
            meta: dict[int, dict[str, Any]],
            eff_at: str,
            now_ts_val: str,
            *,
            created_by: str,
            require_cross: bool,
            allowed_types: set[str] | None = None,
        ) -> int:
            added = 0
            for rel in raw_rels:
                if not isinstance(rel, dict):
                    continue
                norm = _validate_and_normalize_edge(rel, meta, require_cross_article=require_cross)
                if not norm:
                    continue
                fcid, tcid, rtype, focus, rationale = norm
                if allowed_types is not None and rtype not in allowed_types:
                    continue
                # 排他保护：同一对节点禁止同时并存 same_origin / chain_closure 与 corroborates
                c_lo, c_hi = (fcid, tcid) if fcid < tcid else (tcid, fcid)
                if rtype == "corroborates":
                    has_origin = conn.execute(
                        """
                        SELECT 1 FROM claim_relations
                        WHERE ((from_claim_id = ? AND to_claim_id = ?) OR (from_claim_id = ? AND to_claim_id = ?))
                          AND relation_type IN ('same_origin', 'chain_closure')
                        LIMIT 1
                        """,
                        (c_lo, c_hi, c_hi, c_lo),
                    ).fetchone()
                    if has_origin:
                        continue
                elif rtype in ("same_origin", "chain_closure"):
                    conn.execute(
                        """
                        DELETE FROM claim_relations
                        WHERE locked = 0 AND relation_type = 'corroborates'
                          AND ((from_claim_id = ? AND to_claim_id = ?) OR (from_claim_id = ? AND to_claim_id = ?))
                        """,
                        (c_lo, c_hi, c_hi, c_lo),
                    )
                faid = int(meta[fcid]["article_id"])
                taid = int(meta[tcid]["article_id"])
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO claim_relations(
                        from_claim_id, to_claim_id, from_article_id, to_article_id,
                        from_quote, to_quote, relation_type, focus_point, rationale,
                        created_by, locked, effective_at, recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        fcid, tcid, faid, taid,
                        meta[fcid]["content"][:200], meta[tcid]["content"][:200],
                        rtype, focus, rationale, created_by, eff_at, now_ts_val,
                    ),
                )
                if cur.rowcount > 0:
                    added += 1
            return added

        con = open_facts(settings)
        new_edges = 0
        dirty_articles: set[int] = set()
        try:
            now_ts = now_utc_iso()

            def _commit_eval_result(
                a_id: int,
                b_id: int,
                snap_a: tuple[str, str, str],
                snap_b: tuple[str, str, str],
                meta: dict[int, dict[str, Any]],
                raw_rels: list[dict[str, Any]] | None,
                err: str | None,
                *,
                created_by: str,
                require_cross: bool,
                allowed_types: set[str] | None = None,
                log_tag: str,
                rsn_note: str = "",
            ) -> int:
                is_intra = a_id == b_id
                if err is not None or raw_rels is None:
                    dirty_articles.update((a_id, b_id))
                    print(f"[{log_tag}][FAIL] {'article=' + str(a_id) if is_intra else f'pair=({a_id},{b_id})'}: {err}")
                    return 0
                ha, ext_a, proc_a = snap_a
                hb, ext_b, proc_b = snap_b
                try:
                    with con:
                        row_a = con.execute(
                            "SELECT content_hash, extractor_id, processed_at, effective_at FROM ingest_log WHERE article_id=?", (a_id,)
                        ).fetchone()
                        row_b = row_a if is_intra else con.execute(
                            "SELECT content_hash, extractor_id, processed_at, effective_at FROM ingest_log WHERE article_id=?", (b_id,)
                        ).fetchone()
                        if (
                            not row_a
                            or not row_b
                            or (row_a["content_hash"], str(row_a["extractor_id"] or ""), str(row_a["processed_at"] or "")) != (ha, ext_a, proc_a)
                            or (row_b["content_hash"], str(row_b["extractor_id"] or ""), str(row_b["processed_at"] or "")) != (hb, ext_b, proc_b)
                        ):
                            dirty_articles.update((a_id, b_id))
                            if not is_intra:
                                print(f"[{log_tag}][CAS-SKIP] pair=({a_id},{b_id}) 重抽变更，跳过过期边")
                            return 0
                        added_here = 0
                        if raw_rels:
                            eff_at = _compute_edge_effective_at(con, a_id, b_id, str(row_a["effective_at"]), str(row_b["effective_at"]))
                            added_here = _insert_relations(
                                con, raw_rels, meta, eff_at, now_ts,
                                created_by=created_by, require_cross=require_cross, allowed_types=allowed_types,
                            )
                        con.execute(
                            """
                            INSERT INTO evaluated_pairs(art_a, art_b, hash_a, hash_b, evaluated_at)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(art_a, art_b) DO UPDATE SET hash_a=excluded.hash_a, hash_b=excluded.hash_b, evaluated_at=excluded.evaluated_at
                            """,
                            (a_id, b_id, ha, hb, now_ts),
                        )
                        if not is_intra:
                            print(f"[{log_tag}] pair=({a_id},{b_id}) [{rsn_note}] -> +{added_here} 边")
                        return added_here
                except sqlite3.IntegrityError:
                    dirty_articles.update((a_id, b_id))
                    print(f"[{log_tag}][CAS-SKIP] {'article=' + str(a_id) if is_intra else f'pair=({a_id},{b_id})'} 节点已被并发重抽替换，跳过过期边")
                    return 0

            for a, b, snap_a, snap_b, rsn, meta, raw_rels, err in pair_results:
                new_edges += _commit_eval_result(
                    a, b, snap_a, snap_b, meta, raw_rels, err,
                    created_by="cross_check_ai", require_cross=True, log_tag="correlate", rsn_note=rsn,
                )
            for aid, snap, meta, raw_rels, err in intra_results:
                new_edges += _commit_eval_result(
                    aid, aid, snap, snap, meta, raw_rels, err,
                    created_by="intra_check_ai", require_cross=False,
                    allowed_types={"contradicts", "supersedes"}, log_tag="intra",
                )

            with con:
                after_row = con.execute(
                    "SELECT COUNT(*), COALESCE(MAX(merged_at), '') FROM entities WHERE merged_into_id IS NOT NULL"
                ).fetchone()
                after_merged_cnt = int(after_row[0])
                after_max_merged = str(after_row[1] or "")
                if (after_merged_cnt, after_max_merged) != (before_merged_cnt, before_max_merged):
                    for r in con.execute(
                        """
                        SELECT DISTINCT c.article_id
                        FROM entities e
                        JOIN claim_entities ce ON ce.entity_id = e.merged_into_id
                        JOIN claims c ON c.id = ce.claim_id
                        WHERE e.merged_into_id IS NOT NULL AND e.merged_at >= ?
                        """,
                        (before_max_merged,),
                    ).fetchall():
                        dirty_articles.add(int(r[0]))

                after_emb_counts: dict[int, int] = {}
                for i in range(0, len(targets), 400):
                    chk = targets[i : i + 400]
                    ph_t = ",".join("?" for _ in chk)
                    for r in con.execute(
                        f"SELECT article_id, COUNT(*) AS cnt FROM claim_embeddings WHERE article_id IN ({ph_t}) AND model_id = ? GROUP BY article_id",
                        [*chk, settings.embed_model],
                    ).fetchall():
                        after_emb_counts[int(r["article_id"])] = int(r["cnt"])

                for aid in targets:
                    if after_emb_counts.get(aid, 0) != target_emb_counts.get(aid, 0):
                        dirty_articles.add(aid)
                    # 若配了 Embedding Key 且该篇存在 leaf 节点却因瞬时故障 0 向量，拒绝封口 correlated_hash 待下轮补嵌重撞
                    if settings.embed_api_key and target_leaf_counts.get(aid, 0) > 0 and after_emb_counts.get(aid, 0) == 0:
                        dirty_articles.add(aid)

                if quota_exc is not None:
                    dirty_articles.update(targets)
                for aid in targets:
                    if aid in dirty_articles or aid not in target_snapshots:
                        continue
                    exp_chash, exp_corr = target_snapshots[aid]
                    con.execute(
                        """
                        UPDATE ingest_log
                        SET correlated_hash = content_hash
                        WHERE article_id = ? AND content_hash = ? AND correlated_hash IS ?
                        """,
                        (aid, exp_chash, exp_corr),
                    )
            if quota_exc is not None:
                print(f"[correlate][ABORT] 上游配额耗尽，已保留本轮已完成的 {new_edges} 条边并熔断: {quota_exc}")
                raise quota_exc
            return new_edges
        finally:
            con.close()
