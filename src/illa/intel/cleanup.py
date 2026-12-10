"""实体消歧：有界聚簇送审（字面 + 分块向量近邻）+ 增量聚焦 + 单篇匿名隔离保护 + 细粒度缓存 + 配额熔断。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from typing import Any

import numpy as np

from illa.config import Settings, now_utc_iso, sha256_text
from illa.db import acquire_lock, open_facts
from illa.intel.entities import merge_entity_into, prune_orphan_entities, resolve_root_entity
from illa.llm import QuotaExhaustedError, chat_json, decide_systemone, embed_texts
from illa.prompts import load_prompt
from illa.rules.intel import CLEANUP_STOP_KEYS as _STOP_KEYS, SCOPED_SUFFIX_RE as _SCOPED_RE

_ALIAS_SEP = "\x1f"
_MAX_KEY_BUCKET = 10
_MAX_COMPONENT_SIZE = 20
_EMBED_SAVE_CHUNK = 512
_SIM_BLOCK_ROWS = 1024
_MAX_SEMANTIC_NEIGHBORS = 3
_MAX_SEMANTIC_DEGREE = 6


def _entity_embed_text(row: dict[str, Any]) -> str:
    return _SCOPED_RE.sub("", str(row.get("canonical_name") or "")).strip()


def _ensure_entity_embeddings(
    settings: Settings,
    con: sqlite3.Connection,
    rows: list[dict[str, Any]],
) -> dict[int, np.ndarray]:
    """为活跃非隔离实体维护增量 entity_embeddings 缓存，返回 {entity_id: L2 归一化 float32 向量}。"""
    if not settings.embed_api_key or not rows:
        return {}
    model_id = settings.embed_model
    eids = [int(r["id"]) for r in rows]
    text_by_eid: dict[int, tuple[str, str]] = {}
    for r in rows:
        eid = int(r["id"])
        txt = _entity_embed_text(r)
        if txt:
            text_by_eid[eid] = (txt, sha256_text(txt))

    cached: dict[int, tuple[str, bytes]] = {}
    for i in range(0, len(eids), 400):
        chunk = eids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        for er in con.execute(
            f"SELECT entity_id, text_hash, vec FROM entity_embeddings WHERE model_id = ? AND entity_id IN ({ph})",
            [model_id, *chunk],
        ).fetchall():
            cached[int(er["entity_id"])] = (str(er["text_hash"]), bytes(er["vec"]))

    missing: list[tuple[int, str, str]] = []
    out_blobs: dict[int, bytes] = {}
    for eid, (txt, thash) in text_by_eid.items():
        hit = cached.get(eid)
        if hit and hit[0] == thash and hit[1]:
            out_blobs[eid] = hit[1]
        else:
            missing.append((eid, txt, thash))

    if missing:
        now_ts = now_utc_iso()
        try:
            for i in range(0, len(missing), _EMBED_SAVE_CHUNK):
                batch = missing[i : i + _EMBED_SAVE_CHUNK]
                vecs = embed_texts(settings, [x[1] for x in batch])
                if len(vecs) != len(batch):
                    break
                to_save: list[tuple[int, str, str, bytes, str]] = []
                for (eid, _txt, thash), raw_v in zip(batch, vecs):
                    arr = np.asarray(raw_v, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr = arr / norm
                    blob = arr.astype(np.float16).tobytes()
                    out_blobs[eid] = blob
                    to_save.append((eid, model_id, thash, blob, now_ts))
                if to_save:
                    with con:
                        con.executemany(
                            """
                            INSERT INTO entity_embeddings(entity_id, model_id, text_hash, vec, updated_at)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(entity_id, model_id) DO UPDATE SET
                                text_hash=excluded.text_hash,
                                vec=excluded.vec,
                                updated_at=excluded.updated_at
                            """,
                            to_save,
                        )
        except Exception as exc:
            print(f"[cleanup][WARN] 实体向量召回降级（仅用字面聚簇）: {exc}")

    vecs_out: dict[int, np.ndarray] = {}
    expected_dim: int | None = None
    for eid, blob in out_blobs.items():
        if not blob or len(blob) % 2 != 0:
            continue
        arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        if expected_dim is None:
            expected_dim = arr.shape[0]
        elif arr.shape[0] != expected_dim:
            continue
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            vecs_out[eid] = arr / norm
    return vecs_out


def _extract_cluster_keys(name: str, aliases_str: str | None) -> set[str]:
    texts = [name]
    if aliases_str:
        sep = _ALIAS_SEP if _ALIAS_SEP in aliases_str else ","
        texts.extend(a.strip() for a in aliases_str.split(sep) if a.strip())
    keys: set[str] = set()
    for raw in texts:
        clean = _SCOPED_RE.sub("", raw).strip()
        compact = re.sub(r"[\s\-_·.,，()（）《》]+", "", clean).lower()
        if len(compact) >= 3 and compact not in _STOP_KEYS:
            keys.add(f"full:{compact}")
        for tok in re.findall(r"[a-zA-Z0-9]{3,}", clean.lower()):
            if tok not in _STOP_KEYS:
                keys.add(f"tok:{tok}")
        for zr in re.findall(r"[\u4e00-\u9fff]{2,}", clean):
            if zr not in _STOP_KEYS:
                keys.add(f"zh:{zr}")
                if len(zr) >= 4:
                    for i in range(len(zr) - 2):
                        tg = zr[i : i + 3]
                        if tg not in _STOP_KEYS:
                            keys.add(f"zh3:{tg}")
    return keys


def _component_signature(comp_rows: list[dict[str, Any]], env_tag: str = "") -> str:
    parts: list[str] = [env_tag] if env_tag else []
    for r in sorted(comp_rows, key=lambda x: int(x["id"])):
        aliases = sorted(a for a in str(r.get("aliases") or "").split(_ALIAS_SEP) if a)
        parts.append(
            f"{int(r['id'])}|{r['canonical_name']}|{r['entity_type']}|{int(r.get('any_locked') or 0)}|{','.join(aliases)}"
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def _build_candidate_batches(
    rows: list[dict[str, Any]],
    batch_size: int,
    seen_sigs: set[str] | None = None,
    *,
    focus_ids: set[int] | None = None,
    entity_vecs: dict[int, np.ndarray] | None = None,
    embed_threshold: float = 0.72,
    env_tag: str = "",
) -> tuple[list[list[dict[str, Any]]], list[dict[str, set[int]]], set[str]]:
    """返回 (待审批次列表, 每批对应的 {sig: 该sig包含的实体ID集合}, 当前全部活跃签名集合)。"""
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        # 严格跳过单篇隔离的低区分度匿名/单名实体（如“王先生 [art#12]”），杜绝跨篇串人转正
        if str(r.get("note") or "") == "scoped:low_uniqueness":
            continue
        by_type[str(r["entity_type"])].append(r)

    max_comp = max(2, min(int(batch_size or 50), _MAX_COMPONENT_SIZE))
    batches: list[list[dict[str, Any]]] = []
    batch_sig_maps: list[dict[str, set[int]]] = []
    all_active_sigs: set[str] = set()
    cur_batch: list[dict[str, Any]] = []
    cur_sig_map: dict[str, set[int]] = {}

    def _key_priority(kv: tuple[str, list[int]]) -> tuple[int, int]:
        k, ids = kv
        if k.startswith("full:"):
            prio = 0
        elif k.startswith("zh:"):
            prio = 1
        else:
            prio = 2
        return (prio, len(ids))

    for _, group in sorted(by_type.items()):
        id_to_row = {int(r["id"]): r for r in group}
        key_to_ids: dict[str, list[int]] = defaultdict(list)
        for r in group:
            eid = int(r["id"])
            for k in _extract_cluster_keys(str(r["canonical_name"]), r.get("aliases")):
                key_to_ids[k].append(eid)

        parent = {eid: eid for eid in id_to_row}
        comp_size = {eid: 1 for eid in id_to_row}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if comp_size[ra] + comp_size[rb] > max_comp:
                return
            if comp_size[ra] < comp_size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            comp_size[ra] += comp_size[rb]

        for _, ids in sorted(key_to_ids.items(), key=_key_priority):
            if len(ids) < 2 or len(ids) > _MAX_KEY_BUCKET:
                continue
            head = ids[0]
            for other in ids[1:]:
                union(head, other)

        # 分块矩阵语义近邻聚簇（峰值内存恒定 < 20MB，且同样受 max_comp 上限保护）
        if entity_vecs:
            vec_eids = [eid for eid in id_to_row if eid in entity_vecs]
            n_vec = len(vec_eids)
            if n_vec >= 2:
                mat = np.vstack([entity_vecs[eid] for eid in vec_eids]).astype(np.float32)
                for b_start in range(0, n_vec, _SIM_BLOCK_ROWS):
                    b_end = min(b_start + _SIM_BLOCK_ROWS, n_vec)
                    sims_blk = mat[b_start:b_end] @ mat.T
                    for local_i in range(b_end - b_start):
                        global_i = b_start + local_i
                        sims_blk[local_i, global_i] = -1.0
                        row_s = sims_blk[local_i]
                        hits = np.where(row_s >= embed_threshold)[0]
                        if hits.size == 0 or hits.size > _MAX_SEMANTIC_DEGREE:
                            continue
                        top_hits = hits[np.argsort(row_s[hits])[::-1][:_MAX_SEMANTIC_NEIGHBORS]]
                        for j_raw in top_hits:
                            union(vec_eids[global_i], vec_eids[int(j_raw)])

        comps: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for eid, r in id_to_row.items():
            comps[find(eid)].append(r)

        for comp_rows in comps.values():
            if len(comp_rows) < 2:
                continue
            comp_rows_sorted = sorted(comp_rows, key=lambda x: int(x["id"]))
            base_sig = _component_signature(comp_rows_sorted, env_tag=env_tag)
            if len(comp_rows_sorted) > batch_size:
                if cur_batch:
                    batches.append(cur_batch)
                    batch_sig_maps.append(cur_sig_map)
                    cur_batch = []
                    cur_sig_map = {}
                for part_idx, i in enumerate(range(0, len(comp_rows_sorted), batch_size)):
                    chunk = comp_rows_sorted[i : i + batch_size]
                    if len(chunk) < 2:
                        continue
                    part_sig = f"{base_sig}:p{part_idx}"
                    all_active_sigs.add(part_sig)
                    if seen_sigs and part_sig in seen_sigs:
                        continue
                    if focus_ids is not None and not any(int(r["id"]) in focus_ids for r in chunk):
                        continue
                    batches.append(chunk)
                    batch_sig_maps.append({part_sig: {int(x["id"]) for x in chunk}})
                continue

            all_active_sigs.add(base_sig)
            if seen_sigs and base_sig in seen_sigs:
                continue
            if focus_ids is not None and not any(int(r["id"]) in focus_ids for r in comp_rows_sorted):
                continue
            if len(cur_batch) + len(comp_rows_sorted) > batch_size and cur_batch:
                batches.append(cur_batch)
                batch_sig_maps.append(cur_sig_map)
                cur_batch = []
                cur_sig_map = {}
            cur_batch.extend(comp_rows_sorted)
            cur_sig_map[base_sig] = {int(x["id"]) for x in comp_rows_sorted}

    if cur_batch:
        batches.append(cur_batch)
        batch_sig_maps.append(cur_sig_map)
    return batches, batch_sig_maps, all_active_sigs


def _hydrate_samples(con: sqlite3.Connection, batches: list[list[dict[str, Any]]]) -> None:
    """仅对真正进入待审批次的少量实体按需批量补查代表句 sample，省掉全库 95%+ 随机子查询 I/O。"""
    need_eids = sorted({int(r["id"]) for b in batches for r in b if not r.get("sample")})
    if not need_eids:
        return
    sample_map: dict[int, str] = {}
    for i in range(0, len(need_eids), 400):
        chunk = need_eids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        for sr in con.execute(
            f"""
            SELECT ce.entity_id, MIN(c.content) AS sample
            FROM claim_entities ce
            JOIN claims c ON c.id = ce.claim_id
            WHERE ce.entity_id IN ({ph})
            GROUP BY ce.entity_id
            """,
            chunk,
        ).fetchall():
            sample_map[int(sr["entity_id"])] = str(sr["sample"] or "")
    for b in batches:
        for r in b:
            eid = int(r["id"])
            if eid in sample_map:
                r["sample"] = sample_map[eid]


def _persist_seen_sigs(con: sqlite3.Connection, sigs: set[str]) -> None:
    with con:
        con.execute(
            "INSERT INTO meta(key, value) VALUES ('cleanup_seen_sigs', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (json.dumps(sorted(sigs)),),
        )


def run_entity_cleanup(
    settings: Settings,
    *,
    batch_size: int = 50,
    dry_run: bool = False,
    workers: int = 3,
    force: bool = False,
    focus_article_ids: list[int] | None = None,
) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sys_prompt = load_prompt("cleanup_entities", settings.prompts_dir)
    embed_th = float(getattr(settings, "cleanup_embed_threshold", 0.72))

    with acquire_lock(settings, "cleanup"):
        con = open_facts(settings)
        try:
            if not dry_run:
                pruned = prune_orphan_entities(con)
                if pruned:
                    print(f"[cleanup] 已清理孤儿实体: {pruned}")

            seen_sigs: set[str] = set()
            if not force:
                meta_row = con.execute("SELECT value FROM meta WHERE key = 'cleanup_seen_sigs'").fetchone()
                if meta_row and meta_row["value"]:
                    try:
                        parsed = json.loads(str(meta_row["value"]))
                        if isinstance(parsed, list):
                            seen_sigs = {str(x) for x in parsed if str(x)}
                    except json.JSONDecodeError:
                        seen_sigs = set()

            focus_ids: set[int] | None = None
            if focus_article_ids is not None:
                aids = sorted({int(a) for a in focus_article_ids})
                if not aids:
                    return 0
                focus_ids = set()
                for i in range(0, len(aids), 400):
                    chk_a = aids[i : i + 400]
                    ph = ",".join("?" for _ in chk_a)
                    focus_ids.update(
                        int(r[0])
                        for r in con.execute(
                            f"""
                            SELECT DISTINCT ce.entity_id
                            FROM claim_entities ce
                            JOIN claims c ON c.id = ce.claim_id
                            WHERE c.article_id IN ({ph})
                            """,
                            chk_a,
                        ).fetchall()
                    )
                if not focus_ids:
                    return 0

            rows = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT
                        e.id, e.canonical_name, e.entity_type, e.note,
                        (SELECT MAX(ea.locked) FROM entity_aliases ea WHERE ea.entity_id = e.id) AS any_locked,
                        (SELECT GROUP_CONCAT(ea2.alias, char(31)) FROM entity_aliases ea2 WHERE ea2.entity_id = e.id) AS aliases
                    FROM entities e
                    WHERE e.merged_into_id IS NULL
                      AND COALESCE(e.note, '') != 'scoped:low_uniqueness'
                    ORDER BY e.id
                    """
                ).fetchall()
            ]
            if len(rows) < 2:
                return 0

            entity_vecs = _ensure_entity_embeddings(settings, con, rows)
            dec_model_tag = settings.decision_model if getattr(settings, "has_decision", False) else ""
            dec_merge_th = float(getattr(settings, "decision_cleanup_merge_threshold", 0.85))
            dec_skip_th = float(getattr(settings, "decision_cleanup_skip_threshold", 0.15))
            env_tag = sha256_text(
                f"{settings.cleanup_model}|{sys_prompt}|{bool(entity_vecs)}|{embed_th:.3f}"
                f"|{dec_model_tag}|{dec_merge_th:.2f}|{dec_skip_th:.2f}"
            )[:8]
            batches, batch_sig_maps, all_active_sigs = _build_candidate_batches(
                rows,
                batch_size=batch_size,
                seen_sigs=None if force else seen_sigs,
                focus_ids=focus_ids,
                entity_vecs=entity_vecs,
                embed_threshold=embed_th,
                env_tag=env_tag,
            )
            if batches:
                _hydrate_samples(con, batches)
        finally:
            con.close()

        if not batches:
            scope = f"增量 {len(focus_ids)} 实体" if focus_ids is not None else f"全库 {len(rows)} 个活跃实体"
            print(f"[cleanup] {scope}无新增疑似重名分量")
            return 0

        type_map = {int(r["id"]): str(r["entity_type"]) for r in rows}
        locked_ids = {int(r["id"]) for r in rows if r["any_locked"]}
        total_batches = len(batches)
        persisted_sigs: set[str] = set(seen_sigs & all_active_sigs)

        def _decision_triage_batch(
            batch_rows: list[dict[str, Any]],
            sig_map: dict[str, set[int]],
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
            """用决策模型对同分量候选对做三区判定（稳合/稳分/灰区），返回 (自动合并列表, 留给LLM的灰区行, 决策对数)。"""
            if not getattr(settings, "has_decision", False) or dec_skip_th >= dec_merge_th:
                return [], batch_rows, 0

            row_by_id = {int(r["id"]): r for r in batch_rows}
            auto_merges: list[dict[str, Any]] = []
            llm_eid_set: set[int] = set()
            total_checked = 0

            components = list(sig_map.values()) if sig_map else [{int(r["id"]) for r in batch_rows}]
            for comp_eids in components:
                comp_rows = sorted(
                    (row_by_id[eid] for eid in comp_eids if eid in row_by_id),
                    key=lambda x: int(x["id"]),
                )
                if len(comp_rows) < 2:
                    continue

                # 构造分量上下文（单次传入，多题共享输入）
                state_lines = [f"实体类型: {comp_rows[0]['entity_type']}"]
                for r in comp_rows:
                    sample = str(r.get("sample") or "")[:120].replace("\n", " ")
                    aliases = ", ".join(a for a in str(r.get("aliases") or "").split(_ALIAS_SEP) if a)
                    line = f"- id={r['id']} | 名称={r['canonical_name']}"
                    if aliases:
                        line += f" | 已知别名={aliases}"
                    if sample:
                        line += f" | 例句={sample}"
                    state_lines.append(line)
                state_text = "\n".join(state_lines)

                pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for i in range(len(comp_rows)):
                    for j in range(i + 1, len(comp_rows)):
                        if comp_rows[i]["entity_type"] == comp_rows[j]["entity_type"]:
                            pairs.append((comp_rows[i], comp_rows[j]))
                if not pairs:
                    continue

                comp_failed = False
                pair_scores: list[tuple[int, int, float]] = []
                for p_start in range(0, len(pairs), 28):
                    chunk_pairs = pairs[p_start : p_start + 28]
                    questions: dict[str, dict[str, Any]] = {}
                    key_to_pair: dict[str, tuple[int, int]] = {}
                    for ra, rb in chunk_pairs:
                        ida, idb = int(ra["id"]), int(rb["id"])
                        qkey = f"p_{ida}_{idb}"
                        key_to_pair[qkey] = (ida, idb)
                        questions[qkey] = {
                            "type": "noul",
                            "instructions": (
                                f"id={ida}（{ra['canonical_name']}）与 id={idb}（{rb['canonical_name']}）"
                                "是否 100% 指代现实世界中的同一个具体实体（如中英文全称、简称、官方译名、不同写法）？"
                                "严禁将公司与旗下产品、母公司与独立子公司、不同型号/版本产品、或群体泛称与单个人物判为同一实体。"
                            ),
                        }
                    answers = decide_systemone(settings, state_text, questions)
                    if not answers:
                        comp_failed = True
                        break
                    for qkey, (ida, idb) in key_to_pair.items():
                        raw_p = (answers.get(qkey) or {}).get("noul")
                        try:
                            prob = float(raw_p)
                        except (TypeError, ValueError):
                            comp_failed = True
                            break
                        pair_scores.append((ida, idb, prob))
                    if comp_failed:
                        break

                if comp_failed:
                    llm_eid_set.update(int(r["id"]) for r in comp_rows)
                    continue

                total_checked += len(pair_scores)
                parent = {int(r["id"]): int(r["id"]) for r in comp_rows}

                def _find(x: int) -> int:
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x

                merge_max_p: dict[tuple[int, int], float] = {}
                gray_pairs: list[tuple[int, int]] = []
                for ida, idb, prob in pair_scores:
                    if prob >= dec_merge_th:
                        ra_root, rb_root = _find(ida), _find(idb)
                        if ra_root != rb_root:
                            parent[rb_root] = ra_root
                        merge_max_p[(ida, idb)] = prob
                    elif prob > dec_skip_th:
                        gray_pairs.append((ida, idb))

                groups: dict[int, list[int]] = defaultdict(list)
                for r in comp_rows:
                    eid = int(r["id"])
                    groups[_find(eid)].append(eid)

                merged_away_to: dict[int, int] = {}
                for members in groups.values():
                    if len(members) < 2:
                        continue
                    locked_members = [m for m in members if m in locked_ids]
                    if len(locked_members) >= 2:
                        # 多个 locked 实体冲突，不自动合并，交大模型/人工判断
                        llm_eid_set.update(members)
                        continue
                    target_id = locked_members[0] if locked_members else min(members)
                    for m in members:
                        if m == target_id:
                            continue
                        if m in locked_ids:
                            llm_eid_set.update((m, target_id))
                            continue
                        best_p = max(
                            (
                                p
                                for (a, b), p in merge_max_p.items()
                                if (a == m and b in members) or (b == m and a in members)
                            ),
                            default=dec_merge_th,
                        )
                        auto_merges.append(
                            {
                                "old_id": m,
                                "target_id": target_id,
                                "reason": f"decision:{settings.decision_model}(p={best_p:.2f})",
                            }
                        )
                        merged_away_to[m] = target_id

                comp_gray_eids: set[int] = set()
                for ida, idb in gray_pairs:
                    ea = merged_away_to.get(ida, ida)
                    eb = merged_away_to.get(idb, idb)
                    if ea != eb:
                        comp_gray_eids.update((ea, eb))
                if len(comp_gray_eids) >= 2:
                    llm_eid_set.update(comp_gray_eids)

            llm_rows = [r for r in batch_rows if int(r["id"]) in llm_eid_set]
            return auto_merges, llm_rows, total_checked

        def _call_batch(
            item: tuple[int, list[dict[str, Any]], dict[str, set[int]]]
        ) -> tuple[int, set[int], dict[str, set[int]], dict[str, Any] | None, QuotaExhaustedError | None]:
            idx, batch_rows, sig_map = item
            auto_merges, llm_rows, dec_pairs = _decision_triage_batch(batch_rows, sig_map)
            if dec_pairs > 0 and not llm_rows:
                print(
                    f"[cleanup][decision batch={idx}/{total_batches}] 决策直结 {dec_pairs} 对"
                    f"（自动合并 {len(auto_merges)}，跳过 LLM）"
                )
                return (
                    idx,
                    {int(r["id"]) for r in batch_rows},
                    sig_map,
                    {"merges": auto_merges, "uncertain": []},
                    None,
                )
            if dec_pairs > 0:
                print(
                    f"[cleanup][decision batch={idx}/{total_batches}] 决策预审 {dec_pairs} 对"
                    f"（自动合并 {len(auto_merges)}，余 {len(llm_rows)}/{len(batch_rows)} 实体送 LLM）"
                )
            lines = []
            for r in llm_rows:
                sample = str(r.get("sample") or "")[:80].replace("\n", " ")
                aliases = ", ".join(a for a in str(r.get("aliases") or "").split(_ALIAS_SEP) if a) or "-"
                lines.append(
                    f"- id={r['id']} | name={r['canonical_name']} | type={r['entity_type']} | locked={r['any_locked'] or 0} | aliases={aliases} | sample={sample}"
                )
            try:
                res_obj, _ = chat_json(
                    settings,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "\n".join(lines)},
                    ],
                    model=settings.cleanup_model,
                    temperature=0.1,
                )
                if auto_merges:
                    merged_list = list(auto_merges) + list(res_obj.get("merges") or [])
                    res_obj = {**res_obj, "merges": merged_list}
                return idx, {int(r["id"]) for r in batch_rows}, sig_map, res_obj, None
            except QuotaExhaustedError as qexc:
                print(f"[cleanup][FAIL batch={idx}/{total_batches}] {qexc}")
                return idx, {int(r["id"]) for r in batch_rows}, sig_map, None, qexc
            except Exception as exc:
                print(f"[cleanup][FAIL batch={idx}/{total_batches}] {exc}")
                return idx, {int(r["id"]) for r in batch_rows}, sig_map, None, None

        def _apply_batch(
            con_w: sqlite3.Connection,
            idx: int,
            batch_ids: set[int],
            sig_map: dict[str, set[int]],
            res_obj: dict[str, Any] | None,
        ) -> int:
            if res_obj is None:
                return 0
            local_merged = 0
            touched_eids: set[int] = set()
            for m in res_obj.get("merges") or []:
                try:
                    raw_old = int(m["old_id"])
                    raw_tgt = int(m["target_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                old_id = resolve_root_entity(con_w, raw_old)
                target_id = resolve_root_entity(con_w, raw_tgt)
                if old_id not in batch_ids or target_id not in batch_ids:
                    continue
                if old_id not in type_map or target_id not in type_map or old_id == target_id:
                    continue
                if old_id in locked_ids or type_map[old_id] != type_map[target_id]:
                    continue
                cur_types = {
                    int(r[0]): str(r[1])
                    for r in con_w.execute(
                        "SELECT id, entity_type FROM entities WHERE id IN (?, ?) AND merged_into_id IS NULL",
                        (old_id, target_id),
                    ).fetchall()
                }
                if len(cur_types) != 2 or cur_types[old_id] != cur_types[target_id]:
                    touched_eids.update((raw_old, raw_tgt, old_id, target_id))
                    continue
                print(f"[cleanup][MERGE batch={idx}/{total_batches}] #{old_id} -> #{target_id} ({m.get('reason','')})")
                touched_eids.update((raw_old, raw_tgt, old_id, target_id))
                if not dry_run:
                    try:
                        merge_entity_into(con_w, old_id, target_id, source="cleanup_agent")
                        local_merged += 1
                    except Exception as exc:
                        print(f"[cleanup][SKIP #{old_id}->#{target_id}] {exc}")
            for u in res_obj.get("uncertain") or []:
                if isinstance(u, dict) and u.get("ids"):
                    print(f"[cleanup][UNCERTAIN batch={idx}/{total_batches}] ids={u.get('ids')} ({u.get('note', '')})")
            if not dry_run:
                added_any = False
                for sig_k, comp_eids in sig_map.items():
                    if not (comp_eids & touched_eids) and sig_k not in persisted_sigs:
                        persisted_sigs.add(sig_k)
                        added_any = True
                if added_any:
                    _persist_seen_sigs(con_w, persisted_sigs)
            return local_merged

        indexed = [(i, b, sm) for i, (b, sm) in enumerate(zip(batches, batch_sig_maps), 1)]
        eff_workers = max(1, min(int(workers or 1), 4, len(indexed)))
        merged_cnt = 0
        quota_exc: QuotaExhaustedError | None = None

        con = open_facts(settings)
        try:
            if eff_workers == 1:
                for it in indexed:
                    idx, batch_ids, sig_map, res_obj, qexc = _call_batch(it)
                    if qexc is not None:
                        quota_exc = qexc
                        break
                    merged_cnt += _apply_batch(con, idx, batch_ids, sig_map, res_obj)
            else:
                pool = ThreadPoolExecutor(max_workers=eff_workers)
                futs = [pool.submit(_call_batch, it) for it in indexed]
                aborted = False
                try:
                    for fut in as_completed(futs):
                        idx, batch_ids, sig_map, res_obj, qexc = fut.result()
                        if qexc is not None:
                            quota_exc = qexc
                            for other in futs:
                                other.cancel()
                            aborted = True
                            break
                        merged_cnt += _apply_batch(con, idx, batch_ids, sig_map, res_obj)
                finally:
                    pool.shutdown(wait=not aborted, cancel_futures=aborted)

            if not dry_run:
                _persist_seen_sigs(con, persisted_sigs)
            if quota_exc is not None:
                print(f"[cleanup][ABORT] 上游配额耗尽，已保留已完成进度并熔断: {quota_exc}")
                raise quota_exc
            return merged_cnt
        finally:
            con.close()
