"""L4 客观事实树抽取：拓扑规整、publisher_mode 一手校验、完整归因路径 path_key 原位复用与无锁并发。"""

from __future__ import annotations

import concurrent.futures
import json
import re
import sqlite3
from datetime import timedelta
from typing import Any
from urllib.parse import urlparse

from illa.config import Settings, format_local_for_prompt, now_utc, now_utc_iso, sha256_text
from illa.db import acquire_lock, open_content, open_facts
from illa.ingest.clean import is_truncated_stub, preprocess_html_inline_links
from illa.intel.embed import embed_missing_for_articles
from illa.intel.entities import (
    bootstrap_official_entities,
    get_or_create_entity,
    is_ambiguous_bare_name,
    prune_orphan_entities,
)
from illa.intel.refs import extract_regex_refs, is_noise_shell_url, normalize_ref
from illa.llm import QuotaExhaustedError, chat_json
from illa.prompts import load_prompt
from illa.rules.intel import (
    GENERIC_DOC_ALIASES,
    GENERIC_NOISE_ENTITIES,
    GENERIC_NOISE_PREFIXES,
    GENERIC_NOISE_SUFFIXES,
    ISO_EVENT_TIME_RE,
    split_parallel_speakers,
)
from illa.text_chunk import split_text_chunks

EXTRACTOR_VERSION = "v2.2"
MAX_INPUT_CHARS = 70000
VALID_ENTITY_TYPES = frozenset({"person", "org", "product", "place", "law_policy", "event"})
VALID_REF_TYPES = frozenset({"url", "doc_no", "cve", "repo_release"})


def _sanitize_event_time(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "-"):
        return None
    s = s.replace("T", " ")
    if ISO_EVENT_TIME_RE.match(s):
        return s
    for pat in (r"^(\d{4}-\d{2}-\d{2}\s\d{2}:\d{2})", r"^(\d{4}-\d{2}-\d{2})", r"^(\d{4}-\d{2})", r"^(\d{4})$"):
        m = re.match(pat, s)
        if m:
            return m.group(1)
    return None


def _is_generic_entity(name: str) -> bool:
    s = name.strip()
    if not s or len(s) <= 1:
        return True
    if s in GENERIC_NOISE_ENTITIES or s in GENERIC_DOC_ALIASES:
        return True
    if s.endswith(GENERIC_NOISE_SUFFIXES):
        return True
    if s.startswith(GENERIC_NOISE_PREFIXES):
        return True
    return False


def _is_valid_alias(alias: str) -> bool:
    s = alias.strip()
    if _is_generic_entity(s):
        return False
    if len(s) < 4 and any("\u4e00" <= ch <= "\u9fff" for ch in s):
        return False
    return True


def _clean_entity_name(name: str, etype: str) -> str:
    s = name.strip()
    if etype == "law_policy":
        s = s.strip("《》")
    return s


def _topo_sort_and_normalize_nodes(raw_nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_code: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for idx, n in enumerate(raw_nodes, 1):
        if not isinstance(n, dict):
            continue
        code = str(n.get("node_code") or idx).strip()
        seq = idx
        while code == "0" or code in by_code:
            code = f"n{seq}"
            seq += 1
        item = dict(n)
        item["node_code"] = code
        item["parent_code"] = str(n.get("parent_code") or "0").strip() or "0"
        by_code[code] = item
        ordered.append(item)

    for code in list(by_code):
        if by_code[code]["parent_code"] == code:
            by_code[code]["parent_code"] = "0"

    visited: set[str] = set()
    result: list[dict[str, Any]] = []

    def visit(code: str, stack: set[str]) -> None:
        if code in visited or code not in by_code:
            return
        node = by_code[code]
        pcode = node["parent_code"]
        if pcode != "0" and pcode in by_code and pcode not in stack:
            visit(pcode, stack | {code})
        elif pcode != "0" and pcode not in by_code:
            node["parent_code"] = "0"
        elif pcode != "0" and pcode in stack:
            node["parent_code"] = "0"
        visited.add(code)
        result.append(node)

    for n in ordered:
        visit(n["node_code"], set())

    effective_parent = {n["node_code"]: n["parent_code"] for n in result}
    non_empty_codes = {n["node_code"] for n in result if str(n.get("content") or "").strip()}
    for n in result:
        p = n["parent_code"]
        seen_p: set[str] = set()
        while p != "0" and p not in non_empty_codes and p not in seen_p:
            seen_p.add(p)
            p = effective_parent.get(p, "0")
        n["parent_code"] = p

    children_map: dict[str, list[dict[str, Any]]] = {}
    for n in result:
        if n["node_code"] in non_empty_codes:
            children_map.setdefault(n["parent_code"], []).append(n)

    has_children = {p for p, kids in children_map.items() if p != "0" and kids}
    renumbered: list[dict[str, Any]] = []

    def renumber(pcode: str, prefix: str) -> None:
        parent_eff = prefix or "0"
        for i, child in enumerate(children_map.get(pcode, []), 1):
            old_code = child["node_code"]
            new_code = f"{i}" if not prefix else f"{prefix}.{i}"
            child["effective_code"] = new_code
            child["effective_parent_code"] = parent_eff
            child["effective_role"] = "relay" if old_code in has_children else "leaf"
            renumbered.append(child)
            renumber(old_code, new_code)

    renumber("0", "")
    return renumbered


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def compute_path_key(
    parent_path_key: str,
    node_role: str,
    is_firsthand: int,
    event_time: str | None,
    speaker: str,
    content: str,
) -> str:
    """生成完整归因路径指纹（含一手标记与事件时间），用于重抽时无损原位复用 claim.id。"""
    return sha256_text(
        f"{parent_path_key}|{node_role}|{is_firsthand}|{event_time or ''}|{_norm_ws(speaker)}|{_norm_ws(content)}"
    )


def _coerce_opt_bool(val: Any) -> int | None:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)) and val in (0, 1):
        return int(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return 1
        if low in ("false", "0", "no"):
            return 0
    return None


def _merge_chunk_raw_nodes(chunk_results: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """合并多分段抽取的原始节点列表：加前缀隔离 node_code、去重重叠区重复叶节点，并递归剔除失去子节点的空壳 relay。"""
    if len(chunk_results) == 1:
        return chunk_results[0]
    merged: list[dict[str, Any]] = []
    intended_relays: set[str] = set()
    seen_leaf_sigs: set[tuple[str, str]] = set()
    for c_idx, raw_nodes in enumerate(chunk_results, 1):
        prefix = f"c{c_idx}_"
        parent_codes = {
            str(n.get("parent_code") or "0").strip()
            for n in raw_nodes
            if isinstance(n, dict)
        }
        for n_idx, n in enumerate(raw_nodes, 1):
            if not isinstance(n, dict):
                continue
            code = str(n.get("node_code") or n_idx).strip()
            pcode = str(n.get("parent_code") or "0").strip() or "0"
            is_relay = code in parent_codes or str(n.get("node_role") or "").strip().lower() == "relay"
            spk_norm = _norm_ws(str(n.get("speaker") or "")).lower()
            cnt_norm = _norm_ws(str(n.get("content") or ""))
            if not is_relay and cnt_norm:
                sig = (spk_norm, cnt_norm)
                if sig in seen_leaf_sigs:
                    continue
                seen_leaf_sigs.add(sig)
            new_code = f"{prefix}{code}"
            if is_relay:
                intended_relays.add(new_code)
            item = dict(n)
            item["node_code"] = new_code
            item["parent_code"] = "0" if pcode == "0" else f"{prefix}{pcode}"
            merged.append(item)

    # 递归剔除原本是 relay 但子叶节点全被重叠去重删光后剩下的孤儿空壳节点
    while intended_relays:
        active_parents = {str(n.get("parent_code") or "0") for n in merged}
        dead_relays = {
            str(n["node_code"])
            for n in merged
            if str(n["node_code"]) in intended_relays and str(n["node_code"]) not in active_parents
        }
        if not dead_relays:
            break
        merged = [n for n in merged if str(n["node_code"]) not in dead_relays]
        intended_relays -= dead_relays
    return merged


def _call_extract_llm(
    settings: Settings,
    art: dict[str, Any],
    *,
    cleaned: str | None = None,
) -> tuple[str, list[dict[str, Any]], int | None]:
    if cleaned is None:
        cleaned = preprocess_html_inline_links(art.get("content_html"), art.get("content_text"))
    c_hash = sha256_text(cleaned)
    _, pub_local = format_local_for_prompt(str(art.get("published_at") or ""), settings.timezone_name)
    source_name = str(art.get("source_name") or art.get("source_id"))
    article_link = str(art.get("link") or "")
    sys_prompt = load_prompt("extract_claims", settings.prompts_dir)
    chunk_chars = max(2000, int(getattr(settings, "extract_chunk_chars", 28000)))
    chunks = split_text_chunks(cleaned, max_chars=chunk_chars, overlap_chars=600) or [cleaned]
    total = len(chunks)

    chunk_nodes: list[list[dict[str, Any]]] = []
    has_spec_vals: list[int] = []
    for idx, ch in enumerate(chunks, 1):
        part_hint = f"（第 {idx}/{total} 段）" if total > 1 else ""
        user_prompt = (
            f"【输入元数据】\n"
            f"- 来源名称：{source_name}\n"
            f"- 本地发布时间：{pub_local}\n"
            f"- 原文链接：{article_link}\n\n"
            f"标题：{art['title']}{part_hint}\n\n正文：\n{ch}"
        )
        res_obj, _ = chat_json(
            settings,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            model=settings.extract_model,
            temperature=0.2,
            reasoning_effort=settings.extract_reasoning,
        )
        raw_nodes = res_obj.get("nodes")
        if not isinstance(raw_nodes, list):
            raise ValueError("JSON 缺少 nodes 列表")
        if raw_nodes:
            chunk_nodes.append(raw_nodes)
        raw_spec = res_obj.get("has_speculation")
        coerced_spec = _coerce_opt_bool(raw_spec)
        if coerced_spec is not None:
            has_spec_vals.append(coerced_spec)

    merged_raw = _merge_chunk_raw_nodes(chunk_nodes) if chunk_nodes else []
    nodes = _topo_sort_and_normalize_nodes(merged_raw)
    if not nodes:
        raise ValueError("未抽取出任何有效事实节点")
    has_spec: int | None = (1 if any(has_spec_vals) else 0) if has_spec_vals else None
    return c_hash, nodes, has_spec


def _parse_domains_json(raw: Any) -> set[str]:
    out: set[str] = set()
    try:
        vals = json.loads(str(raw or "[]"))
        if isinstance(vals, str):
            vals = [vals]
        if isinstance(vals, list):
            for d in vals:
                ds = str(d).strip().lower().lstrip(".")
                if ds.startswith("www."):
                    ds = ds[4:]
                if ds:
                    out.add(ds)
    except Exception:
        pass
    return out


def _host_matches_domains(url_str: str, domains: set[str]) -> bool:
    if not domains:
        return False
    host = (urlparse(url_str).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in domains)


def _coerce_bool_flag(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if val != 0 else 0
    s = str(val or "").strip().lower()
    return 1 if s in ("1", "true", "yes") else 0


def _save_extracted_article(
    settings: Settings,
    facts: sqlite3.Connection,
    art: dict[str, Any],
    cleaned_text: str,
    c_hash: str,
    nodes: list[dict[str, Any]],
    *,
    prune_orphans: bool = True,
    has_speculation: int | None = None,
) -> None:
    aid = int(art["id"])
    sid = str(art["source_id"])
    sname = str(art.get("source_name") or sid)
    pub_mode = str(art.get("publisher_mode") or "media_or_aggregator")
    art_url = str(art.get("link") or "")
    pub_utc = str(art["published_at"])
    first_seen = art.get("first_seen_at")
    eff_utc = str(art["effective_at"])
    ing_mode = str(art.get("ingest_mode") or "live")
    ext_id = f"{settings.extract_model}:{EXTRACTOR_VERSION}"
    now_ts = now_utc_iso()

    official_eids = {
        int(r[0])
        for r in facts.execute("SELECT entity_id FROM source_entities WHERE source_id = ?", (sid,)).fetchall()
    }
    affiliated_official_eids: set[int] = set(official_eids)
    if official_eids:
        ph_o = ",".join("?" for _ in official_eids)
        for r in facts.execute(
            f"SELECT id FROM entities WHERE affiliation_entity_id IN ({ph_o}) AND merged_into_id IS NULL",
            sorted(official_eids),
        ).fetchall():
            affiliated_official_eids.add(int(r[0]))
    other_official_eids = {
        int(r[0])
        for r in facts.execute("SELECT entity_id FROM source_entities WHERE source_id != ?", (sid,)).fetchall()
    } - affiliated_official_eids

    official_domains = _parse_domains_json(art.get("official_domains"))
    if official_eids:
        ph_o = ",".join("?" for _ in official_eids)
        for r in facts.execute(f"SELECT official_domains FROM entities WHERE id IN ({ph_o})", sorted(official_eids)).fetchall():
            official_domains.update(_parse_domains_json(r[0]))
    if not official_domains:
        # 若未显式配 official_domains，尝试从 source_url 取主机名；若仅有官方绑定实体且未配域名，则允许该绑定实体自身通过
        src_url = str(art.get("source_url") or "")
        if src_url:
            sh = (urlparse(src_url).hostname or "").lower()
            if sh.startswith("www."):
                sh = sh[4:]
            if sh:
                official_domains.add(sh)
    url_matches_official_domain = _host_matches_domains(art_url, official_domains) if official_domains else bool(official_eids)

    # 先读取既有节点，防止大模型异常返回空数组时误清掉历史事实树
    old_rows = facts.execute(
        "SELECT id, path_key, node_role FROM claims WHERE article_id = ? ORDER BY id", (aid,)
    ).fetchall()
    if not nodes:
        if any(str(r["node_role"]) != "root" for r in old_rows):
            raise ValueError(f"article={aid} 抽取返回空节点，拒绝覆盖已有 {len(old_rows)} 条旧事实节点")
        raise ValueError(f"article={aid} 未抽取出任何有效事实节点")

    with facts:
        facts.execute(
            """
            INSERT INTO ingest_log(
                article_id, source_id, source_name, publisher_mode, title, article_url,
                published_at, first_seen_at, effective_at, ingest_mode, content_hash,
                correlated_hash, fail_hash, fail_count, error, extractor_id, has_speculation, processed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, NULL, ?, ?, ?)
            ON CONFLICT(article_id) DO UPDATE SET
                source_id=excluded.source_id,
                source_name=excluded.source_name,
                publisher_mode=excluded.publisher_mode,
                title=excluded.title,
                article_url=excluded.article_url,
                published_at=excluded.published_at,
                first_seen_at=excluded.first_seen_at,
                effective_at=excluded.effective_at,
                ingest_mode=excluded.ingest_mode,
                content_hash=excluded.content_hash,
                correlated_hash=NULL,
                fail_hash=NULL,
                fail_count=0,
                error=NULL,
                extractor_id=excluded.extractor_id,
                has_speculation=excluded.has_speculation,
                processed_at=excluded.processed_at
            """,
            (
                aid, sid, sname, pub_mode, str(art["title"]), art_url,
                pub_utc, first_seen, eff_utc, ing_mode, c_hash, ext_id, has_speculation, now_ts,
            ),
        )

        # 读取已有节点按路径队列原位复用（同文多节点 FIFO 消费不踩踏）；root 按 article_id 原位复用，不随标题/源改名震荡
        old_by_path: dict[str, list[sqlite3.Row]] = {}
        old_root_row: sqlite3.Row | None = None
        for r in old_rows:
            if str(r["node_role"]) == "root" and old_root_row is None:
                old_root_row = r
            elif r["path_key"]:
                old_by_path.setdefault(str(r["path_key"]), []).append(r)

        root_content = f"发布文章《{art['title']}》"
        root_time = pub_utc[:16].replace("T", " ")
        root_pkey = compute_path_key("ROOT", "root", 1, str(aid), "ROOT", "ROOT")
        if old_root_row is not None:
            root_id = int(old_root_row["id"])
            facts.execute(
                "UPDATE claims SET path_key=?, speaker=?, event_time=?, content=? WHERE id=?",
                (root_pkey, sname, root_time, root_content, root_id),
            )
            facts.execute("DELETE FROM claim_refs WHERE claim_id = ?", (root_id,))
            facts.execute("DELETE FROM claim_entities WHERE claim_id = ?", (root_id,))
        else:
            cur = facts.execute(
                """
                INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at)
                VALUES (?, NULL, ?, '0', 'root', 1, ?, ?, ?, ?)
                """,
                (aid, root_pkey, sname, root_time, root_content, now_ts),
            )
            root_id = int(cur.lastrowid or 0)

        kept_ids: set[int] = {root_id}
        code_to_id: dict[str, int] = {"0": root_id}
        code_to_pkey: dict[str, str] = {"0": root_pkey}
        code_to_firsthand: dict[str, int] = {"0": 1}

        root_eid = next(iter(official_eids), None)
        if root_eid is None:
            root_eid = get_or_create_entity(facts, sname, "org", source="auto_extract")
        facts.execute(
            "INSERT OR IGNORE INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, ?, 'speaker')",
            (root_id, root_eid, root_eid, sname),
        )
        art_norm_url = normalize_ref("url", art_url)
        if art_norm_url:
            facts.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, 'url', ?)",
                (aid, root_id, art_norm_url),
            )

        assigned_non_url: set[tuple[str, str]] = set()
        seen_node_refs: set[tuple[int, str, str]] = set()

        def _add_node_ref(claim_id: int, rtype: str, rval: str) -> None:
            if not rval or (rtype == "url" and rval == art_norm_url):
                return
            key = (claim_id, rtype, rval)
            if key in seen_node_refs:
                return
            seen_node_refs.add(key)
            facts.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, ?, ?)",
                (aid, claim_id, rtype, rval),
            )
            if rtype != "url":
                assigned_non_url.add((rtype, rval))

        for n in nodes:
            content = str(n.get("content") or "").strip()
            speaker = str(n.get("speaker") or "").strip() or sname
            role = str(n["effective_role"])
            pcode = str(n.get("effective_parent_code") or n["parent_code"])
            ncode = str(n["effective_code"])
            pid = code_to_id.get(pcode, root_id)
            ppkey = code_to_pkey.get(pcode, root_pkey)
            parent_is_1st = code_to_firsthand.get(pcode, 1)
            etime = _sanitize_event_time(n.get("event_time"))

            ents_to_bind: list[tuple[int, str]] = []
            for ent in n.get("entities") or []:
                if not isinstance(ent, dict):
                    continue
                ename = str(ent.get("name") or "").strip()
                etype = str(ent.get("type") or "org").strip().lower()
                if etype not in VALID_ENTITY_TYPES:
                    etype = "org"
                ename = _clean_entity_name(ename, etype)
                if not ename or _is_generic_entity(ename):
                    continue
                raw_aliases = [str(a).strip() for a in (ent.get("aliases") or []) if str(a).strip()]
                valid_aliases = [
                    a for a in raw_aliases if _is_valid_alias(a) and not is_ambiguous_bare_name(a, etype)
                ]
                eid = get_or_create_entity(
                    facts, ename, etype, source="auto_extract",
                    upgrade_type=True, lookup_aliases=valid_aliases, scope_article_id=aid,
                )
                if not is_ambiguous_bare_name(ename, etype):
                    for al in valid_aliases:
                        facts.execute(
                            "INSERT OR IGNORE INTO entity_aliases(alias, entity_id, source, locked, created_at) VALUES (?, ?, 'auto_extract', 0, ?)",
                            (al, eid, now_ts),
                        )
                ents_to_bind.append((eid, ename))

            spk_type_raw = str(n.get("speaker_type") or "org").strip().lower()
            spk_type = spk_type_raw if spk_type_raw in ("person", "org") else "org"
            spk_eids: list[tuple[int, str]] = []
            if not _is_generic_entity(speaker):
                parts = split_parallel_speakers(speaker)
                for part in parts:
                    if not _is_generic_entity(part):
                        seid = get_or_create_entity(
                            facts, part, spk_type, source="auto_extract",
                            upgrade_type=(spk_type == "person"), scope_article_id=aid,
                        )
                        spk_eids.append((seid, part))

            # publisher_mode 严谨一手校验：媒体强制 0；self_published 必须域名匹配、非第三方主体且无转述父节点；未知模式一律压 0
            raw_1st = _coerce_bool_flag(n.get("is_firsthand"))
            if pub_mode == "media_or_aggregator":
                is_1st = 0
            elif pub_mode == "self_published":
                if not url_matches_official_domain or (pcode != "0" and parent_is_1st == 0):
                    is_1st = 0
                elif any(seid in other_official_eids for seid, _ in spk_eids):
                    is_1st = 0
                elif spk_eids and not any(seid in affiliated_official_eids for seid, _ in spk_eids):
                    if speaker.lower() != sname.lower() and spk_type == "org":
                        is_1st = 0
                    else:
                        is_1st = raw_1st
                elif not spk_eids and speaker.lower() != sname.lower():
                    # 发言人为泛指词（如“某外媒发言人/知情人士”）且非发布源自身时，严禁放行一手标记
                    is_1st = 0
                else:
                    is_1st = raw_1st
            elif pub_mode == "hosted_multi_author":
                is_1st = 0 if (pcode != "0" and parent_is_1st == 0) else raw_1st
            else:
                is_1st = 0

            pkey = compute_path_key(ppkey, role, is_1st, etime, speaker, content)
            q_match = old_by_path.get(pkey)
            if q_match:
                matched = q_match.pop(0)
                cid = int(matched["id"])
                # 务必同步刷新 parent_id，彻底杜绝父节点不复用时被 ON DELETE CASCADE 误删
                facts.execute(
                    "UPDATE claims SET parent_id=?, node_code=?, event_time=? WHERE id=?",
                    (pid, ncode, etime, cid),
                )
                facts.execute("DELETE FROM claim_refs WHERE claim_id=?", (cid,))
                facts.execute("DELETE FROM claim_entities WHERE claim_id=?", (cid,))
            else:
                cur = facts.execute(
                    """
                    INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (aid, pid, pkey, ncode, role, is_1st, speaker, etime, content, now_ts),
                )
                cid = int(cur.lastrowid or 0)

            kept_ids.add(cid)
            code_to_id[ncode] = cid
            code_to_pkey[ncode] = pkey
            code_to_firsthand[ncode] = is_1st

            for eid, raw_m in ents_to_bind:
                facts.execute(
                    "INSERT OR IGNORE INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, ?, 'subject')",
                    (cid, eid, eid, raw_m),
                )
            for seid, raw_s in spk_eids:
                facts.execute(
                    "INSERT OR IGNORE INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, ?, 'speaker')",
                    (cid, seid, seid, raw_s),
                )

            for rf in n.get("refs") or []:
                if not isinstance(rf, dict):
                    continue
                rtype = str(rf.get("type") or "url").strip().lower()
                if rtype not in VALID_REF_TYPES:
                    continue
                raw_val = str(rf.get("value") or "")
                if rtype == "url" and is_noise_shell_url(raw_val):
                    continue
                _add_node_ref(cid, rtype, normalize_ref(rtype, raw_val))

            for rtype, rval in extract_regex_refs(content):
                _add_node_ref(cid, rtype, rval)

        for rtype, rval in extract_regex_refs(cleaned_text):
            if rtype != "url" and (rtype, rval) not in assigned_non_url:
                facts.execute(
                    "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, ?, ?)",
                    (aid, root_id, rtype, rval),
                )

        # 淘汰未命中节点：先在同事务精准删光非锁定 AI 自动边，再删淘汰节点（人工锁边凭 ON DELETE SET NULL + 快照保留）
        drop_ids = [int(r["id"]) for r in old_rows if int(r["id"]) not in kept_ids]
        for i in range(0, len(drop_ids), 400):
            chunk_d = drop_ids[i : i + 400]
            ph_d = ",".join("?" for _ in chunk_d)
            facts.execute(
                f"DELETE FROM claim_relations WHERE locked = 0 AND (from_claim_id IN ({ph_d}) OR to_claim_id IN ({ph_d}))",
                chunk_d + chunk_d,
            )
            facts.execute(f"DELETE FROM claims WHERE id IN ({ph_d})", chunk_d)
        # 重抽后树结构或抽取模型可能变化，失效含本文的 evaluated_pairs 缓存，保证下次 correlate 不因正文 hash 未变而跳过
        facts.execute("DELETE FROM evaluated_pairs WHERE art_a = ? OR art_b = ?", (aid, aid))
        if old_rows and prune_orphans:
            prune_orphan_entities(facts)


def run_extract(
    settings: Settings,
    *,
    limit: int = 15,
    article_ids: list[int] | None = None,
    retry_failed: bool = False,
    workers: int = 3,
    force: bool = False,
    window_days: int | None = None,
) -> list[int]:
    """增量/指定文章抽取事实树并生成 Leaf Embedding（无长事务锁，游标分页绝不饿死历史/回拉队列）。"""
    with acquire_lock(settings, "extract"):
        facts = open_facts(settings)
        try:
            content_ro = open_content(settings, readonly=True)
            try:
                log_map: dict[int, sqlite3.Row] = {}

                def _load_log_for_ids(ids: list[int]) -> None:
                    missing = [i for i in ids if i not in log_map]
                    for idx_i in range(0, len(missing), 400):
                        chk = missing[idx_i : idx_i + 400]
                        ph_l = ",".join("?" for _ in chk)
                        for lr_row in facts.execute(
                            f"SELECT article_id, content_hash, fail_hash, fail_count, extractor_id, processed_at FROM ingest_log WHERE article_id IN ({ph_l})",
                            chk,
                        ).fetchall():
                            log_map[int(lr_row["article_id"])] = lr_row

                if article_ids:
                    _load_log_for_ids(article_ids)
                ext_id = f"{settings.extract_model}:{EXTRACTOR_VERSION}"
                todo: list[tuple[dict[str, Any], str, str]] = []
                select_cols = (
                    "a.id, a.source_id, a.title, a.link, a.content_html, a.content_text, "
                    "a.content_source, a.ingest_mode, a.published_at, a.first_seen_at, a.effective_at, "
                    "s.name AS source_name, s.url AS source_url, s.publisher_mode, s.official_domains"
                )

                def _consider_rows(rows: list[sqlite3.Row]) -> bool:
                    for r in rows:
                        art = dict(r)
                        aid = int(art["id"])
                        if is_truncated_stub(art.get("content_text"), art.get("content_source")):
                            continue
                        cleaned = preprocess_html_inline_links(art.get("content_html"), art.get("content_text"))
                        c_hash = sha256_text(cleaned)
                        prev = log_map.get(aid)
                        if prev and not force:
                            if prev["content_hash"] == c_hash:
                                continue
                            if not retry_failed and prev["fail_hash"] == c_hash and int(prev["fail_count"] or 0) >= 2:
                                continue
                        todo.append((art, cleaned, c_hash))
                        if not article_ids and len(todo) >= limit:
                            return True
                    return False

                if article_ids:
                    candidates: list[sqlite3.Row] = []
                    intel_filter = "" if force else "AND s.intel_enabled = 1"
                    for idx_i in range(0, len(article_ids), 400):
                        chk_a = article_ids[idx_i : idx_i + 400]
                        ph = ",".join("?" for _ in chk_a)
                        candidates.extend(
                            content_ro.execute(
                                f"""
                                SELECT {select_cols}
                                FROM articles a JOIN sources s ON s.id = a.source_id
                                WHERE a.id IN ({ph}) AND a.content_state != 'pruned' {intel_filter}
                                """,
                                chk_a,
                            ).fetchall()
                        )
                    _consider_rows(candidates)
                elif limit > 0:
                    raw_win = getattr(settings, "extract_window_days", 30)
                    eff_window = (30 if raw_win is None else int(raw_win)) if window_days is None else int(window_days)
                    cutoff_iso = (
                        (now_utc() - timedelta(days=eff_window)).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if eff_window > 0
                        else None
                    )
                    window_sql = " AND a.effective_at >= ?" if cutoff_iso else ""
                    window_params: tuple[Any, ...] = (cutoff_iso,) if cutoff_iso else ()

                    page_size = 100
                    cursor_eff: str | None = None
                    cursor_id: int | None = None
                    while len(todo) < limit:
                        if cursor_eff is None:
                            light_page = content_ro.execute(
                                f"""
                                SELECT a.id, a.effective_at, a.content_updated_at
                                FROM articles a JOIN sources s ON s.id = a.source_id
                                WHERE a.content_state != 'pruned' AND s.intel_enabled = 1{window_sql}
                                ORDER BY a.effective_at DESC, a.id DESC
                                LIMIT ?
                                """,
                                (*window_params, page_size),
                            ).fetchall()
                        else:
                            light_page = content_ro.execute(
                                f"""
                                SELECT a.id, a.effective_at, a.content_updated_at
                                FROM articles a JOIN sources s ON s.id = a.source_id
                                WHERE a.content_state != 'pruned' AND s.intel_enabled = 1{window_sql}
                                  AND (a.effective_at < ? OR (a.effective_at = ? AND a.id < ?))
                                ORDER BY a.effective_at DESC, a.id DESC
                                LIMIT ?
                                """,
                                (*window_params, cursor_eff, cursor_eff, cursor_id, page_size),
                            ).fetchall()
                        if not light_page:
                            break
                        last_row = light_page[-1]
                        cursor_eff = str(last_row["effective_at"])
                        cursor_id = int(last_row["id"])
                        _load_log_for_ids([int(lr["id"]) for lr in light_page])

                        cand_ids: list[int] = []
                        for lr in light_page:
                            aid = int(lr["id"])
                            prev = log_map.get(aid)
                            if not force and prev and prev["content_hash"]:
                                cu = lr["content_updated_at"]
                                if not cu or str(cu) <= str(prev["processed_at"] or ""):
                                    continue
                            cand_ids.append(aid)

                        if not cand_ids:
                            continue
                        c_ph = ",".join("?" for _ in cand_ids)
                        full_rows = content_ro.execute(
                            f"""
                            SELECT {select_cols}
                            FROM articles a JOIN sources s ON s.id = a.source_id
                            WHERE a.id IN ({c_ph})
                            ORDER BY a.effective_at DESC, a.id DESC
                            """,
                            cand_ids,
                        ).fetchall()
                        if _consider_rows(full_rows):
                            break
                if todo:
                    bootstrap_official_entities(facts, content_ro)
            finally:
                content_ro.close()

            if not todo:
                return []

            results: list[tuple[dict[str, Any], str, str, list[dict[str, Any]] | None, int | None, str | None]] = []
            quota_exc: QuotaExhaustedError | None = None

            def _work(
                item: tuple[dict[str, Any], str, str],
            ) -> tuple[dict[str, Any], str, str, list[dict[str, Any]] | None, int | None, str | None, QuotaExhaustedError | None]:
                art, cleaned, c_hash = item
                try:
                    llm_res = _call_extract_llm(settings, art, cleaned=cleaned)
                    nodes = llm_res[1]
                    has_spec = llm_res[2] if len(llm_res) >= 3 else None
                    return art, cleaned, c_hash, nodes, has_spec, None, None
                except QuotaExhaustedError as qexc:
                    return art, cleaned, c_hash, None, None, str(qexc)[:400], qexc
                except Exception as exc:
                    return art, cleaned, c_hash, None, None, str(exc)[:400], None

            if workers > 1 and len(todo) > 1:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 5))
                futs = [pool.submit(_work, item) for item in todo]
                aborted = False
                try:
                    for fut in concurrent.futures.as_completed(futs):
                        art, cleaned, c_hash, nodes, has_spec, err, qexc = fut.result()
                        if qexc is not None:
                            quota_exc = qexc
                            for other in futs:
                                other.cancel()
                            aborted = True
                            break
                        results.append((art, cleaned, c_hash, nodes, has_spec, err))
                finally:
                    pool.shutdown(wait=not aborted, cancel_futures=aborted)
            else:
                for item in todo:
                    art, cleaned, c_hash, nodes, has_spec, err, qexc = _work(item)
                    if qexc is not None:
                        quota_exc = qexc
                        break
                    results.append((art, cleaned, c_hash, nodes, has_spec, err))

            def _record_extract_fail(art_row: dict[str, Any], c_hash_val: str, err_msg: str) -> None:
                now_ts = now_utc_iso()
                with facts:
                    facts.execute(
                        """
                        INSERT INTO ingest_log(
                            article_id, source_id, source_name, publisher_mode, title, article_url,
                            published_at, first_seen_at, effective_at, ingest_mode, content_hash,
                            correlated_hash, fail_hash, fail_count, error, extractor_id, processed_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, 1, ?, ?, ?)
                        ON CONFLICT(article_id) DO UPDATE SET
                            fail_count = CASE WHEN fail_hash = excluded.fail_hash THEN fail_count + 1 ELSE 1 END,
                            fail_hash = excluded.fail_hash,
                            error = excluded.error
                        """,
                        (
                            int(art_row["id"]), str(art_row["source_id"]), str(art_row.get("source_name") or ""),
                            str(art_row.get("publisher_mode") or "media_or_aggregator"),
                            str(art_row["title"]), str(art_row.get("link") or ""),
                            str(art_row["published_at"]), art_row.get("first_seen_at"),
                            str(art_row["effective_at"]), str(art_row.get("ingest_mode") or "live"),
                            c_hash_val, err_msg[:400], ext_id, now_ts,
                        ),
                    )
                print(f"[extract][FAIL] article={int(art_row['id'])}: {err_msg[:400]}")

            done_ids: list[int] = []
            for art, cleaned, c_hash, nodes, has_spec, err in results:
                aid = int(art["id"])
                if err is not None or not nodes:
                    _record_extract_fail(art, c_hash, err or "未抽取出任何有效事实节点")
                    continue

                try:
                    _save_extracted_article(
                        settings, facts, art, cleaned, c_hash, nodes, prune_orphans=False, has_speculation=has_spec
                    )
                except Exception as save_exc:
                    _record_extract_fail(art, c_hash, str(save_exc))
                    continue
                done_ids.append(aid)
                print(f"[extract][OK] article={aid} ({art.get('source_name')}) nodes={len(nodes)}")

            if done_ids:
                with facts:
                    prune_orphan_entities(facts)
            # 为本轮新抽文章及此前瞬时失败缺向量的历史文章自动补嵌 Leaf Embedding
            if settings.embed_api_key:
                embed_targets = list(done_ids)
                if not article_ids:
                    missing_emb_aids = [
                        int(r[0])
                        for r in facts.execute(
                            """
                            SELECT DISTINCT c.article_id
                            FROM claims c
                            JOIN ingest_log i ON i.article_id = c.article_id AND i.content_hash IS NOT NULL
                            LEFT JOIN claim_embeddings e ON e.claim_id = c.id AND e.model_id = ?
                            WHERE c.node_role = 'leaf' AND e.claim_id IS NULL
                            ORDER BY i.effective_at DESC
                            LIMIT ?
                            """,
                            (settings.embed_model, max(limit, 20)),
                        ).fetchall()
                    ]
                    embed_targets = list(dict.fromkeys(embed_targets + missing_emb_aids))
                if embed_targets:
                    try:
                        n_emb = embed_missing_for_articles(settings, facts, embed_targets)
                        if n_emb:
                            print(f"[embed][OK] articles={len(embed_targets)} +{n_emb} leaves")
                    except Exception as emb_exc:
                        print(f"[embed][WARN] batch={embed_targets[:5]}..: {emb_exc}")
            if quota_exc is not None:
                print(f"[extract][ABORT] 上游配额耗尽，已完成 {len(done_ids)} 篇，熔断本轮抽取: {quota_exc}")
                raise quota_exc
            return done_ids
        finally:
            facts.close()
