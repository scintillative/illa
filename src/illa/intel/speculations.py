"""预测 / 承诺 / 爆料追踪（含“实名兜底 vs 媒体代匿名担保”责任链与多源归并）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
import sqlite3
import time
from typing import Any

from illa.config import Settings, format_local_for_prompt, now_utc_iso
from illa.db import acquire_lock, open_content, open_facts
from illa.prompts import load_prompt
from illa.rules.intel import SPEC_NEGATION_RE as _NEGATION_RE, SPEC_YEAR_RE as _YEAR_RE
from illa.text_chunk import split_text_chunks

PLUGIN_NAME = "speculations"
VALID_ACCOUNTABILITY_TYPES = {"named", "anonymous_backed"}
VALID_SPEC_KINDS = {"forecast", "commitment", "rumor"}
VALID_SPEC_STATUSES = {"open", "verified", "refuted", "cancelled"}
VALID_AUTO_VERDICTS = {"verified", "refuted", "cancelled"}

_NORM_SPACE_RE = re.compile(r"\s+")
_NORM_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+")


def _is_same_prediction(a: str, b: str, *, kind_a: str, kind_b: str) -> bool:
    if kind_a != kind_b:
        return False
    years_a = set(_YEAR_RE.findall(a or ""))
    years_b = set(_YEAR_RE.findall(b or ""))
    if years_a and years_b and not (years_a & years_b):
        return False
    if bool(_NEGATION_RE.search(a or "")) != bool(_NEGATION_RE.search(b or "")):
        return False
    return _bigram_jaccard(a, b) >= 0.55


def _norm_key_text(text: str) -> str:
    return _NORM_PUNCT_RE.sub("", (text or "").strip().lower())


def make_spec_key(accountability_type: str, backer: str, kind: str, prediction: str) -> str:
    raw = f"{accountability_type}|{_norm_key_text(backer)}|{kind}|{_norm_key_text(prediction)[:64]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _char_bigrams(text: str) -> set[str]:
    s = _norm_key_text(text)
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _bigram_jaccard(a: str, b: str) -> float:
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _clean_item(raw: Any, source_name: str, publisher_mode: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    acc_type = str(raw.get("accountability_type") or "").strip().lower()
    if acc_type not in VALID_ACCOUNTABILITY_TYPES:
        return None
    kind = str(raw.get("kind") or "").strip().lower()
    if kind not in VALID_SPEC_KINDS:
        return None
    backer = _NORM_SPACE_RE.sub(" ", str(raw.get("backer") or "").strip())[:120]
    prediction = _NORM_SPACE_RE.sub(" ", str(raw.get("prediction") or "").strip())[:400]
    if not backer or len(prediction) < 6:
        return None
    anon_desc = (
        _NORM_SPACE_RE.sub(" ", str(raw.get("anonymous_source_desc") or "").strip())[:120]
        if acc_type == "anonymous_backed"
        else ""
    )
    raw_relayers = raw.get("relayers")
    relayers: list[str] = []
    seen_rel: set[str] = set()
    if isinstance(raw_relayers, list):
        for r in raw_relayers:
            rs = _NORM_SPACE_RE.sub(" ", str(r or "").strip())[:80]
            if rs and rs.lower() != backer.lower() and rs.lower() not in seen_rel:
                seen_rel.add(rs.lower())
                relayers.append(rs)
    # 兜底校验：媒体聚合源若既不是 backer 也没出现在 relayers 中，补挂到转述链末尾
    if publisher_mode == "media_or_aggregator" and source_name:
        if source_name.lower() != backer.lower() and source_name.lower() not in seen_rel:
            relayers.append(source_name)
    timeframe = _NORM_SPACE_RE.sub(" ", str(raw.get("target_timeframe") or "").strip())[:80] or "未明确"
    criteria = _NORM_SPACE_RE.sub(" ", str(raw.get("verification_criteria") or "").strip())[:300]
    quote = _NORM_SPACE_RE.sub(" ", str(raw.get("quote") or "").strip())[:160]
    return {
        "spec_key": make_spec_key(acc_type, backer, kind, prediction),
        "accountability_type": acc_type,
        "backer": backer,
        "anonymous_source_desc": anon_desc,
        "relayers": relayers,
        "kind": kind,
        "prediction": prediction,
        "target_timeframe": timeframe,
        "verification_criteria": criteria,
        "quote": quote,
    }


def _extract_article_speculations(
    settings: Settings,
    art: dict[str, Any],
) -> list[dict[str, Any]]:
    from illa.llm import chat_json

    raw_body = str(art.get("content_text") or "").strip()
    title = str(art.get("title") or "")
    chunk_chars = max(1000, int(getattr(settings, "speculation_chunk_chars", 12000)))
    chunks = split_text_chunks(raw_body, max_chars=chunk_chars, overlap_chars=400) or [raw_body]
    sys_prompt = load_prompt("extract_speculations", settings.prompts_dir)

    cleaned: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    total = len(chunks)
    for idx, chunk_body in enumerate(chunks, 1):
        part_tag = f"（第 {idx}/{total} 段）" if total > 1 else ""
        user_msg = (
            f"订阅源名称: {art['source_name']}\n"
            f"订阅源发布模式: {art['publisher_mode']}\n"
            f"发布时间: {art.get('effective_at') or '未知'}\n"
            f"<article>\n"
            f"标题: {title}{part_tag}\n\n"
            f"正文:\n{chunk_body}\n"
            f"</article>"
        )
        data, _usage = chat_json(
            settings,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            reasoning_effort=settings.extract_reasoning,
        )
        raw_items = data.get("items") if isinstance(data, dict) else []
        if not isinstance(raw_items, list):
            continue
        for raw in raw_items:
            item = _clean_item(raw, str(art["source_name"]), str(art["publisher_mode"]))
            if not item or item["spec_key"] in seen_keys:
                continue
            # 跨分段重叠区域二次语义去重
            item_backer_norm = _norm_key_text(item["backer"])
            if any(
                ex["accountability_type"] == item["accountability_type"]
                and _norm_key_text(ex["backer"]) == item_backer_norm
                and _is_same_prediction(
                    ex["prediction"], item["prediction"], kind_a=ex["kind"], kind_b=item["kind"]
                )
                for ex in cleaned
            ):
                continue
            seen_keys.add(item["spec_key"])
            cleaned.append(item)
    return cleaned


def _save_article_speculations(
    fcon: sqlite3.Connection,
    art: dict[str, Any],
    items: list[dict[str, Any]],
) -> tuple[bool, int]:
    """短事务写入单篇预测结果：乐观 CAS 校验 content_hash + 保护人工锁定/定态记录防覆盖防翻倍。"""
    aid = int(art["article_id"])
    expected_hash = str(art["content_hash"])
    eff = str(art["effective_at"])
    now_ts = now_utc_iso()

    with fcon:
        cur_log = fcon.execute(
            "SELECT content_hash FROM ingest_log WHERE article_id = ?",
            (aid,),
        ).fetchone()
        if not cur_log or str(cur_log["content_hash"] or "") != expected_hash:
            return False, 0

        # 保留已锁定或已人工定态（verified/refuted/cancelled）的历史记录
        protected_rows = fcon.execute(
            """
            SELECT spec_key, accountability_type, backer, kind, prediction
            FROM claim_speculations
            WHERE article_id = ? AND (locked = 1 OR status != 'open')
            """,
            (aid,),
        ).fetchall()
        protected_keys = {str(r["spec_key"]) for r in protected_rows}
        protected_sigs = [
            (
                str(r["accountability_type"]),
                _norm_key_text(str(r["backer"])),
                str(r["kind"]),
                str(r["prediction"]),
            )
            for r in protected_rows
        ]

        fcon.execute(
            """
            DELETE FROM claim_speculations
            WHERE article_id = ? AND locked = 0 AND status = 'open'
            """,
            (aid,),
        )

        inserted = 0
        for item in items:
            if item["spec_key"] in protected_keys:
                continue
            item_backer_norm = _norm_key_text(item["backer"])
            if any(
                acc == item["accountability_type"]
                and bnorm == item_backer_norm
                and _is_same_prediction(pred, item["prediction"], kind_a=knd, kind_b=item["kind"])
                for acc, bnorm, knd, pred in protected_sigs
            ):
                continue
            fcon.execute(
                """
                INSERT INTO claim_speculations(
                    article_id, claim_id, spec_key, accountability_type, backer,
                    anonymous_source_desc, relayers_json, kind, prediction,
                    target_timeframe, verification_criteria, quote,
                    status, verdict_note, locked, effective_at, created_at, updated_at
                )
                VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', NULL, 0, ?, ?, ?)
                """,
                (
                    aid,
                    item["spec_key"],
                    item["accountability_type"],
                    item["backer"],
                    item["anonymous_source_desc"],
                    json.dumps(item["relayers"], ensure_ascii=False),
                    item["kind"],
                    item["prediction"],
                    item["target_timeframe"],
                    item["verification_criteria"],
                    item["quote"],
                    eff,
                    now_ts,
                    now_ts,
                ),
            )
            inserted += 1

        fcon.execute(
            """
            INSERT INTO plugin_runs(plugin_name, article_id, content_hash, status, error, processed_at)
            VALUES (?, ?, ?, 'succeeded', NULL, ?)
            ON CONFLICT(plugin_name, article_id) DO UPDATE SET
                content_hash = excluded.content_hash,
                status = 'succeeded',
                error = NULL,
                processed_at = excluded.processed_at
            """,
            (PLUGIN_NAME, aid, expected_hash, now_ts),
        )
    return True, inserted


def _record_plugin_failure(
    fcon: sqlite3.Connection,
    article_id: int,
    content_hash: str,
    err: str,
) -> None:
    now_ts = now_utc_iso()
    with fcon:
        exists = fcon.execute("SELECT 1 FROM ingest_log WHERE article_id = ?", (article_id,)).fetchone()
        if not exists:
            return
        fcon.execute(
            """
            INSERT INTO plugin_runs(plugin_name, article_id, content_hash, status, error, processed_at)
            VALUES (?, ?, ?, 'failed', ?, ?)
            ON CONFLICT(plugin_name, article_id) DO UPDATE SET
                content_hash = excluded.content_hash,
                status = 'failed',
                error = excluded.error,
                processed_at = excluded.processed_at
            """,
            (PLUGIN_NAME, article_id, content_hash, err[:400], now_ts),
        )


def run_speculations(
    settings: Settings,
    *,
    limit: int = 20,
    workers: int = 4,
    force: bool = False,
    retry_failed: bool = False,
) -> dict[str, int]:
    """运行预测/承诺/爆料平行插件：只读 content.db，独立水位写入 facts.db。"""
    if not settings.content_db.is_file() or not settings.facts_db.is_file():
        return {"processed": 0, "extracted": 0, "failed": 0}

    with acquire_lock(settings, "plugins"):
        # 确保 facts.db 具备最新预测账本表，并用 (effective_at, article_id) 游标分页防止不可抽存量文章饿死队列
        tasks: list[dict[str, Any]] = []
        page_size = 100
        cursor_eff: str | None = None
        cursor_aid: int | None = None

        fcon = open_facts(settings)
        ccon = open_content(settings, readonly=True)
        try:
            src_cols = {str(r["name"]) for r in ccon.execute("PRAGMA table_info(sources)").fetchall()}
            intel_filter = "AND COALESCE(s.intel_enabled, 1) = 1" if "intel_enabled" in src_cols else ""
            fail_clause = "OR pr.status = 'failed'" if retry_failed else ""

            while len(tasks) < limit:
                cursor_sql = ""
                params: list[Any] = []
                if cursor_eff is not None and cursor_aid is not None:
                    cursor_sql = "AND (i.effective_at < ? OR (i.effective_at = ? AND i.article_id < ?))"
                if force:
                    sql = f"""
                        SELECT i.article_id, i.source_id, i.source_name, i.publisher_mode,
                               i.title, i.effective_at, i.content_hash, i.has_speculation
                        FROM ingest_log i
                        WHERE i.content_hash IS NOT NULL AND i.content_hash != ''
                          {cursor_sql}
                        ORDER BY i.effective_at DESC, i.article_id DESC
                        LIMIT ?
                    """
                    if cursor_sql:
                        params.extend([cursor_eff, cursor_eff, cursor_aid])
                    params.append(page_size)
                else:
                    sql = f"""
                        SELECT i.article_id, i.source_id, i.source_name, i.publisher_mode,
                               i.title, i.effective_at, i.content_hash, i.has_speculation
                        FROM ingest_log i
                        LEFT JOIN plugin_runs pr
                          ON pr.plugin_name = ? AND pr.article_id = i.article_id
                        WHERE i.content_hash IS NOT NULL AND i.content_hash != ''
                          AND (
                              pr.article_id IS NULL
                              OR pr.content_hash IS DISTINCT FROM i.content_hash
                              {fail_clause}
                          )
                          {cursor_sql}
                        ORDER BY i.effective_at DESC, i.article_id DESC
                        LIMIT ?
                    """
                    params.append(PLUGIN_NAME)
                    if cursor_sql:
                        params.extend([cursor_eff, cursor_eff, cursor_aid])
                    params.append(page_size)

                cand_rows = fcon.execute(sql, params).fetchall()
                if not cand_rows:
                    break

                cursor_eff = str(cand_rows[-1]["effective_at"])
                cursor_aid = int(cand_rows[-1]["article_id"])

                aids = [int(r["article_id"]) for r in cand_rows]
                ph = ",".join("?" for _ in aids)
                text_map = {
                    int(r["id"]): str(r["content_text"] or "")
                    for r in ccon.execute(
                        f"""
                        SELECT a.id, a.content_text
                        FROM articles a
                        JOIN sources s ON s.id = a.source_id
                        WHERE a.id IN ({ph})
                          AND a.content_state = 'full'
                          AND a.content_text IS NOT NULL
                          AND length(a.content_text) >= 120
                          {intel_filter}
                        """,
                        aids,
                    ).fetchall()
                }
                for r in cand_rows:
                    aid = int(r["article_id"])
                    body = text_map.get(aid)
                    if not body:
                        continue
                    d = dict(r)
                    d["content_text"] = body
                    tasks.append(d)
                    if len(tasks) >= limit:
                        break
        finally:
            ccon.close()
            fcon.close()

        if not tasks:
            return {"processed": 0, "extracted": 0, "failed": 0}

        # 区分已由 extract 亮灯判定无预测（has_speculation == 0）的文章：直接零花费跳过，其余并发调 LLM 细拆
        skipped_no_spec: list[dict[str, Any]] = []
        llm_tasks: list[dict[str, Any]] = []
        for art in tasks:
            if not force and art.get("has_speculation") == 0:
                skipped_no_spec.append(art)
            else:
                llm_tasks.append(art)

        # 事务外并发调用 LLM
        outcomes: list[tuple[dict[str, Any], list[dict[str, Any]] | None, str | None]] = [
            (art, [], None) for art in skipped_no_spec
        ]
        from illa.llm import QuotaExhaustedError

        quota_exc: QuotaExhaustedError | None = None
        if llm_tasks:
            max_w = max(1, min(workers, len(llm_tasks)))
            if max_w == 1:
                for art in llm_tasks:
                    try:
                        items = _extract_article_speculations(settings, art)
                        outcomes.append((art, items, None))
                    except QuotaExhaustedError as qexc:
                        quota_exc = qexc
                        break
                    except Exception as exc:
                        outcomes.append((art, None, str(exc)))
            else:
                ex = ThreadPoolExecutor(max_workers=max_w)
                futs = {ex.submit(_extract_article_speculations, settings, art): art for art in llm_tasks}
                aborted = False
                try:
                    for fut in as_completed(futs):
                        art = futs[fut]
                        try:
                            outcomes.append((art, fut.result(), None))
                        except QuotaExhaustedError as qexc:
                            quota_exc = qexc
                            for other in futs:
                                other.cancel()
                            aborted = True
                            break
                        except Exception as exc:
                            outcomes.append((art, None, str(exc)))
                finally:
                    ex.shutdown(wait=not aborted, cancel_futures=aborted)

        # 毫秒级短事务逐篇落库
        processed = 0
        extracted = 0
        failed = 0
        fcon = open_facts(settings)
        try:
            for art, items, err in outcomes:
                if err is not None or items is None:
                    failed += 1
                    _record_plugin_failure(fcon, int(art["article_id"]), str(art["content_hash"]), err or "unknown")
                else:
                    committed, n_ins = _save_article_speculations(fcon, art, items)
                    if committed:
                        processed += 1
                        extracted += n_ins
        finally:
            fcon.close()

        if quota_exc is not None:
            print(f"[plugins:speculations][ABORT] 上游配额耗尽，已保留已完成的 {processed} 篇并熔断: {quota_exc}")
            raise quota_exc
        return {"processed": processed, "extracted": extracted, "failed": failed}


def list_speculations(
    settings: Settings,
    *,
    accountability_type: str = "all",
    kind: str = "all",
    status: str = "open",
    source_id: str = "",
    limit: int = 120,
) -> list[dict[str, Any]]:
    """只读查询预测账本原始记录（零重型依赖，供 CLI 与烽火 Web 复用）。"""
    if not settings.facts_db.is_file():
        return []
    fcon = open_facts(settings, readonly=True)
    try:
        return _query_speculations_rows(
            fcon,
            accountability_type=accountability_type,
            kind=kind,
            status=status,
            source_id=source_id,
            limit=max(1, min(limit, 500)),
        )
    finally:
        fcon.close()


def _query_speculations_rows(
    fcon: sqlite3.Connection,
    *,
    accountability_type: str = "all",
    kind: str = "all",
    status: str = "open",
    source_id: str = "",
    limit: int | None = 120,
    unlocked_only: bool = False,
) -> list[dict[str, Any]]:
    has_tbl = (
        fcon.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_speculations'").fetchone()
        is not None
    )
    if not has_tbl:
        return []
    spec_cols = {str(r["name"]) for r in fcon.execute("PRAGMA table_info(claim_speculations)").fetchall()}
    has_ev_cols = {"verdict_source", "evidence_article_id", "evidence_claim_id"}.issubset(spec_cols)
    if has_ev_cols:
        sql = """
            SELECT s.*,
                   COALESCE(i.source_id, '') AS source_id,
                   COALESCE(i.source_name, i.source_id, '') AS source_name,
                   COALESCE(i.title, '') AS article_title,
                   COALESCE(ev.title, '') AS evidence_title,
                   COALESCE(ev.source_name, ev.source_id, '') AS evidence_source_name,
                   COALESCE(ev.effective_at, '') AS evidence_effective_at,
                   COALESCE(evc.content, '') AS evidence_claim_content,
                   COALESCE(evc.speaker, '') AS evidence_claim_speaker
            FROM claim_speculations s
            LEFT JOIN ingest_log i ON i.article_id = s.article_id
            LEFT JOIN ingest_log ev ON ev.article_id = s.evidence_article_id
            LEFT JOIN claims evc ON evc.id = s.evidence_claim_id
            WHERE 1=1
        """
    else:
        sql = """
            SELECT s.*,
                   '' AS verdict_source,
                   NULL AS evidence_article_id,
                   NULL AS evidence_claim_id,
                   COALESCE(i.source_id, '') AS source_id,
                   COALESCE(i.source_name, i.source_id, '') AS source_name,
                   COALESCE(i.title, '') AS article_title,
                   '' AS evidence_title,
                   '' AS evidence_source_name,
                   '' AS evidence_effective_at,
                   '' AS evidence_claim_content,
                   '' AS evidence_claim_speaker
            FROM claim_speculations s
            LEFT JOIN ingest_log i ON i.article_id = s.article_id
            WHERE 1=1
        """
    params: list[Any] = []
    if accountability_type in VALID_ACCOUNTABILITY_TYPES:
        sql += " AND s.accountability_type = ?"
        params.append(accountability_type)
    if kind in VALID_SPEC_KINDS:
        sql += " AND s.kind = ?"
        params.append(kind)
    if status in VALID_SPEC_STATUSES:
        sql += " AND s.status = ?"
        params.append(status)
    if unlocked_only:
        sql += " AND s.locked = 0"
    if source_id:
        sql += " AND i.source_id = ?"
        params.append(source_id)
    sql += " ORDER BY s.effective_at DESC, s.id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(max(1, int(limit)))

    rows: list[dict[str, Any]] = []
    for r in fcon.execute(sql, params).fetchall():
        d = dict(r)
        try:
            rels = json.loads(d.get("relayers_json") or "[]")
            d["relayers"] = [str(x) for x in rels if str(x).strip()] if isinstance(rels, list) else []
        except json.JSONDecodeError:
            d["relayers"] = []
        rows.append(d)
    return rows


def group_speculation_cards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将多篇报道转述的同一预测/爆料自动归并为一张卡片（O(N) 分桶 + 特征缓存）。"""
    cards: list[dict[str, Any]] = []
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    key_index: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    for row in rows:
        acc = str(row.get("accountability_type") or "")
        backer_norm = _norm_key_text(str(row.get("backer") or ""))
        status = str(row.get("status") or "open")
        row_kind = str(row.get("kind") or "forecast")
        pred = str(row.get("prediction") or "")
        skey = str(row.get("spec_key") or "")

        bkey = (acc, backer_norm, status, row_kind)
        matched: dict[str, Any] | None = key_index.get((*bkey, skey)) if skey else None

        row_years: set[str] | None = None
        row_neg: bool | None = None
        row_bg: set[str] | None = None
        if matched is None:
            bucket = buckets.get(bkey)
            if bucket:
                row_years = set(_YEAR_RE.findall(pred))
                row_neg = bool(_NEGATION_RE.search(pred))
                row_bg = _char_bigrams(pred)
                for card in bucket:
                    c_years = card["_years"]
                    if row_years and c_years and not (row_years & c_years):
                        continue
                    if row_neg != card["_has_neg"]:
                        continue
                    c_bg = card["_bigrams"]
                    if row_bg and c_bg and (len(row_bg & c_bg) / len(row_bg | c_bg)) >= 0.55:
                        matched = card
                        break

        src_entry = {
            "article_id": int(row["article_id"]),
            "source_id": str(row.get("source_id") or ""),
            "source_name": str(row.get("source_name") or ""),
            "article_title": str(row.get("article_title") or ""),
            "effective_at": str(row.get("effective_at") or ""),
            "quote": str(row.get("quote") or ""),
        }
        row_relayers = list(row.get("relayers") or [])

        if matched is None:
            new_card = {
                "primary_id": int(row["id"]),
                "spec_ids": [int(row["id"])],
                "_years": row_years if row_years is not None else set(_YEAR_RE.findall(pred)),
                "_has_neg": row_neg if row_neg is not None else bool(_NEGATION_RE.search(pred)),
                "_bigrams": row_bg if row_bg is not None else _char_bigrams(pred),
                "accountability_type": acc,
                "backer": str(row.get("backer") or ""),
                "anonymous_source_desc": str(row.get("anonymous_source_desc") or ""),
                "relayers": list(dict.fromkeys(row_relayers)),
                "kind": row_kind,
                "prediction": pred,
                "target_timeframe": str(row.get("target_timeframe") or "未明确"),
                "verification_criteria": str(row.get("verification_criteria") or ""),
                "status": status,
                "verdict_note": str(row.get("verdict_note") or ""),
                "verdict_source": str(row.get("verdict_source") or ""),
                "evidence_article_id": int(row["evidence_article_id"]) if row.get("evidence_article_id") else None,
                "evidence_claim_id": int(row["evidence_claim_id"]) if row.get("evidence_claim_id") else None,
                "evidence_title": str(row.get("evidence_title") or ""),
                "evidence_source_name": str(row.get("evidence_source_name") or ""),
                "evidence_effective_at": str(row.get("evidence_effective_at") or ""),
                "evidence_claim_content": str(row.get("evidence_claim_content") or ""),
                "evidence_claim_speaker": str(row.get("evidence_claim_speaker") or ""),
                "locked": int(row.get("locked") or 0),
                "effective_at": str(row.get("effective_at") or ""),
                "sources": [src_entry],
            }
            cards.append(new_card)
            buckets.setdefault(bkey, []).append(new_card)
            if skey:
                key_index[(*bkey, skey)] = new_card
        else:
            matched["spec_ids"].append(int(row["id"]))
            if skey:
                key_index[(*bkey, skey)] = matched
            for rel in row_relayers:
                if rel not in matched["relayers"]:
                    matched["relayers"].append(rel)
            if not any(s["article_id"] == src_entry["article_id"] for s in matched["sources"]):
                matched["sources"].append(src_entry)
            if matched["target_timeframe"] in ("", "未明确") and row.get("target_timeframe"):
                matched["target_timeframe"] = str(row["target_timeframe"])
            if not matched["verification_criteria"] and row.get("verification_criteria"):
                matched["verification_criteria"] = str(row["verification_criteria"])
            if not matched["verdict_note"] and row.get("verdict_note"):
                matched["verdict_note"] = str(row["verdict_note"])
            if not matched["verdict_source"] and row.get("verdict_source"):
                matched["verdict_source"] = str(row["verdict_source"])
            if not matched["evidence_article_id"] and row.get("evidence_article_id"):
                matched["evidence_article_id"] = int(row["evidence_article_id"])
                matched["evidence_claim_id"] = int(row["evidence_claim_id"]) if row.get("evidence_claim_id") else None
                matched["evidence_title"] = str(row.get("evidence_title") or "")
                matched["evidence_source_name"] = str(row.get("evidence_source_name") or "")
                matched["evidence_effective_at"] = str(row.get("evidence_effective_at") or "")
                matched["evidence_claim_content"] = str(row.get("evidence_claim_content") or "")
                matched["evidence_claim_speaker"] = str(row.get("evidence_claim_speaker") or "")
            if int(row.get("locked") or 0):
                matched["locked"] = 1

    for card in cards:
        card.pop("_years", None)
        card.pop("_has_neg", None)
        card.pop("_bigrams", None)
    return cards


def set_speculation_verdict(
    settings: Settings,
    spec_ids: list[int],
    *,
    status: str,
    note: str | None = None,
) -> int:
    """人工更新预测状态（应验/落空/取消/恢复追踪）并锁定防重抽覆盖。

    note 语义：
    - note is None（快捷状态按钮未提交备注）：切回 open 时清空旧备注并解锁；其他状态保留旧备注并锁定。
    - note is str（备注表单显式提交）：空串清空旧备注（NULL），非空覆盖写入。
    """
    if status not in VALID_SPEC_STATUSES:
        raise ValueError(f"非法状态: {status}")
    clean_ids = sorted({int(x) for x in spec_ids if int(x) > 0})
    if not clean_ids or not settings.facts_db.is_file():
        return 0
    now_ts = now_utc_iso()
    fcon = open_facts(settings)
    try:
        ph = ",".join("?" for _ in clean_ids)
        with fcon:
            if note is None:
                if status == "open":
                    cur = fcon.execute(
                        f"UPDATE claim_speculations SET status = 'open', verdict_note = NULL, verdict_source = '', evidence_article_id = NULL, evidence_claim_id = NULL, locked = 0, updated_at = ? WHERE id IN ({ph})",
                        [now_ts, *clean_ids],
                    )
                else:
                    cur = fcon.execute(
                        f"""
                        UPDATE claim_speculations
                        SET status = ?,
                            verdict_note = CASE WHEN verdict_source = 'auto' AND status != ? THEN NULL ELSE verdict_note END,
                            verdict_source = 'manual',
                            evidence_article_id = NULL,
                            evidence_claim_id = NULL,
                            locked = 1,
                            updated_at = ?
                        WHERE id IN ({ph})
                        """,
                        [status, status, now_ts, *clean_ids],
                    )
            else:
                note_val = note.strip()[:300] or None
                locked_val = 0 if (status == "open" and note_val is None) else 1
                vsrc_val = "" if (status == "open" and note_val is None) else "manual"
                cur = fcon.execute(
                    f"""
                    UPDATE claim_speculations
                    SET status = ?,
                        verdict_note = ?,
                        verdict_source = ?,
                        evidence_article_id = NULL,
                        evidence_claim_id = NULL,
                        locked = ?,
                        updated_at = ?
                    WHERE id IN ({ph})
                    """,
                    [status, note_val, vsrc_val, locked_val, now_ts, *clean_ids],
                )
            return cur.rowcount
    finally:
        fcon.close()


def delete_speculation(settings: Settings, spec_ids: list[int]) -> int:
    clean_ids = sorted({int(x) for x in spec_ids if int(x) > 0})
    if not clean_ids or not settings.facts_db.is_file():
        return 0
    fcon = open_facts(settings)
    try:
        ph = ",".join("?" for _ in clean_ids)
        with fcon:
            cur = fcon.execute(f"DELETE FROM claim_speculations WHERE id IN ({ph})", clean_ids)
            return cur.rowcount
    finally:
        fcon.close()


def _build_spec_embed_text(card: dict[str, Any]) -> str:
    backer = str(card.get("backer") or "").strip()
    pred = str(card.get("prediction") or "").strip()
    criteria = str(card.get("verification_criteria") or "").strip()
    base = f"{backer}: {pred}" if backer else pred
    if criteria:
        return f"{base} | {criteria}"
    return base


def _card_min_effective_at(card: dict[str, Any]) -> str:
    effs = [str(s.get("effective_at") or "") for s in (card.get("sources") or []) if s.get("effective_at")]
    if card.get("effective_at"):
        effs.append(str(card["effective_at"]))
    return min(effs) if effs else ""


def _parse_pos_int(raw: Any) -> int | None:
    """安全解析正整数 ID：显式拒绝 bool，兼容 int 与纯数字字符串。"""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            val = int(s)
            return val if val > 0 else None
    return None


def _embed_missing_speculations(
    settings: Settings,
    fcon: sqlite3.Connection,
    cards: list[dict[str, Any]],
) -> int:
    """为缺失当前活跃模型向量的预测卡片补算 float16 归一化向量（复用组内已有向量防 primary_id 漂移重算）。"""
    if not settings.embed_api_key or not cards:
        return 0
    from illa.intel.embed import verify_and_lock_embed_meta
    from illa.llm import embed_texts

    all_sids = sorted({int(sid) for c in cards for sid in c["spec_ids"]})
    existing: set[int] = set()
    for i in range(0, len(all_sids), 400):
        chunk = all_sids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        existing.update(
            int(r[0])
            for r in fcon.execute(
                f"SELECT spec_id FROM speculation_embeddings WHERE spec_id IN ({ph}) AND model_id = ?",
                [*chunk, settings.embed_model],
            ).fetchall()
        )
    # 卡片组内只要任意一条已有向量即可复用；缺失时统一绑定组内最小 spec_id（永不因新转述漂移）
    todo = [c for c in cards if not any(int(sid) in existing for sid in c["spec_ids"])]
    if not todo:
        return 0

    inserted = 0
    batch_size = 64
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        texts = [_build_spec_embed_text(c) for c in batch]
        vecs = None
        for attempt in range(3):
            try:
                vecs = embed_texts(settings, texts)
                break
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "RPM" in msg.upper() or "rate" in msg.lower():
                    if attempt < 2:
                        time.sleep(6.0 * (attempt + 1))
                        continue
                    print(f"[plugins:verify][WARN] Embedding 触发限流，已保留前 {inserted} 条并继续回检: {msg[:120]}")
                    return inserted
                raise
        if not vecs or len(vecs) != len(batch):
            raise RuntimeError(f"预测 Embedding 返回向量数不匹配: {len(vecs) if vecs else 0} != {len(batch)}")
        dim = int(vecs[0].shape[0])
        if settings.embed_dim is not None and dim != settings.embed_dim:
            raise RuntimeError(f"Embedding 实际维度 {dim} 与配置 ILLA_EMBED_DIM={settings.embed_dim} 不符")
        verify_and_lock_embed_meta(fcon, settings.embed_model, dim)

        now_ts = now_utc_iso()
        target_sids = [min(int(sid) for sid in c["spec_ids"]) for c in batch]
        with fcon:
            # 并发安全：落库前核实 spec_id 仍存活，避免 Web 删预测触发外键 IntegrityError
            live_sids: set[int] = set()
            for j in range(0, len(target_sids), 400):
                chunk = target_sids[j : j + 400]
                ph = ",".join("?" for _ in chunk)
                live_sids.update(
                    int(r[0])
                    for r in fcon.execute(f"SELECT id FROM claim_speculations WHERE id IN ({ph})", chunk).fetchall()
                )
            rows_to_insert = [
                (sid, settings.embed_model, vec.tobytes(), now_ts)
                for sid, vec in zip(target_sids, vecs)
                if sid in live_sids
            ]
            if rows_to_insert:
                fcon.executemany(
                    """
                    INSERT INTO speculation_embeddings(spec_id, model_id, vec, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(spec_id) DO UPDATE SET
                        model_id = excluded.model_id,
                        vec = excluded.vec,
                        updated_at = excluded.updated_at
                    """,
                    rows_to_insert,
                )
        inserted += len(rows_to_insert)
        if i + batch_size < len(todo):
            time.sleep(0.5)
    return inserted


def _recall_candidates_for_cards(
    fcon: sqlite3.Connection,
    cards: list[dict[str, Any]],
    *,
    model_id: str,
    sim_threshold: float,
    top_k: int,
    expected_dim: int | None = None,
    force: bool = False,
) -> list[tuple[dict[str, Any], float, list[dict[str, Any]]]]:
    """本地 numpy 矩阵粗筛 + 双路混合召回（一半最新优先穿透复读机预告，一半相似度优先）。"""
    import numpy as np

    if not cards:
        return []

    # 1. 加载卡片组内任意可用预测向量（防 primary_id 漂移）
    all_spec_ids = sorted({int(sid) for c in cards for sid in c["spec_ids"]})
    spec_vec_map: dict[int, bytes] = {}
    for i in range(0, len(all_spec_ids), 400):
        chunk = all_spec_ids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        for r in fcon.execute(
            f"SELECT spec_id, vec FROM speculation_embeddings WHERE spec_id IN ({ph}) AND model_id = ?",
            [*chunk, model_id],
        ).fetchall():
            spec_vec_map[int(r["spec_id"])] = bytes(r["vec"])

    # 优先从 meta 表或配置读取合法维度，避免首条脏 blob 误杀全库
    dim = int(expected_dim) if expected_dim and expected_dim > 0 else 0
    if dim <= 0:
        d_row = fcon.execute("SELECT value FROM meta WHERE key = 'embed_dim'").fetchone()
        if d_row and str(d_row["value"]).isdigit():
            dim = int(d_row["value"])
    if dim <= 0:
        for blob in spec_vec_map.values():
            if len(blob) >= 4 and len(blob) % 2 == 0:
                dim = len(blob) // 2
                break
    if dim <= 0:
        return []
    expected_nbytes = dim * 2

    spec_cards_ok: list[dict[str, Any]] = []
    spec_vecs: list[np.ndarray] = []
    min_all_eff = ""
    for c in cards:
        blob: bytes | None = None
        for sid in sorted(int(x) for x in c["spec_ids"]):
            b = spec_vec_map.get(sid)
            if b is not None and len(b) == expected_nbytes:
                blob = b
                break
        if blob is None:
            continue
        spec_cards_ok.append(c)
        spec_vecs.append(np.frombuffer(blob, dtype=np.float16).astype(np.float32))
        c_min_eff = _card_min_effective_at(c)
        if c_min_eff and (not min_all_eff or c_min_eff < min_all_eff):
            min_all_eff = c_min_eff
    if not spec_cards_ok:
        return []

    # 2. 按最早预测时间下界加载同模型 leaf claim 向量（复用 idx_emb_model_eff 索引）
    if min_all_eff:
        claim_rows = fcon.execute(
            """
            SELECT ce.claim_id, ce.article_id, ce.effective_at, ce.vec, i.content_hash
            FROM claim_embeddings ce
            JOIN ingest_log i ON i.article_id = ce.article_id
            WHERE ce.model_id = ?
              AND ce.effective_at >= ?
              AND i.content_hash IS NOT NULL
              AND i.content_hash != ''
            """,
            (model_id, min_all_eff),
        ).fetchall()
    else:
        claim_rows = fcon.execute(
            """
            SELECT ce.claim_id, ce.article_id, ce.effective_at, ce.vec, i.content_hash
            FROM claim_embeddings ce
            JOIN ingest_log i ON i.article_id = ce.article_id
            WHERE ce.model_id = ?
              AND i.content_hash IS NOT NULL
              AND i.content_hash != ''
            """,
            (model_id,),
        ).fetchall()
    if not claim_rows:
        return []

    claim_ids: list[int] = []
    claim_aids: list[int] = []
    claim_effs: list[str] = []
    claim_hashes: list[str] = []
    claim_vecs: list[np.ndarray] = []
    for r in claim_rows:
        blob = bytes(r["vec"])
        if len(blob) != expected_nbytes:
            continue
        claim_ids.append(int(r["claim_id"]))
        claim_aids.append(int(r["article_id"]))
        claim_effs.append(str(r["effective_at"] or ""))
        claim_hashes.append(str(r["content_hash"] or ""))
        claim_vecs.append(np.frombuffer(blob, dtype=np.float16).astype(np.float32))
    if not claim_vecs:
        return []

    spec_mat = np.vstack(spec_vecs)
    s_norms = np.linalg.norm(spec_mat, axis=1, keepdims=True)
    spec_mat = spec_mat / np.where(s_norms > 1e-8, s_norms, 1.0)

    claim_mat = np.vstack(claim_vecs)
    c_norms = np.linalg.norm(claim_mat, axis=1, keepdims=True)
    claim_mat = claim_mat / np.where(c_norms > 1e-8, c_norms, 1.0)

    # 3. 读取全组已评估缓存 {(spec_id, article_id): content_hash}
    evaluated_map: dict[tuple[int, int], str] = {}
    if not force:
        ok_sids = sorted({int(sid) for c in spec_cards_ok for sid in c["spec_ids"]})
        for i in range(0, len(ok_sids), 400):
            chunk = ok_sids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            for r in fcon.execute(
                f"SELECT spec_id, article_id, content_hash FROM speculation_evaluated WHERE spec_id IN ({ph})",
                chunk,
            ).fetchall():
                evaluated_map[(int(r["spec_id"]), int(r["article_id"]))] = str(r["content_hash"] or "")

    # 4. 分块矩阵乘 + 双路混合召回（recent_quota 按最新时间优先，其余按相似度优先）
    raw_matches: list[tuple[dict[str, Any], float, list[tuple[int, int, str, float]]]] = []
    block_size = 256
    recent_quota = max(1, top_k // 2) if top_k >= 2 else 0
    for start in range(0, len(spec_cards_ok), block_size):
        end = min(start + block_size, len(spec_cards_ok))
        sims = spec_mat[start:end] @ claim_mat.T  # shape: (B, M)
        for bi in range(end - start):
            card = spec_cards_ok[start + bi]
            row_sims = sims[bi]
            hit_idxs = np.flatnonzero(row_sims >= sim_threshold)
            if hit_idxs.size == 0:
                continue

            src_aids = {int(s["article_id"]) for s in (card.get("sources") or []) if s.get("article_id")}
            min_eff = _card_min_effective_at(card)
            card_sids = [int(sid) for sid in card["spec_ids"]]

            eligible: list[tuple[int, int, str, str, float]] = []
            for idx in hit_idxs:
                ci = int(idx)
                aid = claim_aids[ci]
                if aid in src_aids:
                    continue
                ceff = claim_effs[ci]
                if min_eff and ceff < min_eff:
                    continue
                chash = claim_hashes[ci]
                # 检查卡片全组 spec_ids，杜绝 primary_id 漂移引发缓存穿透
                if not force and any(evaluated_map.get((sid, aid)) == chash for sid in card_sids):
                    continue
                eligible.append((claim_ids[ci], aid, ceff, chash, float(row_sims[ci])))

            if not eligible:
                continue

            picked: list[tuple[int, int, str, float]] = []
            picked_cids: set[int] = set()
            per_art_cnt: dict[int, int] = {}

            # 路一：最新优先（穿透中期“复读机预告”，直达最终结果报道）
            if recent_quota > 0:
                by_recent = sorted(eligible, key=lambda x: (x[2], x[4]), reverse=True)
                for cid, aid, _ceff, chash, sim in by_recent:
                    if per_art_cnt.get(aid, 0) >= 2:
                        continue
                    per_art_cnt[aid] = per_art_cnt.get(aid, 0) + 1
                    picked_cids.add(cid)
                    picked.append((cid, aid, chash, sim))
                    if len(picked) >= recent_quota:
                        break

            # 路二：相似度优先（补齐语义最贴合的核心事实）
            by_sim = sorted(eligible, key=lambda x: (x[4], x[2]), reverse=True)
            for cid, aid, _ceff, chash, sim in by_sim:
                if len(picked) >= top_k:
                    break
                if cid in picked_cids:
                    continue
                if per_art_cnt.get(aid, 0) >= 2:
                    continue
                per_art_cnt[aid] = per_art_cnt.get(aid, 0) + 1
                picked_cids.add(cid)
                picked.append((cid, aid, chash, sim))

            if picked:
                top_sim = max(x[3] for x in picked)
                raw_matches.append((card, top_sim, picked))

    if not raw_matches:
        return []

    # 5. 批量补充候选 claim 详情
    need_cids = sorted({cid for _, _, picks in raw_matches for cid, _, _, _ in picks})
    claim_detail: dict[int, dict[str, Any]] = {}
    for i in range(0, len(need_cids), 400):
        chunk = need_cids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        for r in fcon.execute(
            f"""
            SELECT c.id AS claim_id, c.article_id, c.speaker, c.event_time, c.content, c.is_firsthand,
                   COALESCE(i.source_name, i.source_id, '') AS source_name,
                   COALESCE(i.publisher_mode, '') AS publisher_mode,
                   COALESCE(i.title, '') AS article_title,
                   COALESCE(i.effective_at, '') AS effective_at,
                   COALESCE(i.content_hash, '') AS content_hash
            FROM claims c
            JOIN ingest_log i ON i.article_id = c.article_id
            WHERE c.id IN ({ph})
            """,
            chunk,
        ).fetchall():
            claim_detail[int(r["claim_id"])] = dict(r)

    results: list[tuple[dict[str, Any], float, list[dict[str, Any]]]] = []
    for card, top_sim, picks in raw_matches:
        cands: list[dict[str, Any]] = []
        for cid, aid, chash, sim in picks:
            d = claim_detail.get(cid)
            if not d:
                continue
            item = dict(d)
            item["similarity"] = round(sim, 4)
            item["content_hash"] = chash
            cands.append(item)
        if cands:
            # 按时间倒序呈现给 LLM，让最新进展一目了然
            cands.sort(key=lambda x: (str(x.get("effective_at") or ""), float(x.get("similarity") or 0.0)), reverse=True)
            results.append((card, top_sim, cands))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


def _judge_speculation_card(
    settings: Settings,
    card: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """调用 LLM 对照候选后续事实核验单张预测卡片。"""
    from illa.llm import chat_json

    sys_prompt = load_prompt("verify_speculation", settings.prompts_dir)
    _, now_local_desc = format_local_for_prompt(now_utc_iso(), settings.timezone_name)
    first_eff = _card_min_effective_at(card)
    _, first_eff_desc = format_local_for_prompt(first_eff, settings.timezone_name) if first_eff else ("", "未知")

    cand_lines: list[str] = []
    for c in candidates:
        cand_lines.append(
            f"- claim_id={c['claim_id']} | article_id={c['article_id']} | sim={c['similarity']:.3f} | "
            f"发布时间={c['effective_at']} | 来源={c['source_name']} ({c['publisher_mode']}) | "
            f"一手={c['is_firsthand']} | 标题=《{c['article_title']}》\n"
            f"  说话人={c['speaker']} | 事件时间={c.get('event_time') or '-'} | 内容={c['content']}"
        )
    user_msg = (
        f"当前时间: {now_local_desc}\n\n"
        f"【待核验预测】\n"
        f"- 兜底主体: {card.get('backer') or ''} ({card.get('accountability_type')})\n"
        f"- 性质: {card.get('kind')}\n"
        f"- 首次提出时间: {first_eff_desc}\n"
        f"- 预期时间窗口: {card.get('target_timeframe') or '未明确'}\n"
        f"- 预测内容: {card.get('prediction') or ''}\n"
        f"- 核验标准: {card.get('verification_criteria') or '无'}\n\n"
        f"【后续候选事实（按时间倒序排列）】\n"
        + "\n".join(cand_lines)
    )
    model_override = settings.speculation_verify_model or settings.correlate_model or settings.llm_model
    data, _usage = chat_json(
        settings,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        model=model_override,
        temperature=0.1,
    )
    if not isinstance(data, dict):
        return {"verdict": "open", "confidence": "low", "evidence_claim_id": None, "evidence_article_id": None, "note": ""}

    verdict = str(data.get("verdict") or "open").strip().lower()
    if verdict not in VALID_SPEC_STATUSES:
        verdict = "open"
    confidence = str(data.get("confidence") or "low").strip().lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "low"
    note = _NORM_SPACE_RE.sub(" ", str(data.get("note") or "").strip())[:240]

    # 严格校验证据 ID 必须真实存在于本次候选集合中，拒绝 bool、兼容数字串、拦截 claim_id 幻觉
    cand_by_cid = {int(c["claim_id"]): int(c["article_id"]) for c in candidates}
    cand_aids = {int(c["article_id"]) for c in candidates}
    ev_cid_raw = data.get("evidence_claim_id")
    ev_aid_raw = data.get("evidence_article_id")
    ev_cid: int | None = None
    ev_aid: int | None = None
    has_raw_cid = ev_cid_raw is not None and str(ev_cid_raw).strip() != ""
    if has_raw_cid:
        parsed_cid = _parse_pos_int(ev_cid_raw)
        if parsed_cid is not None and parsed_cid in cand_by_cid:
            ev_cid = parsed_cid
            ev_aid = cand_by_cid[ev_cid]
        # 若模型显式给出了 claim_id 但不在候选集内，属于幻觉，不降级信任 article_id
    else:
        parsed_aid = _parse_pos_int(ev_aid_raw)
        if parsed_aid is not None and parsed_aid in cand_aids:
            ev_aid = parsed_aid

    if verdict in VALID_AUTO_VERDICTS and (confidence != "high" or ev_aid is None):
        verdict = "open"

    return {
        "verdict": verdict,
        "confidence": confidence,
        "evidence_claim_id": ev_cid if verdict in VALID_AUTO_VERDICTS else None,
        "evidence_article_id": ev_aid if verdict in VALID_AUTO_VERDICTS else None,
        "note": note,
    }


def verify_speculations(
    settings: Settings,
    *,
    limit: int | None = None,
    workers: int = 4,
    sim_threshold: float | None = None,
    top_k: int | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """基于本地向量双路粗筛 + LLM 精判自动回检 open 预测（仅自动更新 locked=0，人工随时可覆盖锁定）。"""
    empty_res: dict[str, Any] = {
        "embedded": 0,
        "candidates": 0,
        "checked": 0,
        "updated": 0,
        "verified": 0,
        "refuted": 0,
        "cancelled": 0,
        "failed": 0,
        "previews": [],
    }
    if not settings.facts_db.is_file():
        return empty_res
    if not dry_run and not settings.has_llm:
        return empty_res

    threshold = float(sim_threshold if sim_threshold is not None else settings.speculation_verify_sim_threshold)
    k = max(1, int(top_k if top_k is not None else settings.speculation_verify_top_k))
    max_specs = max(1, int(limit if limit is not None else settings.speculation_verify_max_specs))

    with acquire_lock(settings, "plugins"):
        fcon = open_facts(settings)
        try:
            all_rows = _query_speculations_rows(fcon, status="all", limit=None, unlocked_only=False)
            if not all_rows:
                return empty_res
            # 收集已人工锁定或已定态的同预测签名，防止新转述绕过人工裁定再次被自动定态
            protected_sigs = [
                (
                    str(r.get("accountability_type") or ""),
                    _norm_key_text(str(r.get("backer") or "")),
                    str(r.get("kind") or ""),
                    str(r.get("prediction") or ""),
                    str(r.get("spec_key") or ""),
                )
                for r in all_rows
                if int(r.get("locked") or 0) == 1 or str(r.get("status") or "open") != "open"
            ]
            unlocked_open_rows = [
                r for r in all_rows if int(r.get("locked") or 0) == 0 and str(r.get("status") or "open") == "open"
            ]
            if not unlocked_open_rows:
                return empty_res
            raw_cards = group_speculation_cards(unlocked_open_rows)
            cards: list[dict[str, Any]] = []
            for c in raw_cards:
                c_acc = str(c.get("accountability_type") or "")
                c_bnorm = _norm_key_text(str(c.get("backer") or ""))
                c_kind = str(c.get("kind") or "")
                c_pred = str(c.get("prediction") or "")
                if any(
                    p_acc == c_acc
                    and p_bnorm == c_bnorm
                    and _is_same_prediction(p_pred, c_pred, kind_a=p_kind, kind_b=c_kind)
                    for p_acc, p_bnorm, p_kind, p_pred, _p_key in protected_sigs
                ):
                    continue
                cards.append(c)
            if not cards:
                return empty_res
            embedded = _embed_missing_speculations(settings, fcon, cards)
            recalled = _recall_candidates_for_cards(
                fcon,
                cards,
                model_id=settings.embed_model,
                sim_threshold=threshold,
                top_k=k,
                expected_dim=settings.embed_dim,
                force=force,
            )
        finally:
            fcon.close()

        selected = recalled[:max_specs]
        if dry_run:
            previews = [
                {
                    "primary_id": int(card["primary_id"]),
                    "spec_ids": list(card["spec_ids"]),
                    "backer": card["backer"],
                    "kind": card["kind"],
                    "effective_at": _card_min_effective_at(card),
                    "target_timeframe": card["target_timeframe"],
                    "prediction": card["prediction"],
                    "top_sim": round(top_sim, 4),
                    "candidates": [
                        {
                            "claim_id": c["claim_id"],
                            "article_id": c["article_id"],
                            "similarity": c["similarity"],
                            "effective_at": c["effective_at"],
                            "source_name": c["source_name"],
                            "article_title": c["article_title"],
                            "content": c["content"],
                        }
                        for c in cands
                    ],
                }
                for card, top_sim, cands in selected
            ]
            return {
                **empty_res,
                "embedded": embedded,
                "candidates": len(recalled),
                "previews": previews,
            }

        if not selected:
            return {**empty_res, "embedded": embedded}

        # 事务外并发调用 LLM 精判
        from illa.llm import QuotaExhaustedError

        outcomes: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None, str | None]] = []
        quota_exc: QuotaExhaustedError | None = None
        max_w = max(1, min(workers, len(selected)))
        if max_w == 1:
            for card, _sim, cands in selected:
                try:
                    res = _judge_speculation_card(settings, card, cands)
                    outcomes.append((card, cands, res, None))
                except QuotaExhaustedError as qexc:
                    quota_exc = qexc
                    break
                except Exception as exc:
                    outcomes.append((card, cands, None, str(exc)))
        else:
            ex = ThreadPoolExecutor(max_workers=max_w)
            futs = {ex.submit(_judge_speculation_card, settings, card, cands): (card, cands) for card, _sim, cands in selected}
            aborted = False
            try:
                for fut in as_completed(futs):
                    card, cands = futs[fut]
                    try:
                        outcomes.append((card, cands, fut.result(), None))
                    except QuotaExhaustedError as qexc:
                        quota_exc = qexc
                        for other in futs:
                            other.cancel()
                        aborted = True
                        break
                    except Exception as exc:
                        outcomes.append((card, cands, None, str(exc)))
            finally:
                ex.shutdown(wait=not aborted, cancel_futures=aborted)

        # 短事务落库：先校验存活外键防并发删除崩溃，再写已评缓存与高置信度自动更新（严格保护 locked=0 AND status='open'）
        checked = 0
        updated = 0
        verdict_counts = {"verified": 0, "refuted": 0, "cancelled": 0}
        failed = 0
        previews_out: list[dict[str, Any]] = []
        now_ts = now_utc_iso()

        fcon = open_facts(settings)
        try:
            for card, cands, res, err in outcomes:
                if err is not None or res is None:
                    failed += 1
                    print(f"[plugins:verify][WARN] spec={card.get('spec_ids')} 核验失败: {err or 'empty'}")
                    continue
                checked += 1
                spec_ids = [int(x) for x in card["spec_ids"]]
                cand_aids = sorted({int(c["article_id"]) for c in cands})
                verdict = str(res["verdict"])
                with fcon:
                    s_ph = ",".join("?" for _ in spec_ids)
                    live_sids = {
                        int(r[0])
                        for r in fcon.execute(f"SELECT id FROM claim_speculations WHERE id IN ({s_ph})", spec_ids).fetchall()
                    }
                    if not live_sids:
                        continue
                    live_aids: set[int] = set()
                    if cand_aids:
                        a_ph = ",".join("?" for _ in cand_aids)
                        live_aids = {
                            int(r[0])
                            for r in fcon.execute(
                                f"SELECT article_id FROM ingest_log WHERE article_id IN ({a_ph})", cand_aids
                            ).fetchall()
                        }
                    eval_rows = [
                        (sid, int(c["article_id"]), str(c["content_hash"]), now_ts)
                        for sid in sorted(live_sids)
                        for c in cands
                        if int(c["article_id"]) in live_aids
                    ]
                    if eval_rows:
                        fcon.executemany(
                            """
                            INSERT INTO speculation_evaluated(spec_id, article_id, content_hash, evaluated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(spec_id, article_id) DO UPDATE SET
                                content_hash = excluded.content_hash,
                                evaluated_at = excluded.evaluated_at
                            """,
                            eval_rows,
                        )
                    if verdict in VALID_AUTO_VERDICTS:
                        ev_aid = res["evidence_article_id"]
                        ev_cid = res["evidence_claim_id"]
                        if ev_aid is None or int(ev_aid) not in live_aids:
                            continue
                        if ev_cid is not None:
                            cid_alive = fcon.execute(
                                "SELECT 1 FROM claims WHERE id = ?", (int(ev_cid),)
                            ).fetchone()
                            if not cid_alive:
                                ev_cid = None
                        live_sid_list = sorted(live_sids)
                        l_ph = ",".join("?" for _ in live_sid_list)
                        cur = fcon.execute(
                            f"""
                            UPDATE claim_speculations
                            SET status = ?,
                                verdict_note = ?,
                                verdict_source = 'auto',
                                evidence_article_id = ?,
                                evidence_claim_id = ?,
                                updated_at = ?
                            WHERE id IN ({l_ph}) AND locked = 0 AND status = 'open'
                            """,
                            [
                                verdict,
                                res["note"] or None,
                                int(ev_aid),
                                int(ev_cid) if ev_cid is not None else None,
                                now_ts,
                                *live_sid_list,
                            ],
                        )
                        if cur.rowcount > 0:
                            updated += cur.rowcount
                            verdict_counts[verdict] += 1
                            previews_out.append(
                                {
                                    "spec_ids": live_sid_list,
                                    "backer": card["backer"],
                                    "prediction": card["prediction"],
                                    "verdict": verdict,
                                    "evidence_article_id": int(ev_aid),
                                    "note": res["note"],
                                }
                            )
        finally:
            fcon.close()

        if quota_exc is not None:
            print(f"[plugins:verify][ABORT] 上游配额耗尽，已保留已完成的 {checked} 组并熔断: {quota_exc}")
            raise quota_exc

        return {
            "embedded": embedded,
            "candidates": len(recalled),
            "checked": checked,
            "updated": updated,
            "verified": verdict_counts["verified"],
            "refuted": verdict_counts["refuted"],
            "cancelled": verdict_counts["cancelled"],
            "failed": failed,
            "previews": previews_out,
        }
