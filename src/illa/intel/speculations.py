"""预测 / 承诺 / 爆料追踪（含“实名兜底 vs 媒体代匿名担保”责任链与多源归并）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
import sqlite3
from typing import Any

from illa.config import Settings, now_utc_iso
from illa.db import acquire_lock, open_content, open_facts
from illa.prompts import load_prompt
from illa.rules.intel import SPEC_NEGATION_RE as _NEGATION_RE, SPEC_YEAR_RE as _YEAR_RE
from illa.text_chunk import split_text_chunks

PLUGIN_NAME = "speculations"
VALID_ACCOUNTABILITY_TYPES = {"named", "anonymous_backed"}
VALID_SPEC_KINDS = {"forecast", "commitment", "rumor"}
VALID_SPEC_STATUSES = {"open", "verified", "refuted", "cancelled"}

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
        has_tbl = (
            fcon.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_speculations'").fetchone()
            is not None
        )
        if not has_tbl:
            return []
        sql = """
            SELECT s.*,
                   COALESCE(i.source_id, '') AS source_id,
                   COALESCE(i.source_name, i.source_id, '') AS source_name,
                   COALESCE(i.title, '') AS article_title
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
        if source_id:
            sql += " AND i.source_id = ?"
            params.append(source_id)
        sql += " ORDER BY s.effective_at DESC, s.id DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))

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
    finally:
        fcon.close()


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
                        f"UPDATE claim_speculations SET status = 'open', verdict_note = NULL, locked = 0, updated_at = ? WHERE id IN ({ph})",
                        [now_ts, *clean_ids],
                    )
                else:
                    cur = fcon.execute(
                        f"UPDATE claim_speculations SET status = ?, locked = 1, updated_at = ? WHERE id IN ({ph})",
                        [status, now_ts, *clean_ids],
                    )
            else:
                note_val = note.strip()[:300] or None
                locked_val = 0 if (status == "open" and note_val is None) else 1
                cur = fcon.execute(
                    f"UPDATE claim_speculations SET status = ?, verdict_note = ?, locked = ?, updated_at = ? WHERE id IN ({ph})",
                    [status, note_val, locked_val, now_ts, *clean_ids],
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
