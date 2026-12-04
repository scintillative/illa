"""采集与回拉调度：防重抓墓碑、双时间轴写入、改稿快照留痕、每日心跳、backfill让步与外部推送。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import difflib
import json
import sqlite3
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from illa.config import Settings, local_date_str, now_utc, now_utc_iso, parse_iso_utc, sha256_text, to_utc_iso
from illa.db import acquire_lock, compute_effective_at, open_content
from illa.ingest.adapters import (
    RawFeedItem,
    fetch_json_list,
    fetch_rss,
    fetch_web_list,
    resolve_detail_metadata_and_body,
)
from illa.ingest.clean import fetch_full_text, html_to_text, is_truncated_stub, sanitize_html
from illa.http_safe import safe_http_url
from illa.ingest.sources import sync_sources_if_changed


def _update_fts(con: sqlite3.Connection, article_id: int, title: str, content_text: str) -> None:
    con.execute("DELETE FROM articles_fts WHERE article_id = ?", (article_id,))
    con.execute(
        "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (?, ?, ?, '', '', '')",
        (article_id, title or "", content_text or ""),
    )


def _record_daily_health(
    con: sqlite3.Connection,
    source_id: str,
    stat_date: str,
    *,
    ok_delta: int = 0,
    fail_delta: int = 0,
    new_delta: int = 0,
) -> None:
    con.execute(
        """
        INSERT INTO source_daily_health(source_id, stat_date, ok_cnt, fail_cnt, new_articles)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(source_id, stat_date) DO UPDATE SET
            ok_cnt = ok_cnt + excluded.ok_cnt,
            fail_cnt = fail_cnt + excluded.fail_cnt,
            new_articles = new_articles + excluded.new_articles
        """,
        (source_id, stat_date, ok_delta, fail_delta, new_delta),
    )


def _fetch_items_for_source(source_row: sqlite3.Row) -> list[RawFeedItem]:
    kind = str(source_row["kind"])
    url = str(source_row["url"])
    cfg = json.loads(source_row["config_json"] or "{}")
    if kind == "rss":
        return fetch_rss(url, cfg)
    if kind == "web_list":
        return fetch_web_list(url, cfg)
    if kind == "json_list":
        return fetch_json_list(url, cfg)
    if kind == "external":
        return []
    raise ValueError(f"不支持的信源类型: {kind}")


def _text_edit_distance(old_txt: str, new_txt: str, *, fast_threshold: int | None = None) -> int:
    old_c = "".join(old_txt.split())
    new_c = "".join(new_txt.split())
    if old_c == new_c:
        return 0
    len_diff = abs(len(old_c) - len(new_c))
    if fast_threshold is not None and len_diff > fast_threshold:
        return len_diff
    # 剥离公共前后缀，大幅缩小 SequenceMatcher 比较区间
    lo = 0
    min_len = min(len(old_c), len(new_c))
    while lo < min_len and old_c[lo] == new_c[lo]:
        lo += 1
    hi_old, hi_new = len(old_c), len(new_c)
    while hi_old > lo and hi_new > lo and old_c[hi_old - 1] == new_c[hi_new - 1]:
        hi_old -= 1
        hi_new -= 1
    old_sub = old_c[lo:hi_old]
    new_sub = new_c[lo:hi_new]
    if not old_sub or not new_sub:
        return max(len(old_sub), len(new_sub))
    sm = difflib.SequenceMatcher(None, old_sub, new_sub, autojunk=False)
    changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


def _chunked_in_set(
    con: sqlite3.Connection,
    sql_template: str,
    prefix_params: list[Any],
    values: list[str],
    chunk_size: int = 500,
) -> set[str]:
    out: set[str] = set()
    uniq = list(dict.fromkeys(v for v in values if v))
    for i in range(0, len(uniq), chunk_size):
        chunk = uniq[i : i + chunk_size]
        ph = ",".join("?" for _ in chunk)
        rows = con.execute(sql_template.format(ph=ph), prefix_params + chunk).fetchall()
        out.update(str(r[0]) for r in rows)
    return out


def _get_host_sem(host_sems: dict[str, threading.Semaphore], sem_lock: threading.Lock, url: str) -> threading.Semaphore:
    host = (urlparse(url).hostname or "").lower()
    with sem_lock:
        sem = host_sems.get(host)
        if sem is None:
            sem = threading.Semaphore(2)
            host_sems[host] = sem
        return sem


def collect_source(
    settings: Settings,
    con: sqlite3.Connection,
    source_row: sqlite3.Row | dict[str, Any],
    *,
    ingest_mode: str = "live",
    since_iso: str | None = None,
    until_iso: str | None = None,
    limit: int | None = None,
    yield_flag: Path | None = None,
    prefetched_items: list[RawFeedItem] | None = None,
    prefetch_error: Exception | None = None,
    detail_workers: int = 1,
    host_sems: dict[str, threading.Semaphore] | None = None,
    sem_lock: threading.Lock | None = None,
) -> tuple[int, bool]:
    """返回 (新增篇数, 是否因实时让步提前中断)。"""
    sid = str(source_row["id"])
    cfg = json.loads(source_row["config_json"] or "{}")
    pub_after = source_row["published_after"]
    stat_date = local_date_str(now_utc_iso(), settings.timezone_name)

    if prefetch_error is not None:
        with con:
            _record_daily_health(con, sid, stat_date, fail_delta=1)
        print(f"[fetch][FAIL] {sid}: {prefetch_error}")
        return 0, False

    if prefetched_items is not None:
        raw_items = prefetched_items
    else:
        try:
            raw_items = _fetch_items_for_source(source_row)
        except Exception as exc:
            with con:
                _record_daily_health(con, sid, stat_date, fail_delta=1)
            print(f"[fetch][FAIL] {sid}: {exc}")
            return 0, False

    item_guids = [it.guid for it in raw_items if it.guid]
    item_keys = item_guids + [it.link for it in raw_items if it.link]
    known_guids = _chunked_in_set(
        con, "SELECT guid FROM articles WHERE source_id = ? AND guid IN ({ph})", [sid], item_guids
    )
    ignored_keys = _chunked_in_set(
        con, "SELECT item_key FROM ignored_items WHERE source_id = ? AND item_key IN ({ph})", [sid], item_keys
    )

    pub_after_dt = parse_iso_utc(pub_after) if pub_after else None
    since_dt = parse_iso_utc(since_iso) if since_iso else None
    until_dt = parse_iso_utc(until_iso) if until_iso else None

    candidates: list[RawFeedItem] = []
    pre_tombstones: list[tuple[str, str, str]] = []
    seen_batch_guids: set[str] = set()
    yielded = False
    for item in raw_items:
        if yield_flag is not None and yield_flag.exists():
            print(f"[fetch][YIELD] 检测到实时任务请求，回拉主动让出 ({sid})")
            yielded = True
            break
        if (
            item.guid in known_guids
            or item.guid in seen_batch_guids
            or item.guid in ignored_keys
            or (item.link and item.link in ignored_keys)
        ):
            continue
        if item.published_reliable:
            item_dt = parse_iso_utc(item.published_at)
            if pub_after_dt and item_dt <= pub_after_dt:
                pre_tombstones.append((sid, item.guid, now_utc_iso()))
                continue
            if since_dt and item_dt < since_dt:
                continue
            if until_dt and item_dt > until_dt:
                continue
        seen_batch_guids.add(item.guid)
        candidates.append(item)

    if pre_tombstones:
        with con:
            con.executemany(
                "INSERT OR IGNORE INTO ignored_items(source_id, item_key, reason, created_at) VALUES (?, ?, 'before_published_after', ?)",
                pre_tombstones,
            )

    local_sems = host_sems if host_sems is not None else {}
    local_lock = sem_lock if sem_lock is not None else threading.Lock()
    eff_workers = max(1, min(int(detail_workers or 1), 6, len(candidates) or 1))

    def _fetch_detail(it: RawFeedItem) -> tuple[RawFeedItem, Any, Exception | None]:
        if yield_flag is not None and yield_flag.exists():
            return it, None, None
        sem = _get_host_sem(local_sems, local_lock, it.link or "")
        with sem:
            if yield_flag is not None and yield_flag.exists():
                return it, None, None
            try:
                return it, resolve_detail_metadata_and_body(it, cfg), None
            except Exception as exc:
                return it, None, exc

    inserted = 0
    detail_fails = 0
    post_tombstones: list[tuple[str, str, str]] = []
    rows_to_insert: list[tuple[RawFeedItem, tuple[Any, ...]]] = []

    idx = 0
    while idx < len(candidates) and not yielded:
        if yield_flag is not None and yield_flag.exists():
            print(f"[fetch][YIELD] 检测到实时任务请求，回拉主动让出 ({sid})")
            yielded = True
            break
        if limit is not None and inserted >= limit:
            break
        rem = (limit - inserted) if limit is not None else len(candidates) - idx
        batch_len = min(len(candidates) - idx, 12, max(rem, 1) if limit is not None else 12)
        batch = candidates[idx : idx + batch_len]
        idx += batch_len

        if eff_workers > 1 and len(batch) > 1:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(batch))) as pool:
                resolved_batch = list(pool.map(_fetch_detail, batch))
        else:
            resolved_batch = [_fetch_detail(it) for it in batch]

        for item, res, exc in resolved_batch:
            if yield_flag is not None and yield_flag.exists():
                yielded = True
                break
            if limit is not None and inserted >= limit:
                break
            if exc is not None:
                print(f"[fetch][WARN] 详情解析失败 ({sid} {item.link}): {exc}")
                detail_fails += 1
                continue
            if res is None:
                yielded = True
                break

            c_html, c_txt, c_src, raw_rss, pub_iso, pub_ok = res
            if c_src == "empty" and not c_txt:
                print(f"[fetch][WARN] 跳过空抓取条目（待下轮重试）: {sid} {item.link}")
                continue

            pub_dt = parse_iso_utc(pub_iso)
            if pub_ok and pub_after_dt and pub_dt <= pub_after_dt:
                post_tombstones.append((sid, item.link or item.guid, now_utc_iso()))
                continue
            if since_dt and pub_dt < since_dt:
                continue
            if until_dt and pub_dt > until_dt:
                continue

            now_ts = now_utc_iso()
            first_seen = None if ingest_mode == "backfill" else now_ts
            effective_at = compute_effective_at(pub_iso, first_seen, ingest_mode, str(source_row["cadence_type"]))
            c_hash = sha256_text(c_txt)
            is_read = 1 if (ingest_mode == "backfill" or source_row["last_fetched_at"] is None) else 0
            rows_to_insert.append(
                (
                    item,
                    (
                        sid, item.guid, item.title, item.link, item.author, item.raw_html,
                        c_html, c_txt, c_src, c_hash, raw_rss, ingest_mode,
                        pub_iso, first_seen, effective_at, is_read, now_ts,
                    ),
                )
            )
            inserted += 1
            known_guids.add(item.guid)

    actual_inserted = 0
    with con:
        if post_tombstones:
            con.executemany(
                "INSERT OR IGNORE INTO ignored_items(source_id, item_key, reason, created_at) VALUES (?, ?, 'before_published_after', ?)",
                post_tombstones,
            )
        for item, params in rows_to_insert:
            cur = con.execute(
                """
                INSERT OR IGNORE INTO articles(
                    source_id, guid, title, link, author, raw_content,
                    content_html, content_text, content_source, content_hash,
                    raw_rss_content, ingest_mode, content_state, published_at,
                    first_seen_at, effective_at, is_read, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'full', ?, ?, ?, ?, ?)
                """,
                params,
            )
            if cur.rowcount > 0:
                aid = int(cur.lastrowid or 0)
                _update_fts(con, aid, item.title, params[7])
                actual_inserted += 1
        if detail_fails:
            _record_daily_health(con, sid, stat_date, fail_delta=detail_fails)
        if not yielded:
            now_done = now_utc_iso()
            con.execute("UPDATE sources SET last_fetched_at = ?, updated_at = ? WHERE id = ?", (now_done, now_done, sid))
        _record_daily_health(con, sid, stat_date, ok_delta=1, new_delta=actual_inserted)
    print(f"[fetch] {sid} ({ingest_mode}): +{actual_inserted} 篇")
    return actual_inserted, yielded


def process_pending_refetches(
    con: sqlite3.Connection,
    limit: int = 20,
    *,
    source_id: str | None = None,
    yield_flag: Path | None = None,
    min_diff_chars: int = 1,
) -> int:
    """处理人工标记 needs_refetch=1 的单篇重抓，并在完整重抓正文去空白差异达到门槛（默认 ≥1 字）时保留旧版快照。"""
    if source_id:
        rows = con.execute(
            "SELECT * FROM articles WHERE needs_refetch = 1 AND source_id = ? ORDER BY id DESC LIMIT ?",
            (source_id, limit),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT * FROM articles WHERE needs_refetch = 1 ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    threshold = max(1, int(min_diff_chars))
    done = 0
    for art in rows:
        if yield_flag is not None and yield_flag.exists():
            break
        aid = int(art["id"])
        try:
            full_html = fetch_full_text(str(art["link"]))
        except Exception as exc:
            print(f"[refetch][WARN] article={aid}: {exc}")
            continue
        new_txt = html_to_text(full_html) if full_html else ""
        if not full_html or not new_txt.strip():
            # 瞬时网络/403/429 或空正文时保留 needs_refetch=1，避免人工重抓标记悄然丢失或清空原文
            print(f"[refetch][WARN] article={aid}: 未获取到有效正文，保留 needs_refetch 待下轮重试")
            continue
        new_hash = sha256_text(new_txt)
        old_txt = str(art["content_text"] or "")
        old_hash = str(art["content_hash"] or "")
        old_src = str(art["content_source"] or "")
        now_ts = now_utc_iso()
        # 在写事务外计算编辑距离，避免长文比对占住 SQLite 写锁；
        # 既覆盖 scraped 全文重抓，也覆盖非截断全文 RSS 事后改稿（排除导语末尾单纯续写补全）
        old_c = "".join(old_txt.split())
        new_c = "".join(new_txt.split())
        old_was_full = old_src == "scraped" or (bool(old_c) and not is_truncated_stub(old_txt, old_src))
        is_pure_append_completion = old_src != "scraped" and bool(old_c) and new_c.startswith(old_c)
        should_snapshot = (
            old_was_full
            and not is_pure_append_completion
            and old_hash != new_hash
            and _text_edit_distance(old_txt, new_txt, fast_threshold=threshold) >= threshold
        )

        with con:
            if should_snapshot:
                con.execute(
                    "INSERT INTO article_revisions(article_id, old_hash, old_text, recorded_at) VALUES (?, ?, ?, ?)",
                    (aid, old_hash, old_txt, now_ts),
                )
            con.execute(
                """
                UPDATE articles
                SET content_html = ?, content_text = ?, content_source = 'scraped',
                    content_hash = ?, content_state = 'full', needs_refetch = 0,
                    content_updated_at = ?, translated_html = NULL,
                    summary_human = NULL, summary_ai = NULL,
                    translate_status = 'pending', translate_attempts = 0, translate_error = NULL
                WHERE id = ?
                """,
                (full_html, new_txt, new_hash, now_ts, aid),
            )
            _update_fts(con, aid, str(art["title"]), new_txt)
        done += 1
    return done


def _unlink_if_token(path: Path, token: str | None = None) -> None:
    try:
        if token is not None and path.is_file():
            if path.read_text(encoding="utf-8").strip() != token:
                return
        path.unlink(missing_ok=True)
    except OSError:
        pass


@contextlib.contextmanager
def _entered_lock_cm(cm: Any, cleanup_flag: Path | None = None):
    try:
        yield
    finally:
        try:
            if cleanup_flag is not None:
                cleanup_flag.unlink(missing_ok=True)
        finally:
            cm.__exit__(None, None, None)


def _acquire_fetch_with_yield(settings: Settings, *, is_backfill: bool):
    """live 任务遇锁时发 yield 信号请 backfill 礼貌让出（最多等 5 秒），并在异常/退出时必清理。"""
    settings.locks_dir.mkdir(parents=True, exist_ok=True)
    yield_flag = settings.locks_dir / "fetch.yield"
    if is_backfill:
        cm = acquire_lock(settings, "fetch")
        cm.__enter__()
        try:
            # 拿到锁后清除之前可能残留的陈旧 yield 旗标；只响应跑起来之后新出现的 live 信号
            yield_flag.unlink(missing_ok=True)
        except Exception:
            cm.__exit__(None, None, None)
            raise
        return _entered_lock_cm(cm, cleanup_flag=yield_flag), yield_flag

    # live 任务：先尝试直接拿锁，拿不到则立起带唯一 token 的 yield 信号等待短暂让步
    try:
        cm = acquire_lock(settings, "fetch")
        cm.__enter__()
        try:
            yield_flag.unlink(missing_ok=True)
        except Exception:
            cm.__exit__(None, None, None)
            raise
        return _entered_lock_cm(cm), None
    except RuntimeError:
        token = f"{now_utc_iso()}:{uuid.uuid4().hex}"
        yield_flag.write_text(token, encoding="utf-8")
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                time.sleep(0.25)
                try:
                    cm = acquire_lock(settings, "fetch")
                    cm.__enter__()
                    return _entered_lock_cm(cm), None
                except RuntimeError:
                    continue
            raise RuntimeError("环节 'fetch' 正在运行中（实时抢占等待超时）")
        finally:
            _unlink_if_token(yield_flag, token)


def run_fetch(
    settings: Settings,
    *,
    source_id: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    days: int | None = None,
    limit: int | None = None,
    workers: int = 4,
) -> int:
    is_backfill = bool(from_date or to_date or days is not None)
    ingest_mode = "backfill" if is_backfill else "live"
    since_iso: str | None = to_utc_iso(from_date) if from_date else None
    until_iso: str | None = to_utc_iso(f"{to_date}T23:59:59Z") if (to_date and len(to_date) == 10) else (to_utc_iso(to_date) if to_date else None)
    if days is not None and not since_iso:
        since_iso = (now_utc() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    lock_cm, yield_flag = _acquire_fetch_with_yield(settings, is_backfill=is_backfill)
    with lock_cm:
        con = open_content(settings)
        try:
            sync_sources_if_changed(settings, con)
            if not is_backfill:
                process_pending_refetches(
                    con,
                    source_id=source_id,
                    yield_flag=yield_flag,
                    min_diff_chars=settings.revision_min_diff_chars,
                )
            if source_id:
                rows = [dict(r) for r in con.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchall()]
            else:
                rows = [dict(r) for r in con.execute("SELECT * FROM sources WHERE status = 'active' ORDER BY id").fetchall()]

            # 多源按窗口并发拉取列表页，既掩盖慢源长尾又能在 backfill 让步/小 limit 时快速响应
            eff_src_workers = max(1, min(int(workers or 1), 8, len(rows) or 1))
            host_sems: dict[str, threading.Semaphore] = {}
            sem_lock = threading.Lock()
            total = 0

            def _prefetch_one(src: dict[str, Any]) -> tuple[str, list[RawFeedItem] | None, Exception | None, bool]:
                sid = str(src["id"])
                if yield_flag is not None and yield_flag.exists():
                    return sid, None, None, True
                try:
                    return sid, _fetch_items_for_source(src), None, False
                except Exception as exc:
                    return sid, None, exc, False

            win_size = eff_src_workers if (is_backfill or limit is not None) else len(rows)
            win_size = max(1, win_size)
            stop_all = False
            for w_start in range(0, len(rows), win_size):
                if stop_all or (yield_flag is not None and yield_flag.exists()):
                    break
                if limit is not None and total >= limit:
                    break
                window = rows[w_start : w_start + win_size]
                prefetched: dict[str, tuple[list[RawFeedItem] | None, Exception | None, bool]] = {}
                if eff_src_workers > 1 and len(window) > 1:
                    with ThreadPoolExecutor(max_workers=min(eff_src_workers, len(window))) as pool:
                        for sid, items, exc, pf_yielded in pool.map(_prefetch_one, window):
                            prefetched[sid] = (items, exc, pf_yielded)
                for r in window:
                    if yield_flag is not None and yield_flag.exists():
                        stop_all = True
                        break
                    rem = None if limit is None else max(limit - total, 0)
                    if rem == 0:
                        stop_all = True
                        break
                    pf_items, pf_exc, pf_yielded = prefetched.get(str(r["id"]), (None, None, False))
                    if pf_yielded:
                        stop_all = True
                        break
                    n, yielded = collect_source(
                        settings, con, r,
                        ingest_mode=ingest_mode, since_iso=since_iso, until_iso=until_iso,
                        limit=rem, yield_flag=yield_flag,
                        prefetched_items=pf_items, prefetch_error=pf_exc,
                        detail_workers=eff_src_workers, host_sems=host_sems, sem_lock=sem_lock,
                    )
                    total += n
                    if yielded:
                        stop_all = True
                        break
            return total
        finally:
            con.close()


def ingest_external_items(
    settings: Settings,
    source_id: str,
    items: list[dict[str, Any]],
    *,
    backfill: bool = False,
) -> int:
    """供外部脚本直接灌入标准化条目（external 信源，强制清洗 HTML 防 XSS）。"""
    ingest_mode = "backfill" if backfill else "live"
    lock_cm, yield_flag = _acquire_fetch_with_yield(settings, is_backfill=backfill)
    with lock_cm:
        con = open_content(settings)
        try:
            sync_sources_if_changed(settings, con)
            src = con.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
            if not src:
                now_ts = now_utc_iso()
                with con:
                    con.execute(
                        "INSERT INTO sources(id, name, kind, url, status, created_at, updated_at) VALUES (?, ?, 'external', '', 'active', ?, ?)",
                        (source_id, source_id, now_ts, now_ts),
                    )
                src = con.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
            assert src is not None
            ext_keys: list[str] = []
            for row in items:
                l_val = safe_http_url(str(row.get("url") or row.get("link") or "").strip()) or ""
                g_val = str(row.get("guid") or l_val).strip()
                if g_val:
                    ext_keys.append(g_val)
                if l_val:
                    ext_keys.append(l_val)
            ignored_keys = _chunked_in_set(
                con, "SELECT item_key FROM ignored_items WHERE source_id = ? AND item_key IN ({ph})", [source_id], ext_keys
            )
            inserted = 0
            with con:
                for row in items:
                    if yield_flag is not None and yield_flag.exists():
                        break
                    title = str(row.get("title") or "").strip()
                    link = safe_http_url(str(row.get("url") or row.get("link") or "").strip()) or ""
                    if not title or not link:
                        continue
                    guid = str(row.get("guid") or link).strip()
                    if guid in ignored_keys or link in ignored_keys:
                        continue
                    try:
                        pub_iso = to_utc_iso(row.get("published_at") or now_utc_iso())
                    except Exception:
                        pub_iso = now_utc_iso()
                    body_html = sanitize_html(str(row.get("content_html") or ""), base_url=link)
                    body_text = str(row.get("content_text") or html_to_text(body_html))
                    if not body_text.strip():
                        continue
                    now_ts = now_utc_iso()
                    first_seen = None if backfill else now_ts
                    eff = compute_effective_at(pub_iso, first_seen, ingest_mode, str(src["cadence_type"]))
                    cur = con.execute(
                        """
                        INSERT OR IGNORE INTO articles(
                            source_id, guid, title, link, author, content_html, content_text,
                            content_source, content_hash, ingest_mode, content_state,
                            published_at, first_seen_at, effective_at, is_read, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'external', ?, ?, 'full', ?, ?, ?, ?, ?)
                        """,
                        (
                            source_id, guid, title, link, str(row.get("author") or ""),
                            body_html, body_text, sha256_text(body_text), ingest_mode,
                            pub_iso, first_seen, eff, 1 if backfill else 0, now_ts,
                        ),
                    )
                    if cur.rowcount > 0:
                        _update_fts(con, int(cur.lastrowid or 0), title, body_text)
                        inserted += 1
            return inserted
        finally:
            con.close()
