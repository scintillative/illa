"""L2b：人类/AI 双速览 + 样式标签 unwrap + ⟦n⟧ 占位符结构保留全文翻译。"""

from __future__ import annotations

import html
import json
import re
from typing import Any

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from illa.config import Settings
from illa.db import acquire_lock, open_content
from illa.ingest.clean import html_to_text, looks_chinese, sanitize_html
from illa.llm import LLMError, QuotaExhaustedError, chat_json
from illa.prompts import load_prompt
from illa.rules.intel import URL_RE
from illa.text_chunk import split_text_chunks

MIN_SUMMARY_TEXT_CHARS = 80
SUMMARY_MAX_CHARS = 30000
MAX_BATCH_CHARS = 25000

MARK_RE = re.compile(r"⟦(\d+)⟧")
SKIP_TAGS = {"pre", "code", "script", "style"}
STYLE_TAGS = {"strong", "em", "b", "i", "u", "span", "mark", "small", "font"}
VOID_TAGS = {"img", "br", "hr", "source", "input", "embed", "wbr"}
NESTED_BLOCK_TAGS = {
    "p", "div", "ul", "ol", "li", "dl", "dt", "dd", "table", "thead", "tbody", "tr", "td", "th",
    "blockquote", "figure", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6",
    "pre", "section", "article", "aside", "header", "footer",
}
STRUCTURAL_CONTAINERS = {"table", "thead", "tbody", "tr", "ul", "ol", "dl"}

_FOREIGN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\uAC00-\uD7AF]")


def _coerce_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(x).strip() for x in value if str(x).strip())
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value or "").strip()


def _call_summarize_dual_once(settings: Settings, system_prompt: str, user_msg: str) -> tuple[str, str]:
    data, _ = chat_json(
        settings,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        model=settings.translate_model,
        temperature=0.2,
        reasoning_effort=settings.translate_reasoning,
    )
    s_human = _coerce_text(data.get("summary_human"))
    s_ai = _coerce_text(data.get("summary_ai"))
    if not s_human or not s_ai:
        raise ValueError("双速览输出存在空字段")
    return s_human, s_ai


def summarize_dual(settings: Settings, title: str, plain_text: str, *, compact: bool = False) -> tuple[str, str]:
    """生成人类/AI 双速览；超过上限的超长文自动走分段摘要再汇总，不再硬截断丢后半段。"""
    del compact  # 保留签名兼容，不再因重试次数盲目砍字
    text = (plain_text or "").strip()
    sys_prompt = load_prompt("summarize_dual", settings.prompts_dir)
    max_chars = max(1000, int(getattr(settings, "summary_max_chars", SUMMARY_MAX_CHARS)))
    if len(text) <= max_chars:
        return _call_summarize_dual_once(settings, sys_prompt, f"标题：{title}\n正文：\n{text}")

    chunk_chars = max(1000, int(getattr(settings, "summary_chunk_chars", 24000)))
    chunks = split_text_chunks(text, max_chars=chunk_chars, overlap_chars=400)
    if len(chunks) <= 1:
        return _call_summarize_dual_once(settings, sys_prompt, f"标题：{title}\n正文：\n{text}")

    part_summaries: list[tuple[str, str]] = []
    total = len(chunks)
    for idx, ch in enumerate(chunks, 1):
        part_msg = f"标题：{title}（第 {idx}/{total} 段）\n正文片段：\n{ch}"
        part_summaries.append(_call_summarize_dual_once(settings, sys_prompt, part_msg))

    merge_prompt = load_prompt("summarize_dual_merge", settings.prompts_dir)
    merge_lines = [f"标题：{title}", f"共 {total} 段分段速览："]
    for idx, (sh, sa) in enumerate(part_summaries, 1):
        merge_lines.append(f"\n--- 第 {idx}/{total} 段 ---\nsummary_human: {sh}\nsummary_ai:\n{sa}")
    return _call_summarize_dual_once(settings, merge_prompt, "\n".join(merge_lines))


def _is_translatable(el: Tag) -> bool:
    if el.name in SKIP_TAGS:
        return False
    if any(getattr(p, "name", None) in SKIP_TAGS for p in el.parents):
        return False
    return not any(isinstance(c, Tag) and c.name in NESTED_BLOCK_TAGS for c in el.children)


def _wrap_orphan_inline_runs(soup: BeautifulSoup) -> None:
    containers: list[Tag] = [soup]
    for tag in soup.find_all(True):
        if tag.name in NESTED_BLOCK_TAGS and tag.name not in SKIP_TAGS and tag.name not in STRUCTURAL_CONTAINERS:
            containers.append(tag)
    for container in containers:
        children = list(container.children)
        has_block_child = any(isinstance(c, Tag) and c.name in NESTED_BLOCK_TAGS for c in children)
        if not has_block_child and container is not soup:
            continue
        run: list[Any] = []

        def flush_run() -> None:
            if not run:
                return
            has_text = any(
                (isinstance(x, NavigableString) and not isinstance(x, Comment) and bool(str(x).strip()))
                or (isinstance(x, Tag) and x.name not in VOID_TAGS and bool(x.get_text(strip=True)))
                for x in run
            )
            if has_text:
                p = soup.new_tag("p")
                run[0].insert_before(p)
                for node in run:
                    p.append(node.extract())
            run.clear()

        for child in children:
            if isinstance(child, Tag) and child.name in NESTED_BLOCK_TAGS:
                flush_run()
            else:
                run.append(child)
        flush_run()


def _open_tag(tag: Tag) -> str:
    parts = []
    for key, value in tag.attrs.items():
        if isinstance(value, (list, tuple)):
            value = " ".join(str(v) for v in value)
        parts.append(f' {key}="{html.escape(str(value), quote=True)}"')
    return f"<{tag.name}{''.join(parts)}>"


_ESC_OPEN = "\uE000"
_ESC_CLOSE = "\uE001"


def _to_prompt_form(el: Tag) -> tuple[str, list[str], list[tuple[str, str, int]]]:
    """返回 (带 ⟦n⟧ 占位符文本, 原始标签列表, 占位符元信息[(kind, tag_name, pair_id), ...])。"""
    chunks: list[str] = []
    tags: list[str] = []
    meta: list[tuple[str, str, int]] = []
    pair_seq = 0

    def place(markup: str, kind: str, name: str, pair_id: int) -> None:
        tags.append(markup)
        meta.append((kind, name, pair_id))
        chunks.append(f"⟦{len(tags) - 1}⟧")

    def walk(node: Tag) -> None:
        nonlocal pair_seq
        for child in list(node.children):
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                raw_s = str(child).replace("⟦", _ESC_OPEN).replace("⟧", _ESC_CLOSE)
                chunks.append(raw_s)
            elif isinstance(child, Tag):
                if child.name in SKIP_TAGS or child.name in VOID_TAGS:
                    place(str(child), "void", child.name, 0)
                    continue
                pair_seq += 1
                pid = pair_seq
                place(_open_tag(child), "open", child.name, pid)
                walk(child)
                place(f"</{child.name}>", "close", child.name, pid)

    walk(el)
    return "".join(chunks), tags, meta


def _restore(text: str, tags: list[str]) -> str:
    # 先对 LLM 译文做 HTML 转义，再将受信任的原始占位符标签还原，防提示词注入标签与尖括号内容丢失
    escaped = html.escape(text, quote=False)

    def repl(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return tags[idx] if 0 <= idx < len(tags) else ""

    restored = MARK_RE.sub(repl, escaped).replace(_ESC_OPEN, "⟦").replace(_ESC_CLOSE, "⟧")
    return sanitize_html(restored)


def _validate_placeholder_nesting(mark_ids: list[str], meta: list[tuple[str, str, int]]) -> bool:
    stack: list[tuple[str, int]] = []
    for mid in mark_ids:
        idx = int(mid)
        if not (0 <= idx < len(meta)):
            return False
        kind, name, pid = meta[idx]
        if kind == "open":
            if name == "a" and any(n == "a" for n, _ in stack):
                return False
            stack.append((name, pid))
        elif kind == "close":
            if not stack or stack[-1] != (name, pid):
                return False
            stack.pop()
    return not stack


def _translate_batch(settings: Settings, items: list[dict[str, Any]]) -> list[str]:
    body = "\n\n".join(f"[{i + 1}] {it['text']}" for i, it in enumerate(items))
    data, _ = chat_json(
        settings,
        [
            {"role": "system", "content": load_prompt("translate_html", settings.prompts_dir)},
            {"role": "user", "content": body},
        ],
        model=settings.translate_model,
        temperature=0.2,
        reasoning_effort=settings.translate_reasoning,
    )
    out = data.get("translations")
    if not isinstance(out, list) or len(out) != len(items):
        raise ValueError("翻译段数不匹配")
    for it, text in zip(items, out):
        if not isinstance(text, str):
            raise ValueError("翻译返回非字符串段落")
        s_txt = text
        src_marks = MARK_RE.findall(it["text"])
        out_marks = MARK_RE.findall(s_txt)
        if sorted(src_marks) != sorted(out_marks):
            raise ValueError("翻译破坏了 ⟦n⟧ 占位符")
        if it.get("meta") and not _validate_placeholder_nesting(out_marks, it["meta"]):
            raise ValueError("翻译破坏了成对标签嵌套顺序")
        stripped = MARK_RE.sub("", s_txt)
        if "⟦" in stripped or "⟧" in stripped:
            raise ValueError("翻译残留非法占位符符号")
        if not stripped.strip():
            raise ValueError("翻译返回空白段落")
    return [str(x) for x in out]


def _is_non_retryable_llm_error(exc: LLMError) -> bool:
    if isinstance(exc, QuotaExhaustedError):
        return True
    msg = str(exc)
    return any(tok in msg for tok in ("未配置 ILLA_LLM_API_KEY", "HTTP 401", "HTTP 403"))


def _translate_with_fallback(settings: Settings, items: list[dict[str, Any]]) -> list[str | None]:
    try:
        return list(_translate_batch(settings, items))
    except (ValueError, LLMError) as exc:
        if isinstance(exc, LLMError) and _is_non_retryable_llm_error(exc):
            raise
        if len(items) == 1:
            return [None]
        mid = len(items) // 2
        return _translate_with_fallback(settings, items[:mid]) + _translate_with_fallback(settings, items[mid:])


def translate_html(settings: Settings, html_str: str) -> tuple[str | None, int]:
    """返回 (翻译后 HTML, 失败未翻译段数)。"""
    if not (html_str or "").strip():
        return None, 0
    soup = BeautifulSoup(html_str, "html.parser")
    for tag in list(soup.find_all(STYLE_TAGS)):
        if any(getattr(p, "name", None) in SKIP_TAGS for p in tag.parents):
            continue
        tag.unwrap()
    _wrap_orphan_inline_runs(soup)

    items: list[dict[str, Any]] = []
    seen_els: set[int] = set()
    for node in soup.find_all(string=True):
        if isinstance(node, Comment):
            continue
        if not str(node).strip():
            continue
        if any(getattr(p, "name", None) in SKIP_TAGS for p in node.parents):
            continue
        el = None
        for p in node.parents:
            if isinstance(p, Tag) and p.name in NESTED_BLOCK_TAGS:
                el = p
                break
        if el is None:
            el = node.parent
        if el is None or id(el) in seen_els:
            continue
        if not _is_translatable(el):
            continue
        text, tags, meta = _to_prompt_form(el)
        visible_text = MARK_RE.sub("", text).strip()
        non_url_text = URL_RE.sub("", visible_text).strip()
        if not non_url_text or not _FOREIGN_LETTER_RE.search(non_url_text):
            continue
        seen_els.add(id(el))
        items.append({"el": el, "text": text, "tags": tags, "meta": meta})
    if not items:
        return None, 0

    translated_blocks = 0
    failed_blocks = 0
    batch: list[dict[str, Any]] = []
    size = 0
    batches: list[list[dict[str, Any]]] = []
    for it in items:
        length = len(it["text"])
        if batch and size + length > MAX_BATCH_CHARS:
            batches.append(batch)
            batch, size = [], 0
        batch.append(it)
        size += length
    if batch:
        batches.append(batch)

    for b in batches:
        for item, text in zip(b, _translate_with_fallback(settings, b)):
            if not text or not text.strip():
                failed_blocks += 1
                continue
            el: Tag = item["el"]
            frag = BeautifulSoup(_restore(text, item["tags"]), "html.parser")
            el.clear()
            for child in list(frag.children):
                el.append(child.extract())
            translated_blocks += 1
        if failed_blocks > 0:
            # 存在残缺块时外层必将整篇判为失败，提前短路避免浪费后续批次 LLM Token
            break

    if not translated_blocks:
        return None, failed_blocks
    return str(soup), failed_blocks


def _process_one_article(
    settings: Settings,
    art: dict[str, Any],
    plain: str,
    *,
    parallel_inner: bool = False,
) -> tuple[str, str, str | None, str]:
    """纯计算/网络：生成双速览与外文译文（仅单篇模式在内部并行，避免外层线程池嵌套倍增并发）。"""
    from concurrent.futures import ThreadPoolExecutor

    title = str(art["title"])
    need_trans = not looks_chinese(f"{title} {plain[:400]}")
    if need_trans:
        raw_html = str(art["content_html"] or "")
        if not raw_html.strip():
            raise RuntimeError("外文文章缺少 content_html，跳过误标 succeeded")
        if parallel_inner:
            sub_pool = ThreadPoolExecutor(max_workers=2)
            f_sum = sub_pool.submit(summarize_dual, settings, title, plain)
            f_tr = sub_pool.submit(translate_html, settings, raw_html)
            try:
                s_human, s_ai = f_sum.result()
                trans_html, failed_cnt = f_tr.result()
            except Exception:
                f_sum.cancel()
                f_tr.cancel()
                sub_pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                sub_pool.shutdown(wait=True)
            if failed_cnt > 0:
                raise RuntimeError(f"外文全文翻译失败或残缺 (failed_blocks={failed_cnt})")
            trans_text = html_to_text(trans_html) if trans_html else ""
            return s_human, s_ai, trans_html, trans_text
        trans_html, failed_cnt = translate_html(settings, raw_html)
        if failed_cnt > 0:
            raise RuntimeError(f"外文全文翻译失败或残缺 (failed_blocks={failed_cnt})")
        trans_text = html_to_text(trans_html) if trans_html else ""
        # 串行路径直接复用紧凑中文译文生成双速览，立省 50%+ 英文长文 Token 与分段合并轮次
        summary_source = trans_text if len(trans_text) >= MIN_SUMMARY_TEXT_CHARS else plain
        s_human, s_ai = summarize_dual(settings, title, summary_source)
        return s_human, s_ai, trans_html, trans_text
    s_human, s_ai = summarize_dual(settings, title, plain)
    return s_human, s_ai, None, ""


def run_translate(
    settings: Settings,
    *,
    limit: int = 20,
    article_ids: list[int] | None = None,
    workers: int = 1,
) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with acquire_lock(settings, "translate"):
        con = open_content(settings)
        try:
            if article_ids:
                ph = ",".join("?" for _ in article_ids)
                rows = [
                    dict(r)
                    for r in con.execute(
                        f"SELECT * FROM articles WHERE content_state = 'full' AND id IN ({ph})",
                        article_ids,
                    ).fetchall()
                ]
            else:
                rows = [
                    dict(r)
                    for r in con.execute(
                        """
                        SELECT * FROM articles
                        WHERE content_state = 'full'
                          AND translate_status IN ('pending', 'failed')
                          AND translate_attempts < 3
                        ORDER BY id DESC LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                ]

            work_items: list[tuple[dict[str, Any], str]] = []
            skip_ids: list[int] = []
            for art in rows:
                aid = int(art["id"])
                plain = (art["content_text"] or "").strip() or html_to_text(art["content_html"] or "")
                if len(plain) < MIN_SUMMARY_TEXT_CHARS:
                    skip_ids.append(aid)
                else:
                    work_items.append((art, plain))
            if skip_ids:
                with con:
                    con.executemany("UPDATE articles SET translate_status='skipped' WHERE id=?", [(i,) for i in skip_ids])

            if not work_items:
                return 0

            def _commit_ok(art: dict[str, Any], plain: str, s_human: str, s_ai: str, trans_html: str | None, trans_text: str) -> None:
                aid = int(art["id"])
                exp_hash = str(art.get("content_hash") or "")
                with con:
                    cur = con.execute(
                        """
                        UPDATE articles
                        SET summary_human=?, summary_ai=?, translated_html=?,
                            translate_status='succeeded', translate_error=NULL
                        WHERE id=? AND content_hash=? AND content_state='full'
                        """,
                        (s_human, s_ai, trans_html, aid, exp_hash),
                    )
                    if cur.rowcount == 0:
                        print(f"[translate][CAS-SKIP] article={aid} 正文已被重抓或瘦身覆盖")
                        return
                    con.execute("DELETE FROM articles_fts WHERE article_id=?", (aid,))
                    con.execute(
                        "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (?, ?, ?, ?, ?, ?)",
                        (aid, str(art["title"]), plain, trans_text, s_human, s_ai),
                    )
                print(f"[translate][OK] article={aid}")

            def _commit_fail(art: dict[str, Any], exc: Exception) -> None:
                aid = int(art["id"])
                exp_hash = str(art.get("content_hash") or "")
                with con:
                    con.execute(
                        "UPDATE articles SET translate_status='failed', translate_attempts=translate_attempts+1, translate_error=? WHERE id=? AND content_hash=?",
                        (str(exc)[:400], aid, exp_hash),
                    )
                print(f"[translate][FAIL] article={aid}: {exc}")

            done = 0
            quota_exc: QuotaExhaustedError | None = None
            eff_workers = max(1, min(int(workers or 1), len(work_items)))
            if eff_workers == 1:
                for art, plain in work_items:
                    try:
                        s_human, s_ai, trans_html, trans_text = _process_one_article(
                            settings, art, plain, parallel_inner=(len(work_items) == 1)
                        )
                        _commit_ok(art, plain, s_human, s_ai, trans_html, trans_text)
                        done += 1
                    except QuotaExhaustedError as qexc:
                        print(f"[translate][ABORT] 上游配额耗尽，中止本轮翻译: {qexc}")
                        quota_exc = qexc
                        break
                    except Exception as exc:
                        _commit_fail(art, exc)
                        if isinstance(exc, LLMError) and _is_non_retryable_llm_error(exc):
                            break
            else:
                pool = ThreadPoolExecutor(max_workers=eff_workers)
                futs = {
                    pool.submit(_process_one_article, settings, art, plain, parallel_inner=False): (art, plain)
                    for art, plain in work_items
                }
                abort_non_retryable = False
                try:
                    for fut in as_completed(futs):
                        art, plain = futs[fut]
                        try:
                            s_human, s_ai, trans_html, trans_text = fut.result()
                            _commit_ok(art, plain, s_human, s_ai, trans_html, trans_text)
                            done += 1
                        except QuotaExhaustedError as qexc:
                            print(f"[translate][ABORT] 上游配额耗尽，中止本轮翻译: {qexc}")
                            quota_exc = qexc
                            for other in futs:
                                other.cancel()
                            abort_non_retryable = True
                            break
                        except Exception as exc:
                            _commit_fail(art, exc)
                            if isinstance(exc, LLMError) and _is_non_retryable_llm_error(exc):
                                for other in futs:
                                    other.cancel()
                                abort_non_retryable = True
                                break
                finally:
                    pool.shutdown(wait=not abort_non_retryable, cancel_futures=abort_non_retryable)
            if quota_exc is not None:
                raise quota_exc
            return done
        finally:
            con.close()
