"""四类信源适配器：rss / web_list / json_list / external。"""

from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import feedparser
from bs4 import BeautifulSoup

from illa.config import now_utc_iso, to_utc_iso
from illa.http_safe import safe_http_get, safe_http_url
from illa.ingest.clean import (
    FALLBACK_USER_AGENT,
    USER_AGENT,
    _should_accept_scraped,
    decode_html,
    extract_main_html,
    fetch_page_html,
    html_to_text,
    resolve_article_content,
    sanitize_html,
)


@dataclass
class RawFeedItem:
    guid: str
    title: str
    link: str
    published_at: str
    published_reliable: bool
    raw_html: str
    author: str = ""
    summary_is_body: bool = False


def _parse_datetime_str(raw: str | None, default_offset: str = "+08:00") -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    if s.isdigit():
        if len(s) == 8:
            try:
                dt = datetime.strptime(s, "%Y%m%d").replace(tzinfo=datetime.fromisoformat(f"2000-01-01T00:00:00{default_offset}").tzinfo)
                return to_utc_iso(dt)
            except ValueError:
                return None
        if len(s) not in (9, 10, 12, 13):
            return None
        ts = int(s)
        if len(s) >= 12:
            ts //= 1000
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OSError, OverflowError):
            return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        s = f"{s}T00:00:00{default_offset}"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = datetime.fromisoformat(f"{s}{default_offset}")
        return to_utc_iso(dt)
    except Exception:
        pass
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            tz_info = datetime.fromisoformat(f"2000-01-01T00:00:00{default_offset}").tzinfo
            dt = dt.replace(tzinfo=tz_info)
        return to_utc_iso(dt)
    except Exception:
        return None


def _safe_get_with_fallback(url: str, *, max_bytes: int) -> tuple[str, int, dict[str, str], bytes]:
    for ua in (USER_AGENT, FALLBACK_USER_AGENT):
        final_url, status, resp_headers, raw = safe_http_get(
            url, headers={"User-Agent": ua}, timeout=30.0, max_bytes=max_bytes
        )
        if status == 403 and ua != FALLBACK_USER_AGENT:
            continue
        return final_url, status, resp_headers, raw
    return url, 403, {}, b""


def fetch_rss(url: str, config: dict[str, Any]) -> list[RawFeedItem]:
    final_url, status, resp_headers, raw = _safe_get_with_fallback(url, max_bytes=15 * 1024 * 1024)
    if status >= 400:
        raise RuntimeError(f"HTTP {status} fetching RSS {url}")
    headers = dict(resp_headers)
    headers["content-location"] = final_url
    parsed = feedparser.parse(raw, response_headers=headers)

    allow_cats = {c.lower() for c in (config.get("allowCategories") or [])}
    deny_cats = {c.lower() for c in (config.get("denyCategories") or [])}
    summary_is_body = bool(config.get("summaryIsBody", False))
    items: list[RawFeedItem] = []

    for entry in parsed.entries:
        raw_link = str(entry.get("link") or "").strip()
        link = safe_http_url(urljoin(final_url, raw_link)) or "" if raw_link else ""
        guid = str(entry.get("id") or link or raw_link).strip()
        if not guid:
            continue
        tags = {str(t.get("term") or "").lower() for t in (entry.get("tags") or []) if t.get("term")}
        if allow_cats and not (tags & allow_cats):
            continue
        if deny_cats and (tags & deny_cats):
            continue
        pub_raw = None
        for key in ("published_parsed", "updated_parsed"):
            t = entry.get(key)
            if t:
                try:
                    pub_raw = datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    break
                except (ValueError, OSError, OverflowError, TypeError):
                    continue
        if entry.get("content"):
            body_html = entry["content"][0].get("value", "")
        else:
            body_html = entry.get("summary", "")
        items.append(
            RawFeedItem(
                guid=guid,
                title=str(entry.get("title") or "(无标题)").strip(),
                link=link,
                published_at=pub_raw or now_utc_iso(),
                published_reliable=bool(pub_raw),
                raw_html=str(body_html or ""),
                author=str(entry.get("author") or "").strip(),
                summary_is_body=summary_is_body,
            )
        )
    return items


def fetch_web_list(url: str, config: dict[str, Any]) -> list[RawFeedItem]:
    final_url, status, resp_headers, raw = _safe_get_with_fallback(url, max_bytes=10 * 1024 * 1024)
    if status >= 400:
        raise RuntimeError(f"HTTP {status} fetching web_list {url}")
    html_text = decode_html(raw, resp_headers)
    soup = BeautifulSoup(html_text, "html.parser")

    item_sel = str(config.get("itemSelector") or "").strip()
    if not item_sel:
        raise ValueError("web_list 缺少 config.itemSelector")
    link_sel = str(config.get("linkSelector") or "a").strip()
    title_sel = str(config.get("titleSelector") or link_sel).strip()
    pub_sel = str(config.get("publishedAtSelector") or "").strip()
    offset = str(config.get("publishedAtUtcOffset") or "+08:00")
    base_url = str(config.get("baseUrl") or final_url)
    allow_prefixes = tuple(config.get("allowUrlPrefixes") or [])
    deny_prefixes = tuple(config.get("denyUrlPrefixes") or [])

    items: list[RawFeedItem] = []
    seen_links: set[str] = set()
    for node in soup.select(item_sel):
        l_el = node.select_one(link_sel) or (node if node.name == "a" else None)
        if not l_el or not l_el.get("href"):
            continue
        link = safe_http_url(urljoin(base_url, str(l_el["href"]).strip()))
        if not link or link in seen_links:
            continue
        if allow_prefixes and not any(_url_matches_prefix(link, p) for p in allow_prefixes):
            continue
        if deny_prefixes and any(_url_matches_prefix(link, p) for p in deny_prefixes):
            continue
        seen_links.add(link)

        t_el = node.select_one(title_sel) or l_el
        title = t_el.get_text(" ", strip=True) if t_el else "(无标题)"
        pub_iso: str | None = None
        if pub_sel:
            p_el = node.select_one(pub_sel)
            if p_el:
                raw_dt = p_el.get("datetime") or p_el.get("content") or p_el.get("title") or p_el.get_text(" ", strip=True)
                pub_iso = _parse_datetime_str(str(raw_dt), default_offset=offset)
        items.append(
            RawFeedItem(
                guid=link,
                title=title or "(无标题)",
                link=link,
                published_at=pub_iso or now_utc_iso(),
                published_reliable=bool(pub_iso),
                raw_html="",
            )
        )
    return items


def _url_matches_prefix(link: str, prefix: str) -> bool:
    p_link = urlparse(link)
    p_pref = urlparse(prefix)
    if p_pref.netloc:
        h_link = (p_link.hostname or "").lower()
        h_pref = (p_pref.hostname or "").lower()
        if h_link != h_pref and not h_link.endswith("." + h_pref):
            return False
        pref_path = (p_pref.path or "").rstrip("/")
        link_path = p_link.path or "/"
        if pref_path:
            return link_path == pref_path or link_path.startswith(pref_path + "/")
        return True
    return link.startswith(prefix)


def _resolve_dot_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _render_url_template(tpl: str, item: dict[str, Any]) -> str:
    def repl(m: re.Match[str]) -> str:
        expr = m.group(1)
        if expr.startswith("raw:"):
            val = _resolve_dot_path(item, expr[4:])
            return "" if val is None else str(val)
        val = _resolve_dot_path(item, expr)
        return quote("" if val is None else str(val), safe="")

    return re.sub(r"\{([^}]+)\}", repl, tpl)


def fetch_json_list(url: str, config: dict[str, Any]) -> list[RawFeedItem]:
    """结构化 JSON 列表适配器：禁止跨源跳转泄露认证信息。"""
    final_url, status, _, raw = safe_http_get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=30.0,
        allow_cross_origin_redirect=False,
    )
    if status >= 400:
        raise RuntimeError(f"HTTP {status} fetching json_list {url}")

    payload = json.loads(raw.decode("utf-8-sig"))
    items_path = str(config.get("itemsPath") or "").strip()
    arr = _resolve_dot_path(payload, items_path) if items_path else payload
    if not isinstance(arr, list):
        raise RuntimeError(f"itemsPath '{items_path}' 未解析为数组")

    title_paths = list(config.get("titlePaths") or ["title", "name"])
    summary_paths = list(config.get("summaryPaths") or ["summary", "description", "content"])
    author_paths = list(config.get("authorPaths") or ["author", "user.login"])
    url_tpl = str(config.get("urlTemplate") or "{raw:url}")
    pub_path = str(config.get("publishedAtPath") or "published_at")
    id_path = str(config.get("externalIdPath") or "id")
    offset = str(config.get("publishedAtUtcOffset") or "+08:00")
    summary_is_body = bool(config.get("summaryIsBody", False))

    items: list[RawFeedItem] = []
    for row in arr:
        if not isinstance(row, dict):
            continue
        link = safe_http_url(_render_url_template(url_tpl, row)) or ""
        if not link:
            continue
        title = ""
        for tp in title_paths:
            v = _resolve_dot_path(row, tp)
            if v:
                title = str(v).strip()
                break
        if not title:
            continue
        body = ""
        for sp in summary_paths:
            v = _resolve_dot_path(row, sp)
            if v:
                body = str(v)
                break
        author = ""
        for ap in author_paths:
            v = _resolve_dot_path(row, ap)
            if v:
                author = str(v).strip()
                break
        ext_id = _resolve_dot_path(row, id_path)
        guid = (str(ext_id).strip() if ext_id is not None and str(ext_id).strip() else link).strip()
        pub_raw = _resolve_dot_path(row, pub_path)
        pub_iso = _parse_datetime_str(str(pub_raw) if pub_raw is not None else None, default_offset=offset)
        items.append(
            RawFeedItem(
                guid=guid,
                title=title,
                link=link,
                published_at=pub_iso or now_utc_iso(),
                published_reliable=bool(pub_iso),
                raw_html=body,
                author=author,
                summary_is_body=summary_is_body,
            )
        )
    return items


def resolve_detail_metadata_and_body(item: RawFeedItem, config: dict[str, Any]) -> tuple[str, str, str, str | None, str, bool]:
    """针对无日期 web_list 或需要 detail 选择器补日期的条目，抓取详情页解析时间与正文。"""
    detail_cfg = config.get("detail") or {}
    if item.summary_is_body and item.raw_html and (item.published_reliable or not detail_cfg):
        clean = sanitize_html(item.raw_html, base_url=item.link)
        txt = html_to_text(clean)
        return clean, txt, ("rss" if txt else "empty"), None, item.published_at, item.published_reliable

    if not detail_cfg or item.published_reliable:
        c_html, c_txt, c_src, raw_rss = resolve_article_content(item.raw_html, item.link)
        return c_html, c_txt, c_src, raw_rss, item.published_at, item.published_reliable

    final_url, status, raw_html = fetch_page_html(item.link)
    if status != 200 or not raw_html:
        if item.raw_html:
            clean = sanitize_html(item.raw_html, base_url=item.link)
            txt = html_to_text(clean)
            if txt:
                return clean, txt, "rss_fallback", None, item.published_at, False
        return "", "", "empty", None, item.published_at, False

    pub_iso = item.published_at
    pub_ok = item.published_reliable
    pub_sel = str(detail_cfg.get("publishedAtSelector") or "time").strip()
    offset = str(detail_cfg.get("publishedAtUtcOffset") or config.get("publishedAtUtcOffset") or "+08:00")
    soup = BeautifulSoup(raw_html, "html.parser")
    p_el = soup.select_one(pub_sel)
    if p_el:
        raw_dt = p_el.get("datetime") or p_el.get("content") or p_el.get("title") or p_el.get_text(" ", strip=True)
        parsed_dt = _parse_datetime_str(str(raw_dt), default_offset=offset)
        if parsed_dt:
            pub_iso = parsed_dt
            pub_ok = True

    rss_clean = sanitize_html(item.raw_html, base_url=item.link) if item.raw_html else ""
    rss_txt = html_to_text(rss_clean) if rss_clean else ""
    if item.summary_is_body and rss_txt:
        return rss_clean, rss_txt, "rss", None, pub_iso, pub_ok

    main_html = extract_main_html(raw_html, final_url) or ""
    main_txt = html_to_text(main_html)
    if main_txt and (not rss_txt or _should_accept_scraped(rss_clean, rss_txt, main_html, main_txt)):
        return main_html, main_txt, "scraped", (item.raw_html if rss_txt else None), pub_iso, pub_ok
    if rss_txt:
        return rss_clean, rss_txt, "rss_fallback", None, pub_iso, pub_ok
    return "", "", "empty", None, pub_iso, pub_ok
