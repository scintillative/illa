"""极薄烽火 Web 展示壳：零重型依赖，支持 content.db 阅读态轻写与 facts.db 单库短事务人工纠偏。"""

from __future__ import annotations

from collections import OrderedDict
from html.parser import HTMLParser
import hmac
import html
import ipaddress
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from illa.config import Settings, load_settings
from illa.db import open_combined_ro, open_content, open_facts
from illa.http_safe import safe_http_get, safe_http_url
from illa.web import auth
from illa.web.i18n import LANG_COOKIE, LABELS_EN, get_strings, resolve_lang
from illa.web.queries import (
    attach_claims_count as _attach_claims_count,
    build_claim_provenance_map as _build_claim_provenance_map,
    enrich_edges_with_provenance as _enrich_edges_with_provenance,
    group_relation_cards as _group_relation_cards,
    has_facts_table as _has_facts_table,
    invalidate_sidebar_cache as _invalidate_sidebar_cache,
    query_sidebar as _query_sidebar,
)

_group_conflict_cards = _group_relation_cards

_HERE = Path(__file__).resolve().parent
FAVICON_COLORS = ["#2F5D8A", "#B33A3A", "#6B5B95", "#4A7856", "#8A5A2F", "#3A6B6B"]
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_URL_LEN = 2048
_IMG_PROXY_SEM = threading.BoundedSemaphore(12)
_IMG_CACHE_LOCK = threading.Lock()
_IMG_CACHE: OrderedDict[str, tuple[float, str, bytes]] = OrderedDict()
_IMG_CACHE_BYTES = 0
_IMG_CACHE_MAX_BYTES = 32 * 1024 * 1024
_IMG_CACHE_MAX_ITEMS = 512
_IMG_CACHE_MAX_ITEM_BYTES = 2 * 1024 * 1024
_IMG_CACHE_TTL_SEC = 600.0


def _img_cache_get(url: str) -> tuple[str, bytes] | None:
    global _IMG_CACHE_BYTES
    now = time.monotonic()
    with _IMG_CACHE_LOCK:
        item = _IMG_CACHE.get(url)
        if item is None:
            return None
        ts, mime, data = item
        if now - ts > _IMG_CACHE_TTL_SEC:
            _IMG_CACHE.pop(url, None)
            _IMG_CACHE_BYTES -= len(data) + len(url)
            return None
        _IMG_CACHE.move_to_end(url)
        return mime, data


def _img_cache_put(url: str, mime: str, data: bytes) -> None:
    global _IMG_CACHE_BYTES
    if len(data) > _IMG_CACHE_MAX_ITEM_BYTES or len(url) > MAX_IMAGE_URL_LEN:
        return
    entry_cost = len(data) + len(url)
    now = time.monotonic()
    with _IMG_CACHE_LOCK:
        old = _IMG_CACHE.pop(url, None)
        if old is not None:
            _IMG_CACHE_BYTES -= len(old[2]) + len(url)
        while _IMG_CACHE and (
            _IMG_CACHE_BYTES + entry_cost > _IMG_CACHE_MAX_BYTES
            or len(_IMG_CACHE) >= _IMG_CACHE_MAX_ITEMS
        ):
            ev_url, evicted = _IMG_CACHE.popitem(last=False)
            _IMG_CACHE_BYTES -= len(evicted[2]) + len(ev_url)
        _IMG_CACHE[url] = (now, mime, data)
        _IMG_CACHE_BYTES += entry_cost


    # Image proxy route defined inside create_app below
PUBLIC_PATHS = {"/login", "/favicon.ico", "/favicon.png"}
HTML_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)


PUBLISHER_MODE_LABELS = {
    "self_published": "官方一手",
    "hosted_multi_author": "作者专栏",
    "media_or_aggregator": "媒体 / 聚合",
}
RELATION_TYPE_LABELS = {
    "contradicts": "存在冲突",
    "corroborates": "一致报道",
    "chain_closure": "溯源到官方",
    "supersedes": "动态更新",
    "same_origin": "同源转述",
}
EVENT_STATUS_LABELS = {
    "open": "追踪中",
    "resolved": "已定论",
    "archived": "已归档",
}
SOURCE_KIND_LABELS = {
    "rss": "RSS 订阅",
    "web_list": "网页抓取",
    "json_list": "接口订阅",
    "external": "外部推送",
}
SOURCE_STATUS_LABELS = {
    "active": "运行中",
    "paused": "已暂停",
    "archived": "已停订",
}
SPEC_ACCOUNTABILITY_LABELS = {
    "named": "实名预测",
    "anonymous_backed": "由媒体担保",
}
SPEC_KIND_LABELS = {
    "forecast": "预测",
    "commitment": "承诺",
    "rumor": "爆料",
}
SPEC_STATUS_LABELS = {
    "open": "追踪中",
    "verified": "已应验",
    "refuted": "已落空",
    "cancelled": "已取消",
}


def label_publisher_mode(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["publisher_mode"].get(key, key)
    return PUBLISHER_MODE_LABELS.get(key, key)


def label_relation(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["relation"].get(key, key)
    return RELATION_TYPE_LABELS.get(key, key)


def label_event_status(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["event_status"].get(key, key)
    return EVENT_STATUS_LABELS.get(key, key)


def label_source_kind(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["source_kind"].get(key, key)
    return SOURCE_KIND_LABELS.get(key, key)


def label_source_status(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["source_status"].get(key, key)
    return SOURCE_STATUS_LABELS.get(key, key)


def label_spec_accountability(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["spec_accountability"].get(key, key)
    return SPEC_ACCOUNTABILITY_LABELS.get(key, key)


def label_spec_kind(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["spec_kind"].get(key, key)
    return SPEC_KIND_LABELS.get(key, key)


def label_spec_status(val: str | None, lang: str = "zh") -> str:
    key = str(val or "")
    if lang == "en":
        return LABELS_EN["spec_status"].get(key, key)
    return SPEC_STATUS_LABELS.get(key, key)


def favicon_letter(title: str) -> str:
    return (title or "?")[0]


def favicon_color(title: str) -> str:
    if not title:
        return FAVICON_COLORS[0]
    return FAVICON_COLORS[sum(ord(c) for c in title) % len(FAVICON_COLORS)]


def humanize_time(iso_str: str | None, tz_name: str = "Asia/Shanghai") -> str:
    if not iso_str:
        return ""
    s = iso_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return iso_str
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    secs = (datetime.now(timezone.utc) - dt).total_seconds()
    if secs < 60:
        return "刚刚"
    if secs < 3600:
        return f"{int(secs // 60)} 分钟前"
    if secs < 86400:
        return f"{int(secs // 3600)} 小时前"
    if secs < 172800:
        return "昨天"
    return dt.astimezone(ZoneInfo(tz_name)).strftime("%Y年%m月%d日")


class _ImgProxyHTMLParser(HTMLParser):
    """零外部依赖 DOM 级 <img> src 改写器，彻底消除正则在 alt 属性值内误匹配导致的属性逃逸。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.out: list[str] = []

    def _emit_img(self, attrs: list[tuple[str, str | None]], self_closing: bool) -> None:
        parts: list[str] = ["<img"]
        for k, v in attrs:
            if k.lower() == "src" and v is not None:
                src = html.unescape(v).strip()
                low = src.lower()
                if not src or low.startswith("data:image/svg+xml"):
                    continue
                if low.startswith("/img?") or low.startswith("data:image/"):
                    parts.append(f' src="{html.escape(src, quote=True)}"')
                elif low.startswith(("http://", "https://")):
                    parts.append(f' src="/img?url={quote(src, safe="")}"')
                else:
                    continue
            elif v is None:
                parts.append(f" {k}")
            else:
                parts.append(f' {k}="{html.escape(html.unescape(v), quote=True)}"')
        parts.append(" />" if self_closing else ">")
        self.out.append("".join(parts))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "img":
            self._emit_img(attrs, False)
        else:
            raw = self.get_starttag_text()
            if raw is not None:
                self.out.append(raw)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "img":
            self._emit_img(attrs, True)
        else:
            raw = self.get_starttag_text()
            if raw is not None:
                self.out.append(raw)

    def handle_endtag(self, tag: str) -> None:
        self.out.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self.out.append(data)

    def handle_entityref(self, name: str) -> None:
        self.out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.out.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        pass


def proxy_images(html_str: str | None) -> str:
    if not html_str:
        return ""
    if "<img" not in html_str.lower():
        return html_str
    parser = _ImgProxyHTMLParser()
    parser.feed(html_str)
    parser.close()
    return "".join(parser.out)


def _is_trusted_proxy(request: Request) -> bool:
    peer = request.client.host if request.client else ""
    raw_trusted = [x.strip() for x in (os.environ.get("ILLA_TRUSTED_PROXIES") or "").split(",") if x.strip()]
    try:
        ip_obj = ipaddress.ip_address(peer)
        if ip_obj.is_loopback:
            return True
        for item in raw_trusted:
            try:
                if "/" in item and ip_obj in ipaddress.ip_network(item, strict=False):
                    return True
                if "/" not in item and ip_obj == ipaddress.ip_address(item):
                    return True
            except ValueError:
                continue
    except ValueError:
        pass
    return False


def _client_ip(request: Request) -> str:
    """仅当直连对端为回环或显式 ILLA_TRUSTED_PROXIES 白名单代理时才采信代理头，防伪造绕过。"""
    peer = request.client.host if request.client else ""
    if _is_trusted_proxy(request):
        real_ip = (request.headers.get("x-real-ip") or "").strip()
        if real_ip:
            return real_ip
        xff = [p.strip() for p in (request.headers.get("x-forwarded-for") or "").split(",") if p.strip()]
        if xff:
            return xff[-1]
    return peer or "?"


def _is_safe_local_path(value: str | None) -> bool:
    if not value:
        return False
    v = unquote(value)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value + v):
        return False
    return value.startswith("/") and not value.startswith("//") and "\\" not in value and not v.startswith("//") and "\\" not in v


def _safe_next(value: str | None) -> str:
    if not _is_safe_local_path(value):
        return "/events"
    assert value is not None
    if value.split("?", 1)[0] in ("/login", "/logout"):
        return "/events"
    return value


def _safe_back_url(value: str | None) -> str:
    if not _is_safe_local_path(value):
        return "/events"
    assert value is not None
    base_path = value.split("?", 1)[0]
    if base_path in ("/unread", "/all", "/starred", "/feeds", "/events", "/edges", "/speculations", "/search", "/settings"):
        return value
    if base_path.startswith(("/source/", "/events/", "/article/")):
        return value
    return "/events"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    app = FastAPI(title="烽火 · illa")
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")
    templates = Jinja2Templates(directory=str(_HERE / "templates"))
    templates.env.globals["favicon_letter"] = favicon_letter
    templates.env.globals["favicon_color"] = favicon_color
    templates.env.globals["humanize_time"] = lambda s: humanize_time(s, cfg.timezone_name)
    templates.env.globals["safe_http_url"] = safe_http_url
    templates.env.globals["label_publisher_mode"] = label_publisher_mode
    templates.env.globals["label_relation"] = label_relation
    templates.env.globals["label_event_status"] = label_event_status
    templates.env.globals["label_source_kind"] = label_source_kind
    templates.env.globals["label_source_status"] = label_source_status
    templates.env.globals["label_spec_accountability"] = label_spec_accountability
    templates.env.globals["label_spec_kind"] = label_spec_kind
    templates.env.globals["label_spec_status"] = label_spec_status
    templates.env.globals["is_public_mode"] = auth.is_public_mode
    templates.env.filters["proxy_images"] = proxy_images

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        lang = resolve_lang(request.cookies.get(LANG_COOKIE))
        request.state.lang = lang
        request.state.t = get_strings(lang)
        path = request.url.path
        if path in PUBLIC_PATHS or path.startswith("/static/"):
            if path == "/login" and request.method == "POST" and auth.is_public_mode():
                resp = JSONResponse({"error": "public_mode_readonly"}, status_code=403)
            else:
                resp = await call_next(request)
        elif not auth.check_cookie(cfg.data_dir, request.cookies.get(auth.COOKIE)):
            if request.method in ("GET", "HEAD") and not path.startswith("/api/"):
                target = path + (f"?{request.url.query}" if request.url.query else "")
                resp = RedirectResponse(f"/login?next={quote(target, safe='')}", status_code=302)
            else:
                resp = JSONResponse({"error": "unauthorized"}, status_code=401)
        elif request.method not in ("GET", "HEAD", "OPTIONS"):
            if auth.is_public_mode():
                resp = JSONResponse({"error": "public_mode_readonly"}, status_code=403)
            else:
                sec_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
                origin = (request.headers.get("origin") or "").strip()
                referer = (request.headers.get("referer") or "").strip()
                req_host = (request.headers.get("host") or "").strip().lower()
                allowed_hosts = {req_host} if req_host else set()
                if _is_trusted_proxy(request):
                    xfh = ((request.headers.get("x-forwarded-host") or "").split(",", 1)[0]).strip().lower()
                    if xfh:
                        allowed_hosts.add(xfh)
                if sec_site in ("cross-site", "same-site"):
                    resp = JSONResponse({"error": "cross_site_forbidden"}, status_code=403)
                elif sec_site == "same-origin":
                    resp = await call_next(request)
                elif origin and allowed_hosts and (urlparse(origin).netloc or "").lower() not in allowed_hosts:
                    resp = JSONResponse({"error": "origin_mismatch"}, status_code=403)
                elif not origin and referer and allowed_hosts and (urlparse(referer).netloc or "").lower() not in allowed_hosts:
                    resp = JSONResponse({"error": "origin_mismatch"}, status_code=403)
                else:
                    resp = await call_next(request)
        else:
            resp = await call_next(request)

        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        ct = (resp.headers.get("content-type") or "").lower()
        if "text/html" in ct:
            resp.headers.setdefault("Content-Security-Policy", HTML_CSP)
            resp.headers.setdefault("Referrer-Policy", "no-referrer")
            resp.headers.setdefault("Cache-Control", "private, no-store")
        return resp

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "/events"):
        target = _safe_next(next)
        if auth.check_cookie(cfg.data_dir, request.cookies.get(auth.COOKIE)):
            return RedirectResponse(target, status_code=302)
        return templates.TemplateResponse(request, "login.html", {"next": target, "error": ""})

    @app.post("/login")
    def login_submit(request: Request, pw: str = Form(""), next: str = Form("/events")):
        target = _safe_next(next)
        ip = _client_ip(request)
        if auth.locked(ip):
            return templates.TemplateResponse(
                request, "login.html", {"next": target, "error": "试太多次了，等一分钟再来"}, status_code=429
            )
        want = auth.web_password()
        if not want:
            return templates.TemplateResponse(
                request, "login.html", {"next": target, "error": "服务端未配置 ILLA_WEB_PASSWORD"}, status_code=500
            )
        if pw and hmac.compare_digest(pw.encode("utf-8"), want.encode("utf-8")):
            auth.clear_fail(ip)
            resp = RedirectResponse(target, status_code=303)
            xfp_first = ((request.headers.get("x-forwarded-proto") or "").split(",", 1)[0]).strip().lower()
            is_https = request.url.scheme == "https" or (_is_trusted_proxy(request) and xfp_first == "https")
            resp.set_cookie(
                auth.COOKIE, auth.make_cookie(cfg.data_dir), max_age=auth.COOKIE_TTL,
                httponly=True, samesite="lax", secure=is_https,
            )
            return resp
        tries = auth.record_fail(ip)
        hint = "不对。等一分钟再来" if tries >= auth.FAIL_LIMIT else (
            "不对，再错一次就得等一分钟" if tries == auth.FAIL_LIMIT - 1 else "密码不对"
        )
        return templates.TemplateResponse(request, "login.html", {"next": target, "error": hint}, status_code=401)

    @app.post("/logout")
    def logout():
        resp = RedirectResponse("/login", status_code=303)
        resp.delete_cookie(auth.COOKIE)
        return resp

    def _img_response(content: bytes, mime: str) -> Response:
        return Response(
            content=content,
            media_type=mime or "image/jpeg",
            headers={
                "Cache-Control": "private, max-age=86400",
                "Content-Security-Policy": "default-src 'none'; img-src 'self' data:",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/img")
    def image_proxy(url: str):
        if not url or len(url) > MAX_IMAGE_URL_LEN:
            return PlainTextResponse("blocked", status_code=400)
        cached = _img_cache_get(url)
        if cached is not None:
            return _img_response(cached[1], cached[0])
        if not _IMG_PROXY_SEM.acquire(timeout=2.0):
            return PlainTextResponse("busy", status_code=503)
        try:
            _, status, resp_headers, content = safe_http_get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                timeout=15.0,
                total_timeout=30.0,
                max_bytes=MAX_IMAGE_BYTES,
                max_redirects=4,
                require_image=True,
            )
            if status >= 400:
                return PlainTextResponse("fetch failed", status_code=502)
            mime = resp_headers.get("content-type", "image/jpeg").split(";", 1)[0].strip().lower() or "image/jpeg"
            _img_cache_put(url, mime, content)
            return _img_response(content, mime)
        except ValueError as exc:
            msg = str(exc)
            if "too large" in msg:
                return PlainTextResponse("image too large", status_code=413)
            if "blocked" in msg or "image" in msg or "unable to verify" in msg:
                return PlainTextResponse("blocked", status_code=400)
            return PlainTextResponse("fetch failed", status_code=502)
        except Exception:
            return PlainTextResponse("fetch failed", status_code=502)
        finally:
            _IMG_PROXY_SEM.release()

    @app.get("/")
    def home():
        return RedirectResponse("/events")

    def _list_view(
        where_sql: str,
        params: tuple[Any, ...],
        limit: int = 120,
        offset: int = 0,
        *,
        con: Any | None = None,
    ) -> list[dict[str, Any]]:
        if con is None and not cfg.content_db.is_file():
            return []
        own_con = con is None
        if con is None:
            con = open_combined_ro(cfg)
        try:
            rows = [
                dict(r)
                for r in con.execute(
                    f"""
                    SELECT a.id, a.source_id, s.name AS source_name, a.title, a.link,
                           a.published_at, a.effective_at, a.is_read, a.is_starred,
                           a.summary_human, a.translate_status, a.content_state
                    FROM articles a JOIN sources s ON s.id = a.source_id
                    WHERE {where_sql}
                    ORDER BY a.effective_at DESC, a.id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (*params, limit, max(0, offset)),
                ).fetchall()
            ]
            return _attach_claims_count(con, rows)
        finally:
            if own_con:
                con.close()

    def _render_article_list(
        request: Request,
        where_sql: str,
        view: str,
        heading: str,
        page: int = 1,
        *,
        only_visible_sources: bool = False,
    ) -> HTMLResponse:
        page = max(1, page)
        per_page = 120
        if not cfg.content_db.is_file():
            return templates.TemplateResponse(request, "index.html", {
                "articles": [], "view": view, "heading": heading, "page": page, "per_page": per_page, **_query_sidebar(cfg),
            })
        con = open_combined_ro(cfg)
        try:
            eff_where = where_sql
            if only_visible_sources:
                src_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(sources)").fetchall()}
                if "show_in_feed" in src_cols:
                    eff_where = f"({where_sql}) AND s.show_in_feed = 1"
            articles = _list_view(eff_where, (), limit=per_page, offset=(page - 1) * per_page, con=con)
            sidebar = _query_sidebar(cfg, con=con)
        finally:
            con.close()
        return templates.TemplateResponse(request, "index.html", {
            "articles": articles, "view": view, "heading": heading, "page": page, "per_page": per_page, **sidebar,
        })

    @app.get("/unread", response_class=HTMLResponse)
    def unread(request: Request, page: int = 1):
        return _render_article_list(
            request, "a.is_read = 0", "unread", request.state.t["heading_unread"], page, only_visible_sources=True
        )

    @app.get("/all", response_class=HTMLResponse)
    def all_articles(request: Request, page: int = 1):
        return _render_article_list(
            request, "1 = 1", "all", request.state.t["heading_all"], page, only_visible_sources=True
        )

    @app.get("/starred", response_class=HTMLResponse)
    def starred(request: Request, page: int = 1):
        return _render_article_list(request, "a.is_starred = 1", "starred", request.state.t["heading_starred"], page)

    @app.get("/source/{source_id}", response_class=HTMLResponse)
    def by_source(request: Request, source_id: str):
        if not cfg.content_db.is_file():
            return HTMLResponse("数据库未初始化", status_code=404)
        con = open_combined_ro(cfg)
        try:
            src = con.execute("SELECT id, name FROM sources WHERE id = ?", (source_id,)).fetchone()
            if not src:
                return HTMLResponse("信息源不存在", status_code=404)
            articles = _list_view("a.source_id = ?", (source_id,), con=con)
            sidebar = _query_sidebar(cfg, con=con)
            heading = src["name"]
        finally:
            con.close()
        return templates.TemplateResponse(request, "index.html", {
            "articles": articles, "view": "source", "active_source_id": source_id,
            "heading": heading, **sidebar,
        })

    @app.get("/search", response_class=HTMLResponse)
    def search(request: Request, q: str = ""):
        articles: list[dict[str, Any]] = []
        if q.strip() and cfg.content_db.is_file():
            from illa.reader.search import search_articles
            articles = search_articles(cfg, q.strip(), limit=60)
        return templates.TemplateResponse(request, "index.html", {
            "articles": articles, "view": "search",
            "heading": f"{request.state.t['heading_search']} · {q}" if q.strip() else request.state.t["heading_search"], **_query_sidebar(cfg),
        })

    @app.get("/article/{article_id}", response_class=HTMLResponse)
    def article_detail(request: Request, article_id: int, from_url: str | None = Query(None, alias="from")):
        if not cfg.content_db.is_file():
            return HTMLResponse("文章不存在", status_code=404)
        con = open_combined_ro(cfg)
        try:
            art = con.execute(
                """
                SELECT a.*, s.name AS source_name, s.publisher_mode
                FROM articles a JOIN sources s ON s.id = a.source_id
                WHERE a.id = ?
                """,
                (article_id,),
            ).fetchone()
            if not art:
                return HTMLResponse("文章不存在", status_code=404)
            a_dict = dict(art)
            a_dict["revisions_count"] = int(
                con.execute("SELECT COUNT(*) FROM article_revisions WHERE article_id = ?", (article_id,)).fetchone()[0]
            )

            # 只读加载事实树与挂载关系边（直查基表 claims，零 v_claims 5× 子查询）
            claims_list: list[dict[str, Any]] = []
            if _has_facts_table(con, "claims"):
                raw_claims = [
                    dict(r)
                    for r in con.execute("SELECT * FROM facts.claims WHERE article_id = ? ORDER BY id", (article_id,)).fetchall()
                ]
                rels = []
                if _has_facts_table(con, "claim_relations"):
                    rels = con.execute(
                        """
                        SELECT r.*,
                               COALESCE(i1.source_name, i1.source_id, '') AS from_source_name,
                               COALESCE(i2.source_name, i2.source_id, '') AS to_source_name
                        FROM facts.claim_relations r
                        LEFT JOIN facts.ingest_log i1 ON i1.article_id = r.from_article_id
                        LEFT JOIN facts.ingest_log i2 ON i2.article_id = r.to_article_id
                        WHERE r.from_article_id = ? OR r.to_article_id = ?
                        ORDER BY r.id
                        """,
                        (article_id, article_id),
                    ).fetchall()
                claim_spk_by_id = {int(c["id"]): str(c.get("speaker") or "") for c in raw_claims}
                edge_notes: dict[int, list[dict[str, Any]]] = {}
                dispute_counts: dict[int, int] = {}
                corroborate_counts: dict[int, int] = {}
                for rel in rels:
                    rtype = str(rel["relation_type"])
                    rel_label = label_relation(rtype)
                    focus = str(rel["focus_point"] or "").strip()
                    fcid = int(rel["from_claim_id"]) if rel["from_claim_id"] is not None else None
                    tcid = int(rel["to_claim_id"]) if rel["to_claim_id"] is not None else None
                    is_intra_rel = int(rel["from_article_id"]) == int(rel["to_article_id"])
                    touched_cids: set[int] = set()
                    if rel["from_article_id"] == article_id and fcid is not None:
                        touched_cids.add(fcid)
                        other_src = str(rel["to_source_name"] or f"关联报道 #{rel['to_article_id']}")
                        edge_notes.setdefault(fcid, []).append({
                            "rel_type": rtype,
                            "rel_label": rel_label,
                            "is_intra": is_intra_rel,
                            "other_speaker": claim_spk_by_id.get(tcid, "") if tcid is not None else "",
                            "other_article_id": int(rel["to_article_id"]),
                            "other_source": other_src,
                            "focus": focus,
                            "rationale": str(rel["rationale"] or ""),
                        })
                    if rel["to_article_id"] == article_id and tcid is not None:
                        touched_cids.add(tcid)
                        other_src = str(rel["from_source_name"] or f"关联报道 #{rel['from_article_id']}")
                        edge_notes.setdefault(tcid, []).append({
                            "rel_type": rtype,
                            "rel_label": rel_label,
                            "is_intra": is_intra_rel,
                            "other_speaker": claim_spk_by_id.get(fcid, "") if fcid is not None else "",
                            "other_article_id": int(rel["from_article_id"]),
                            "other_source": other_src,
                            "focus": focus,
                            "rationale": str(rel["rationale"] or ""),
                        })
                    if rtype == "contradicts":
                        for cid in touched_cids:
                            dispute_counts[cid] = dispute_counts.get(cid, 0) + 1
                    elif rtype == "corroborates":
                        for cid in touched_cids:
                            corroborate_counts[cid] = corroborate_counts.get(cid, 0) + 1
                by_parent: dict[int | None, list[dict[str, Any]]] = {}
                for c in raw_claims:
                    cid = int(c["id"])
                    c["dispute_cnt"] = dispute_counts.get(cid, 0)
                    c["corroborate_cnt"] = corroborate_counts.get(cid, 0)
                    c["edge_notes"] = edge_notes.get(cid, [])
                    by_parent.setdefault(c["parent_id"], []).append(c)

                visited_cids: set[int] = set()

                def _walk(pid: int | None, depth: int) -> None:
                    for item in by_parent.get(pid, []):
                        cid = int(item["id"])
                        if cid in visited_cids:
                            continue
                        visited_cids.add(cid)
                        if item.get("node_role") != "root":
                            item["depth"] = max(0, depth - 1)
                            claims_list.append(item)
                        _walk(cid, depth + 1)

                _walk(None, 0)
                # 兜底收集孤立游离或环内残留节点，防止脏数据吞漏节点
                for item in raw_claims:
                    if int(item["id"]) not in visited_cids and item.get("node_role") != "root":
                        item["depth"] = 0
                        visited_cids.add(int(item["id"]))
                        claims_list.append(item)
        finally:
            con.close()

        # 轻写已读（仅非公开模式下写 content.db，跳过 HEAD 预检以免误标已读）
        if request.method == "GET" and not a_dict["is_read"] and not auth.is_public_mode():
            wcon = open_content(cfg)
            try:
                with wcon:
                    wcon.execute("UPDATE articles SET is_read = 1 WHERE id = ?", (article_id,))
                a_dict["is_read"] = 1
                _invalidate_sidebar_cache(cfg)
            finally:
                wcon.close()

        # 默认展开：所有存在冲突的节点（含其祖先中转节点）+ 前 5 条陈述，防止冲突红标被藏进折叠框
        parent_map = {int(c["id"]): c.get("parent_id") for c in claims_list}
        must_show_ids: set[int] = {int(c["id"]) for c in claims_list[:5]}
        for c in claims_list:
            if int(c.get("dispute_cnt") or 0) > 0:
                cur_p: Any = int(c["id"])
                seen_p: set[int] = set()
                while cur_p is not None and int(cur_p) in parent_map and int(cur_p) not in seen_p:
                    seen_p.add(int(cur_p))
                    must_show_ids.add(int(cur_p))
                    cur_p = parent_map[int(cur_p)]
        visible_claims = [c for c in claims_list if int(c["id"]) in must_show_ids]
        hidden_claims = [c for c in claims_list if int(c["id"]) not in must_show_ids]

        return templates.TemplateResponse(request, "article.html", {
            "a": a_dict,
            "claims": claims_list,
            "visible_claims": visible_claims,
            "hidden_claims": hidden_claims,
            "back_url": _safe_back_url(from_url),
            "view": "article",
            **_query_sidebar(cfg),
        })

    def _exec_article_write(sql: str, params: tuple[Any, ...]) -> bool:
        if not cfg.content_db.is_file():
            return False
        wcon = open_content(cfg)
        try:
            with wcon:
                cur = wcon.execute(sql, params)
            if cur.rowcount <= 0:
                return False
            _invalidate_sidebar_cache(cfg)
            return True
        finally:
            wcon.close()

    @app.post("/article/{article_id}/read")
    def mark_article_read(article_id: int):
        if not _exec_article_write("UPDATE articles SET is_read = 1 WHERE id = ?", (article_id,)):
            return PlainTextResponse("not found", status_code=404)
        return Response(status_code=204)

    @app.post("/article/{article_id}/star")
    def star_article(article_id: int, from_url: str | None = Form(None, alias="from")):
        if not _exec_article_write("UPDATE articles SET is_starred = 1 - is_starred WHERE id = ?", (article_id,)):
            return PlainTextResponse("not found", status_code=404)
        return RedirectResponse(f"/article/{article_id}?from={quote(_safe_back_url(from_url), safe='')}", status_code=303)

    @app.post("/article/{article_id}/reprocess")
    def reprocess_article(article_id: int, from_url: str | None = Form(None, alias="from")):
        """极薄展示壳绝不阻塞重抓：只打标 needs_refetch=1，由后台短任务 illa run 自动执行。"""
        if not _exec_article_write(
            "UPDATE articles SET needs_refetch = 1, translate_status = 'pending', translate_attempts = 0 WHERE id = ?",
            (article_id,),
        ):
            return PlainTextResponse("not found", status_code=404)
        return RedirectResponse(f"/article/{article_id}?from={quote(_safe_back_url(from_url), safe='')}", status_code=303)

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        ctx = _query_sidebar(cfg)
        return templates.TemplateResponse(request, "settings.html", {
            "view": "settings", **ctx,
        })

    @app.get("/settings/lang")
    def settings_set_lang(request: Request, lang: str = "zh", next: str = "/settings"):
        resolved = resolve_lang(lang)
        target = _safe_back_url(next) if next else "/settings"
        resp = RedirectResponse(target, status_code=303)
        xfp_first = ((request.headers.get("x-forwarded-proto") or "").split(",", 1)[0]).strip().lower()
        is_https = request.url.scheme == "https" or (_is_trusted_proxy(request) and xfp_first == "https")
        resp.set_cookie(
            LANG_COOKIE, resolved, max_age=365 * 24 * 3600,
            httponly=False, samesite="lax", secure=is_https,
        )
        return resp

    @app.get("/feeds", response_class=HTMLResponse)
    def feeds_page(request: Request):
        ctx = _query_sidebar(cfg)
        return templates.TemplateResponse(request, "feeds.html", {
            "feeds": ctx["sources"], "view": "feeds", **ctx,
        })

    @app.post("/feeds/{source_id}/toggle-visibility")
    def toggle_feed_visibility(source_id: str):
        if cfg.content_db.is_file():
            con = open_content(cfg)
            try:
                with con:
                    con.execute(
                        "UPDATE sources SET show_in_feed = CASE WHEN show_in_feed = 0 THEN 1 ELSE 0 END WHERE id = ?",
                        (source_id,),
                    )
            finally:
                con.close()
            _invalidate_sidebar_cache(cfg)
        return RedirectResponse("/feeds", status_code=303)

    @app.get("/events", response_class=HTMLResponse)
    def events_page(request: Request, only_conflicts: int = 0, days: int = 7):
        from datetime import timedelta
        from illa.config import now_utc
        from illa.intel.events import list_events
        active_days = days if days in (0, 1, 7, 30) else 7
        since_iso: str | None = None
        if active_days == 1:
            tz = ZoneInfo(cfg.timezone_name)
            today_start_local = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
            since_iso = today_start_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif active_days > 0:
            since_iso = (now_utc() - timedelta(days=active_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = list_events(cfg, limit=80, only_conflicts=bool(only_conflicts), since=since_iso)
        return templates.TemplateResponse(request, "events.html", {
            "events": events,
            "only_conflicts": bool(only_conflicts),
            "active_days": active_days,
            "view": "events",
            **_query_sidebar(cfg),
        })

    @app.get("/events/{event_id}", response_class=HTMLResponse)
    def event_detail_page(request: Request, event_id: int):
        from illa.intel.events import get_event_detail
        if not cfg.facts_db.is_file():
            return HTMLResponse("事件不存在", status_code=404)
        fcon = open_facts(cfg, readonly=True)
        try:
            from illa.db import attach_content_ro
            attach_content_ro(fcon, cfg)
            ev_dict = get_event_detail(cfg, event_id, con=fcon)
            if not ev_dict:
                return HTMLResponse("事件不存在", status_code=404)
            rels = ev_dict.get("relations") or []
            conflict_rels = [r for r in rels if r.get("relation_type") == "contradicts"]
            supersede_rels = [r for r in rels if r.get("relation_type") == "supersedes"]
            support_rels = [r for r in rels if r.get("relation_type") not in ("contradicts", "supersedes")]
            conflict_cards: list[dict[str, Any]] = []
            if conflict_rels or supersede_rels:
                prov = _enrich_edges_with_provenance(fcon, conflict_rels + supersede_rels, db_prefix="")
                conflict_cards = _group_relation_cards(fcon, conflict_rels, prov, db_prefix="")
        finally:
            fcon.close()
        return templates.TemplateResponse(request, "event_detail.html", {
            "ev": ev_dict,
            "conflict_cards": conflict_cards,
            "supersede_rels": supersede_rels,
            "support_rels": support_rels,
            "view": "event_detail",
            "back_url": "/events",
            **_query_sidebar(cfg),
        })

    @app.get("/edges", response_class=HTMLResponse)
    def edges_page(
        request: Request,
        type: str = "contradicts",
        source: str = "",
        days: int = 0,
    ):
        allowed = {"contradicts", "supersedes", "corroborates", "all"}
        rel_type = type if type in allowed else "contradicts"
        source = source.strip()
        days = days if days in (0, 7, 30) else 0
        edges: list[dict[str, Any]] = []
        grouped_cards: list[dict[str, Any]] = []
        if cfg.facts_db.is_file():
            fcon = open_facts(cfg, readonly=True)
            try:
                from illa.db import attach_content_ro
                attach_content_ro(fcon, cfg)
                has_rel = fcon.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_relations'"
                ).fetchone() is not None
                if has_rel:
                    sql = """
                        SELECT r.*,
                               COALESCE(i1.source_id, '') AS from_source_id,
                               COALESCE(i1.source_name, i1.source_id, '') AS from_source_name,
                               COALESCE(i1.title, '') AS from_title,
                               COALESCE(c1.speaker, '') AS from_speaker,
                               COALESCE(i2.source_id, '') AS to_source_id,
                               COALESCE(i2.source_name, i2.source_id, '') AS to_source_name,
                               COALESCE(i2.title, '') AS to_title,
                               COALESCE(c2.speaker, '') AS to_speaker
                        FROM claim_relations r
                        LEFT JOIN ingest_log i1 ON i1.article_id = r.from_article_id
                        LEFT JOIN ingest_log i2 ON i2.article_id = r.to_article_id
                        LEFT JOIN claims c1 ON c1.id = r.from_claim_id
                        LEFT JOIN claims c2 ON c2.id = r.to_claim_id
                        WHERE 1=1
                    """
                    params: list[Any] = []
                    if rel_type == "all":
                        sql += " AND r.relation_type IN ('contradicts', 'supersedes', 'corroborates')"
                    else:
                        sql += " AND r.relation_type = ?"
                        params.append(rel_type)
                    if source:
                        sql += " AND (i1.source_id = ? OR i2.source_id = ?)"
                        params.extend([source, source])
                    if days > 0:
                        from datetime import timedelta
                        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
                        sql += " AND r.effective_at >= ?"
                        params.append(cutoff)
                    sql += " ORDER BY r.effective_at DESC, r.id DESC LIMIT 80"
                    edges = [dict(r) for r in fcon.execute(sql, params).fetchall()]
                    if edges:
                        cids = list({
                            int(c)
                            for r in edges
                            for c in (r.get("from_claim_id"), r.get("to_claim_id"))
                            if c is not None
                        })
                        ev_map: dict[int, tuple[int, str]] = {}
                        if cids:
                            ph = ",".join("?" for _ in cids)
                            for er in fcon.execute(
                                f"""
                                SELECT ec.claim_id, e.id AS event_id, e.title AS event_title
                                FROM event_claims ec
                                JOIN events e ON e.id = ec.event_id
                                WHERE ec.claim_id IN ({ph}) AND e.status != 'archived'
                                """,
                                cids,
                            ).fetchall():
                                ev_map[int(er["claim_id"])] = (int(er["event_id"]), str(er["event_title"]))
                        for r in edges:
                            ev_hit = ev_map.get(r.get("from_claim_id") or -1) or ev_map.get(r.get("to_claim_id") or -1)
                            if ev_hit:
                                r["event_id"], r["event_title"] = ev_hit
                        prov = _enrich_edges_with_provenance(fcon, edges, db_prefix="")
                        if rel_type in ("contradicts", "corroborates"):
                            grouped_cards = _group_relation_cards(fcon, edges, prov, db_prefix="")
            finally:
                fcon.close()
        return templates.TemplateResponse(request, "edges.html", {
            "edges": edges,
            "grouped_cards": grouped_cards,
            "active_type": rel_type,
            "active_source": source,
            "active_days": days,
            "view": "edges",
            **_query_sidebar(cfg),
        })

    def _parse_id_csv(raw: str, *, max_items: int = 50) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for part in (raw or "").split(","):
            s = part.strip()
            if s.isdigit():
                val = int(s)
                if val > 0 and val not in seen:
                    seen.add(val)
                    out.append(val)
                    if len(out) >= max_items:
                        break
        return out

    @app.post("/events/{event_id}/verdict")
    def event_verdict_submit(
        event_id: int,
        verdict: str | None = Form(None),
        status: str = Form("resolved"),
    ):
        from illa.intel.events import set_event_verdict

        clean_status = status if status in ("open", "resolved", "archived") else "resolved"
        clean_verdict = None if verdict is None else verdict.strip()[:600]
        if set_event_verdict(cfg, event_id, clean_verdict, status=clean_status):
            _invalidate_sidebar_cache(cfg)
        return RedirectResponse(f"/events/{event_id}", status_code=303)

    @app.post("/edges/action")
    def edges_action(
        edge_ids: str = Form(""),
        action: str = Form(""),
        from_url: str | None = Form(None, alias="from"),
    ):
        ids = _parse_id_csv(edge_ids)
        target_url = _safe_back_url(from_url) if from_url else "/edges"
        if not ids or action not in ("lock", "unlock", "delete") or not cfg.facts_db.is_file():
            return RedirectResponse(target_url, status_code=303)
        fcon = open_facts(cfg)
        try:
            ph = ",".join("?" for _ in ids)
            with fcon:
                if action == "lock":
                    fcon.execute(f"UPDATE claim_relations SET locked = 1 WHERE id IN ({ph})", ids)
                elif action == "unlock":
                    fcon.execute(f"UPDATE claim_relations SET locked = 0 WHERE id IN ({ph})", ids)
                elif action == "delete":
                    rel_rows = fcon.execute(
                        f"SELECT from_claim_id, to_claim_id FROM claim_relations WHERE id IN ({ph})",
                        ids,
                    ).fetchall()
                    cids = sorted(
                        {
                            int(c)
                            for r in rel_rows
                            for c in (r["from_claim_id"], r["to_claim_id"])
                            if c is not None
                        }
                    )
                    fcon.execute(f"DELETE FROM claim_relations WHERE id IN ({ph})", ids)
                    if cids:
                        from illa.intel.events import recalc_events_for_claims

                        recalc_events_for_claims(fcon, cids)
        finally:
            fcon.close()
        _invalidate_sidebar_cache(cfg)
        return RedirectResponse(target_url, status_code=303)

    @app.get("/speculations", response_class=HTMLResponse)
    def speculations_page(
        request: Request,
        accountability: str = "all",
        kind: str = "all",
        status: str = "open",
        source: str = "",
    ):
        from illa.intel.speculations import group_speculation_cards, list_speculations

        acc = accountability if accountability in ("all", "named", "anonymous_backed") else "all"
        knd = kind if kind in ("all", "forecast", "commitment", "rumor") else "all"
        st = status if status in ("all", "open", "verified", "refuted", "cancelled") else "open"
        src = source.strip()
        rows = list_speculations(
            cfg,
            accountability_type=acc,
            kind=knd,
            status=st,
            source_id="",
            limit=300 if src else 150,
        )
        cards = group_speculation_cards(rows)
        if src:
            cards = [c for c in cards if any(s.get("source_id") == src for s in c.get("sources") or [])]
        return templates.TemplateResponse(request, "speculations.html", {
            "cards": cards,
            "active_accountability": acc,
            "active_kind": knd,
            "active_status": st,
            "active_source": src,
            "view": "speculations",
            **_query_sidebar(cfg),
        })

    @app.post("/speculations/verdict")
    def speculations_verdict(
        spec_ids: str = Form(""),
        status: str = Form("open"),
        note: str | None = Form(None),
        from_url: str | None = Form(None, alias="from"),
    ):
        from illa.intel.speculations import VALID_SPEC_STATUSES, set_speculation_verdict

        target_url = _safe_back_url(from_url) if from_url else "/speculations"
        ids = _parse_id_csv(spec_ids)
        if ids and status in VALID_SPEC_STATUSES:
            set_speculation_verdict(cfg, ids, status=status, note=note)
            _invalidate_sidebar_cache(cfg)
        return RedirectResponse(target_url, status_code=303)

    @app.post("/speculations/delete")
    def speculations_delete(
        spec_ids: str = Form(""),
        from_url: str | None = Form(None, alias="from"),
    ):
        from illa.intel.speculations import delete_speculation

        target_url = _safe_back_url(from_url) if from_url else "/speculations"
        ids = _parse_id_csv(spec_ids)
        if ids:
            delete_speculation(cfg, ids)
            _invalidate_sidebar_cache(cfg)
        return RedirectResponse(target_url, status_code=303)

    @app.get("/api/articles")
    def api_articles(
        since: str | None = None,
        source_id: str | None = None,
        unread: int | None = None,
        starred: int | None = None,
        include_html: int = 0,
        limit: int = 50,
        offset: int = 0,
    ):
        if not cfg.content_db.is_file():
            return JSONResponse({"count": 0, "articles": []})
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        cols = (
            "a.id, a.source_id, s.name AS source_name, a.title, a.link, "
            "a.published_at, a.effective_at, a.is_read, a.is_starred, "
            "a.summary_human, a.summary_ai, a.content_text, a.translate_status, a.content_state"
        )
        if include_html:
            cols += ", a.content_html, a.translated_html"
        sql = f"SELECT {cols} FROM articles a JOIN sources s ON s.id = a.source_id WHERE 1=1"
        params: list[Any] = []
        if since:
            sql += " AND a.effective_at >= ?"
            params.append(since)
        if source_id:
            sql += " AND a.source_id = ?"
            params.append(source_id)
        if unread is not None:
            sql += " AND a.is_read = ?"
            params.append(0 if unread else 1)
        if starred is not None:
            sql += " AND a.is_starred = ?"
            params.append(1 if starred else 0)
        sql += " ORDER BY a.effective_at DESC, a.id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        con = open_content(cfg, readonly=True)
        try:
            items = [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()
        return JSONResponse({"count": len(items), "articles": items}, headers={"Cache-Control": "no-store"})

    @app.get("/api/refresh-status")
    def refresh_status():
        ctx = _query_sidebar(cfg)
        return JSONResponse(
            {
                "last_fetched_at": ctx["last_fetched_at"],
                "feed_count": ctx["feed_count"],
                "event_count": ctx["event_count"],
                "ai": ctx["ai"],
            },
            headers={"Cache-Control": "no-store"},
        )

    return app


def run_web_server(settings: Settings | None = None, *, host: str = "127.0.0.1", port: int = 8080) -> None:
    import uvicorn
    app = create_app(settings)
    uvicorn.run(app, host=host, port=port, log_level="info")
