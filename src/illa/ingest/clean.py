"""HTML 清洗、全文补抓（含 CF 403 回退 UA 与短页媒体补抽）、内联超链接文本与导语检测。"""

from __future__ import annotations

import html as _html_mod
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

import nh3
import trafilatura
from bs4 import BeautifulSoup

from illa.config import sha256_text
from illa.http_safe import is_safe_public_url, safe_http_get, safe_http_url
from illa.intel.refs import is_noise_shell_url
from illa.rules.ingest import (
    ALLOWED_ATTRS,
    ALLOWED_TAGS,
    ALLOWED_URL_SCHEMES,
    BLOCK_BREAK_TAGS,
    BULLET_NL_RE as _BULLET_NL_RE,
    CLEAN_CONTENT_TAGS,
    FALLBACK_USER_AGENT,
    HAN_RE,
    HTML_TAG_RE as _HTML_TAG_RE,
    KANA_RE,
    MAX_DATA_IMAGE_CHARS,
    MEDIA_FALLBACK_MAX_CHARS,
    META_REFRESH_RE,
    MIN_CONTENT_CHARS,
    MULTI_NL_RE as _MULTI_NL_RE,
    OG_VIDEO_RE,
    PDF_LINK_RE,
    SAFE_DATA_IMAGE_RE,
    TEASER_TAIL_RE,
    TRUNCATED_STUB_MARKERS,
    USER_AGENT,
    VIDEO_TAG_RE,
    VIMEO_ID_RE,
    WS_RE as _WS_RE,
    YOUTUBE_ID_RE,
    YT_EMBED_RE as _YT_EMBED_RE,
)


def _normalize_links_and_images(html_str: str, base_url: str | None = None) -> str:
    if not html_str or ("href=" not in html_str and "src=" not in html_str):
        return html_str
    soup = BeautifulSoup(html_str, "html.parser")
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href:
            del a["href"]
            continue
        if href.startswith("#"):
            continue
        low = href.lower()
        if low.startswith(("javascript:", "vbscript:", "data:")):
            del a["href"]
            continue
        if base_url and not low.startswith(("http://", "https://", "mailto:", "tel:")):
            href = urljoin(base_url, href)
        a["href"] = href
        if a.get("target"):
            a["rel"] = "noopener noreferrer"
    for img in soup.find_all("img", src=True):
        src = (img.get("src") or "").strip()
        if not src:
            img.decompose()
            continue
        low = src.lower()
        if low.startswith(("javascript:", "vbscript:")):
            img.decompose()
            continue
        if low.startswith("data:"):
            if len(src) > MAX_DATA_IMAGE_CHARS or not SAFE_DATA_IMAGE_RE.match(src):
                img.decompose()
                continue
        elif base_url and not low.startswith(("http://", "https://")):
            src = urljoin(base_url, src)
        img["src"] = src
    return str(soup)


def sanitize_html(html_str: str, base_url: str | None = None) -> str:
    if not html_str:
        return ""
    cleaned = nh3.clean(
        html_str,
        tags=set(ALLOWED_TAGS),
        attributes={k: set(v) for k, v in ALLOWED_ATTRS.items()},
        clean_content_tags=set(CLEAN_CONTENT_TAGS),
        url_schemes=set(ALLOWED_URL_SCHEMES) | {"data"},
        link_rel=None,
        strip_comments=True,
    )
    return _normalize_links_and_images(cleaned, base_url=base_url)


def html_to_text(html_str: str | None) -> str:
    if not html_str or not html_str.strip():
        return ""
    soup = BeautifulSoup(html_str, "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for hr in soup.find_all("hr"):
        hr.replace_with("\n\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" | ")
    for tag in soup.find_all(BLOCK_BREAK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n\n")
    raw = soup.get_text()
    lines = [_WS_RE.sub(" ", line).strip() for line in raw.splitlines()]
    text = "\n".join(lines)
    text = _BULLET_NL_RE.sub("- ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def looks_chinese(text: str) -> bool:
    sample = (text or "")[:400]
    letters = re.findall(r"[^\W\d_]", sample, re.UNICODE)
    if not letters:
        return True
    # 排除含明显假名的日语内容，防止误判为中文跳过翻译
    kana = KANA_RE.findall(sample)
    if len(kana) / max(len(letters), 1) > 0.05:
        return False
    han = HAN_RE.findall(sample)
    return len(han) / max(len(letters), 1) > 0.15


def _plain_len(html_str: str) -> int:
    return len(_HTML_TAG_RE.sub("", html_str or "").strip())


def extract_fallback_media(raw_html: str, existing_html: str) -> str:
    normalized = raw_html.replace("\\/", "/").replace("\\u002F", "/").replace("\\u002f", "/")
    existing = existing_html or ""
    blocks: list[str] = []
    seen: set[str] = set()

    is_short = _plain_len(existing) < MEDIA_FALLBACK_MAX_CHARS
    video_tags = VIDEO_TAG_RE.findall(normalized)
    og_videos = OG_VIDEO_RE.findall(normalized)
    has_explicit_embed = bool(video_tags or og_videos or _YT_EMBED_RE.search(normalized))
    if is_short or has_explicit_embed:
        for vid in dict.fromkeys(YOUTUBE_ID_RE.findall(normalized)):
            if len(seen) >= 3:
                break
            if vid in existing or vid in seen:
                continue
            seen.add(vid)
            yt_url = f"https://www.youtube.com/watch?v={vid}"
            blocks.append(
                f'<p><img src="https://i.ytimg.com/vi/{vid}/hqdefault.jpg" alt="Video thumbnail" /></p>'
                f'<p>Video: <a href="{yt_url}">{yt_url}</a></p>'
            )
        for vid in dict.fromkeys(VIMEO_ID_RE.findall(normalized)):
            if len(seen) >= 3:
                break
            v_url = f"https://vimeo.com/{vid}"
            if f"vimeo.com/{vid}" in existing or v_url in seen:
                continue
            seen.add(v_url)
            blocks.append(f'<p>Video: <a href="{v_url}">{v_url}</a></p>')
        for src in dict.fromkeys(video_tags + og_videos):
            if len(seen) >= 3:
                break
            if src in existing or src in seen:
                continue
            seen.add(src)
            esc = _html_mod.escape(src, quote=True)
            blocks.append(f'<p>Video: <a href="{esc}">{esc}</a></p>')

    if is_short and ".pdf" not in existing.lower():
        pdf_seen: set[str] = set()
        for pdf_url in dict.fromkeys(PDF_LINK_RE.findall(normalized)):
            if pdf_url in existing or pdf_url in pdf_seen:
                continue
            pdf_seen.add(pdf_url)
            esc = _html_mod.escape(pdf_url, quote=True)
            blocks.append(f'<p>Document (PDF): <a href="{esc}">{esc}</a></p>')
            if len(pdf_seen) >= 2:
                break
    return "".join(blocks)


def _norm_charset(enc: str) -> str:
    e = enc.strip().lower().strip("\"'")
    if e in ("gb2312", "gbk", "cp936", "x-gbk"):
        return "gb18030"
    if e in ("utf8", "utf-8"):
        return "utf-8-sig"
    return e


def decode_html(raw: bytes, headers: dict[str, str]) -> str:
    ct = headers.get("content-type", "")
    m = re.search(r"charset\s*=\s*[\"']?([^\s;\"']+)", ct, re.IGNORECASE)
    if m:
        try:
            return raw.decode(_norm_charset(m.group(1)), errors="replace")
        except LookupError:
            pass
    # 嗅探 HTML 头部 <meta ... charset=...>（避免误匹配 <script charset=...>）
    head_ascii = raw[:2048].decode("ascii", errors="ignore")
    m2 = re.search(r"<meta\b[^<>]{0,512}charset\s*=\s*[\"']?\s*([a-zA-Z0-9_-]+)", head_ascii, re.IGNORECASE)
    if m2:
        try:
            return raw.decode(_norm_charset(m2.group(1)), errors="replace")
        except LookupError:
            pass
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


def fetch_page_html(url: str, *, hops: int = 2) -> tuple[str, int, str]:
    """按普通 UA -> 仅命中 403 回退 Slackbot UA 抓取原始 HTML，支持短 meta refresh 跟随。"""
    for ua in (USER_AGENT, FALLBACK_USER_AGENT):
        current = url
        final_url, status, text = current, 0, ""
        try:
            for _ in range(hops + 1):
                final_url, status, resp_headers, raw = safe_http_get(
                    current, headers={"User-Agent": ua}, timeout=15.0, max_bytes=10 * 1024 * 1024
                )
                if status != 200:
                    text = ""
                    break
                text = decode_html(raw, resp_headers)
                if len(text) < 30000:
                    m = META_REFRESH_RE.search(text)
                    if m:
                        target = urljoin(final_url, m.group(1).strip())
                        if target != final_url and is_safe_public_url(target):
                            current = target
                            continue
                break
            if status == 403 and ua != FALLBACK_USER_AGENT:
                continue
            return final_url, status, text
        except Exception:
            # 超时/连接失败/SSRF 拦截不再切换 UA 重复等待
            return url, 0, ""
    return url, 0, ""


def extract_main_html(raw_html: str, final_url: str) -> str | None:
    if not raw_html:
        return None
    html = trafilatura.extract(
        raw_html,
        url=final_url,
        output_format="html",
        include_comments=False,
        include_tables=True,
        include_formatting=True,
        include_links=True,
        include_images=True,
    )
    clean = sanitize_html(html, base_url=final_url) if html else ""
    extra = extract_fallback_media(raw_html, clean)
    if not extra:
        return clean or None
    return f"{clean}{sanitize_html(extra, base_url=final_url)}"


def fetch_full_text(url: str) -> str | None:
    final_url, status, raw_html = fetch_page_html(url)
    if status != 200 or not raw_html:
        return None
    return extract_main_html(raw_html, final_url)


def _should_accept_scraped(
    rss_html: str,
    rss_text: str,
    full_html: str,
    full_text: str,
    *,
    is_teaser: bool = False,
) -> bool:
    rss_has_img = "<img" in rss_html.lower()
    full_has_img = "<img" in full_html.lower()
    if len(rss_text) >= MIN_CONTENT_CHARS:
        min_gain = 80 if is_teaser else 300
        if len(full_text) < len(rss_text) + min_gain:
            return False
        if rss_has_img and not full_has_img and len(full_text) < len(rss_text) * 1.5:
            return False
        return True
    if len(full_text) >= 500:
        return True
    if len(full_text) >= 80 and len(full_text) > len(rss_text):
        if rss_has_img and not full_has_img and len(full_text) < max(len(rss_text) * 1.8, 400):
            return False
        return True
    return False


def resolve_article_content(rss_html: str, link: str) -> tuple[str, str, str, str | None]:
    clean_rss = sanitize_html(rss_html or "", base_url=safe_http_url(link))
    rss_text = html_to_text(clean_rss)
    is_teaser = bool(TEASER_TAIL_RE.search(rss_text))
    if len(rss_text) >= MIN_CONTENT_CHARS and not is_teaser:
        return clean_rss, rss_text, "rss", None

    full = fetch_full_text(link)
    if full:
        full_text = html_to_text(full)
        if _should_accept_scraped(clean_rss, rss_text, full, full_text, is_teaser=is_teaser):
            return full, full_text, "scraped", (clean_rss or None)

    if rss_text:
        return clean_rss, rss_text, ("rss" if len(rss_text) >= MIN_CONTENT_CHARS else "rss_fallback"), None
    return "", "", "empty", None


class _InlineLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._href: str | None = None
        self._link_buf: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in ("p", "div", "h1", "h2", "h3", "h4", "li", "blockquote", "br", "tr"):
            self.parts.append("\n")
        elif tag in ("td", "th"):
            if self.parts and not self.parts[-1].endswith(("\n", " ", "\t", "|")):
                self.parts.append(" | ")
        if tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            if href.startswith(("http://", "https://")) and not is_noise_shell_url(href):
                if self._href is not None:
                    self._flush_link()
                self._href = href
                self._link_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer") and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "a" and self._href is not None:
            self._flush_link()
        if tag in ("p", "div", "h1", "h2", "h3", "h4", "li", "blockquote"):
            self.parts.append("\n")

    def _flush_link(self) -> None:
        href = self._href or ""
        txt = "".join(self._link_buf).strip()
        if txt and txt != href:
            self.parts.append(f"{txt} [{href}]")
        elif txt:
            self.parts.append(txt)
        else:
            self.parts.append(f"[{href}]")
        self._href = None
        self._link_buf = []

    def close(self) -> None:
        if self._href is not None:
            self._flush_link()
        super().close()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._href is not None:
            self._link_buf.append(data)
        else:
            self.parts.append(data)


def _dedupe_repeated_body(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    n = len(paras)
    if n >= 4 and n % 2 == 0:
        half = n // 2
        if paras[:half] == paras[half:]:
            return "\n\n".join(paras[:half])
    if n >= 6:
        for split_idx in range(2, n - 2):
            tail_len = n - split_idx
            if (
                tail_len >= 3
                and sum(len(p) for p in paras[split_idx:]) >= 100
                and paras[split_idx:] == paras[split_idx - tail_len : split_idx]
            ):
                return "\n\n".join(paras[:split_idx])
    return text


def preprocess_html_inline_links(content_html: str | None, content_text: str | None) -> str:
    """保留内联超链接文本，清洗导航噪音与对称重复段落。"""
    if content_html and content_html.strip():
        p = _InlineLinkParser()
        p.feed(content_html)
        p.close()
        text = "".join(p.parts)
    else:
        text = content_text or ""

    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return _dedupe_repeated_body(text)


def is_truncated_stub(content_text: str | None, content_source: str | None) -> bool:
    txt = (content_text or "").strip()
    if len(txt) < 80:
        return True
    if content_source == "rss_fallback" and (len(txt) < 160 or txt.endswith(("...", "…"))):
        return True
    tail = txt[-120:].lower()
    if len(txt) < 600 and any(m in tail for m in TRUNCATED_STUB_MARKERS):
        return True
    return False
