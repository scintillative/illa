"""采集与清洗域（Ingest）集中规则：HTML 消毒白名单、截断导语检测、媒体补捞正则。"""

from __future__ import annotations

import re

MIN_CONTENT_CHARS = 300
MEDIA_FALLBACK_MAX_CHARS = 1500
USER_AGENT = "Mozilla/5.0 (compatible; IllaCollector/1.0)"
FALLBACK_USER_AGENT = "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)"

# HTML 消毒白名单（供 nh3 使用）
ALLOWED_TAGS: frozenset[str] = frozenset({
    "p", "div", "section", "article", "a", "strong", "em", "b", "i", "u", "sup", "sub",
    "ul", "ol", "li", "dl", "dt", "dd", "blockquote",
    "code", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr",
    "img", "figure", "figcaption", "table", "thead", "tbody", "tr", "th", "td",
})
ALLOWED_ATTRS: dict[str, set[str]] = {
    "a": {"href", "title", "rel", "target"},
    "img": {"src", "alt"},
}
# 需要连同内部文本一并移除的不可见/交互/矢量标签
CLEAN_CONTENT_TAGS: frozenset[str] = frozenset({
    "script", "style", "noscript", "template",
    "svg", "math", "iframe", "select", "option", "button", "textarea",
})
ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https", "mailto", "tel"})
MAX_DATA_IMAGE_CHARS = 350_000
SAFE_DATA_IMAGE_RE = re.compile(
    r"^data:image/(?:png|jpe?g|webp|gif|avif);base64,[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)

BLOCK_BREAK_TAGS: frozenset[str] = frozenset({
    "p", "div", "li", "dl", "dt", "dd", "blockquote", "pre", "figure", "figcaption",
    "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article",
})

# 短页视频 / PDF 补捞正则
YOUTUBE_ID_RE = re.compile(
    r"(?:https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?v=|embed/|shorts/)|youtube-nocookie\.com/embed/|youtu\.be/)|https?://i\d*\.ytimg\.com/vi/)([A-Za-z0-9_-]{11})"
)
VIMEO_ID_RE = re.compile(r"https?://player\.vimeo\.com/video/(\d+)")
VIDEO_TAG_RE = re.compile(r"<(?:video|source)\b[^<>]{0,2048}\bsrc=[\"'](https?://[^\"']+)[\"']", re.IGNORECASE)
OG_VIDEO_RE = re.compile(
    r"<meta\b[^<>]{1,2048}property=[\"']og:video(?::secure_url)?[\"'][^<>]{1,2048}content=[\"'](https?://[^\"']+)[\"']",
    re.IGNORECASE,
)
PDF_LINK_RE = re.compile(r"<a\b[^<>]{0,2048}\bhref=[\"'](https?://[^\"']+\.pdf(?:\?[^\"']*)?)[\"']", re.IGNORECASE)
META_REFRESH_RE = re.compile(
    r"<meta\b[^<>]{1,2048}http-equiv=[\"']refresh[\"'][^<>]{1,2048}content=[\"']\d+\s*;\s*url=([^\"'>\s]+)",
    re.IGNORECASE,
)

# 截断导语尾巴检测（覆盖中英文常见“阅读全文 / Read more”提示）
TEASER_TAIL_PATTERNS: tuple[str, ...] = (
    # 英文
    r"Read\s+full\s+article(?:\s+Comments)?",
    r"Continue\s+reading",
    r"Read\s+more",
    r"Claim\s+my\s+free\s+post",
    r"View\s+original(?:\s+post)?",
    # 中文
    r"(?:点击)?阅读全文",
    r"(?:点击)?查看原文",
    r"(?:点击)?查看全文",
    r"(?:点击)?展开全文",
    r"继续阅读(?:全文)?",
    r"阅读更多",
    r"全文阅读",
)
TEASER_TAIL_RE = re.compile(
    r"(?:" + "|".join(TEASER_TAIL_PATTERNS) + r")[\s.…·>»→]*$",
    re.IGNORECASE,
)

# 短残篇截断提示词（用于 is_truncated_stub 尾部检测）
TRUNCATED_STUB_MARKERS: tuple[str, ...] = (
    "read more",
    "read full article",
    "continue reading",
    "claim my free post",
    "阅读全文",
    "查看原文",
    "查看全文",
    "展开全文",
    "继续阅读",
    "阅读更多",
)

HAN_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
WS_RE = re.compile(r"[ \t\r\f\v]+")
BULLET_NL_RE = re.compile(r"(?m)^-\n+")
MULTI_NL_RE = re.compile(r"\n{3,}")
YT_EMBED_RE = re.compile(r"youtube(?:-nocookie)?\.com/embed/", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^<>]{1,2048}>")
