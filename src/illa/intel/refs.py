"""硬锚点提取与 URL/文号/CVE 归一化。"""

from __future__ import annotations

import re
import urllib.parse

from illa.rules.intel import (
    CVE_RE,
    DOC_NO_BRACKET_NORM_RE as _DOC_NO_BRACKET_NORM_RE,
    DOC_NO_LEAD_CHAR_RE as _DOC_NO_LEAD_CHAR_RE,
    DOC_NO_LEAD_PHRASE_RE as _DOC_NO_LEAD_PHRASE_RE,
    DOC_NO_RE,
    GENERIC_URL_PATHS,
    NOISE_URL_PATH_SEGMENTS,
    TRACKING_QUERY_KEYS,
    URL_RE,
)


def _strip_trailing_url_punct(val: str) -> str:
    s = val.strip().rstrip(".,;:!?]}>\"'，。；：！？）】》”’")
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
    return s


def is_noise_shell_url(href: str) -> bool:
    low_path = urllib.parse.urlsplit(href).path.lower().rstrip("/")
    if not low_path:
        return False
    segs = set(low_path.split("/"))
    return any(s.lstrip("/") in segs for s in NOISE_URL_PATH_SEGMENTS)


def normalize_ref(ref_type: str, raw_value: str) -> str:
    val = (raw_value or "").strip()
    if not val:
        return ""
    if ref_type == "url":
        val = _strip_trailing_url_punct(val)
        if not val:
            return ""
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", val):
            if "." in val.split("/", 1)[0]:
                val = "https://" + val
            else:
                return ""
        parsed = urllib.parse.urlsplit(val)
        host = parsed.netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        if host in ("twitter.com", "mobile.twitter.com", "m.twitter.com"):
            host = "x.com"
        path = parsed.path.rstrip("/") or ""
        q_pairs = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_KEYS and not k.lower().startswith("utm_")
        ]
        query = urllib.parse.urlencode(sorted(q_pairs))
        out = f"{host}{path}"
        if query:
            out += f"?{query}"
        return out
    if ref_type == "doc_no":
        s = re.sub(r"\s+", "", val)
        s = _DOC_NO_BRACKET_NORM_RE.sub(r"〔\1〕", s)
        prefix, sep, rest = s.partition("〔")
        if sep and prefix:
            stripped = _DOC_NO_LEAD_PHRASE_RE.sub("", prefix)
            if stripped:
                prefix = stripped
            stripped2 = _DOC_NO_LEAD_CHAR_RE.sub("", prefix)
            if stripped2:
                prefix = stripped2
            s = f"{prefix}{sep}{rest}"
        return s
    if ref_type == "cve":
        return val.upper()
    return val


def is_specific_ref(ref_type: str, ref_value: str) -> bool:
    if ref_type == "repo_release":
        return "/" in ref_value and len(ref_value.strip()) >= 6
    if ref_type != "url":
        return bool(ref_value)
    if "/" not in ref_value:
        # 允许根路径带有效查询参数（如 example.com?p=12345）
        if "?" in ref_value:
            host, q = ref_value.split("?", 1)
            return "." in host and len(q.strip()) >= 3
        return False
    host, path = ref_value.split("/", 1)
    if "." not in host:
        return False
    path_clean = path.strip("/")
    if len(path_clean) < 4:
        return False
    if path_clean.lower() in GENERIC_URL_PATHS:
        return False
    if host in ("x.com", "github.com", "huggingface.co") and "/" not in path_clean:
        return False
    return True


def extract_regex_refs(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in URL_RE.findall(text):
        if is_noise_shell_url(m):
            continue
        nv = normalize_ref("url", m)
        if nv and ("url", nv) not in seen:
            seen.add(("url", nv))
            found.append(("url", nv))
    for m in DOC_NO_RE.findall(text):
        nv = normalize_ref("doc_no", m)
        if nv and ("doc_no", nv) not in seen:
            seen.add(("doc_no", nv))
            found.append(("doc_no", nv))
    for m in CVE_RE.findall(text):
        nv = normalize_ref("cve", m)
        if nv and ("cve", nv) not in seen:
            seen.add(("cve", nv))
            found.append(("cve", nv))
    return found
