"""事实情报域（Intelligence）集中规则：硬锚点正则、噪音实体与停用词表、说话人拆分、早报关键词等。"""

from __future__ import annotations

import re

# 1. 宽泛高频停用实体（局部低频实体召回通道默认过滤，可由 sources.yaml 的 broad_stop_entities 覆写）
DEFAULT_BROAD_STOP_ENTITIES: frozenset[str] = frozenset({
    "中国", "美国", "日本", "俄罗斯", "欧盟", "德国", "英国", "台湾", "香港", "北京", "上海",
    "AI", "人工智能", "大模型", "OpenAI", "Anthropic", "Google", "Meta", "NVIDIA",
    "Microsoft", "Apple", "Amazon", "GitHub", "Python", "Rust", "Go", "Linux",
    "英伟达", "谷歌", "微软", "苹果", "亚马逊", "特斯拉", "字节跳动", "腾讯", "阿里巴巴", "华为",
})

# 2. 硬锚点（refs.py）：URL 追踪参数、壳路径、泛化路径、公文文号与 CVE 正则
TRACKING_QUERY_KEYS: frozenset[str] = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source",
    "spm", "from", "share",
})
NOISE_URL_PATH_SEGMENTS: tuple[str, ...] = (
    "/login", "/signin", "/signup", "/register", "/subscribe", "/account",
)
GENERIC_URL_PATHS: frozenset[str] = frozenset({
    "blog", "news", "posts", "articles", "about", "home", "index", "index.html",
    "feed", "rss", "login", "signin", "signup", "register", "subscribe", "research",
})

URL_RE = re.compile(r"https?://[^\s\]\)\"\'<>，。；：！？、）】》”’]+", re.IGNORECASE)
DOC_NO_RE = re.compile(r"([\u4e00-\u9fff]{1,8}[〔\[【（(]\d{4}[〕\]】）)]\d+号)")
DOC_NO_BRACKET_NORM_RE = re.compile(r"[〔\[【（(](\d{4})[〕\]】）)]")
DOC_NO_LEAD_PHRASE_RE = re.compile(
    r"^.*(?:依据|根据|按照|依照|落实|贯彻|执行|印发|发布|关于|以及|及其|参见|详见|参照|结合)"
)
DOC_NO_LEAD_CHAR_RE = re.compile(r"^(?:见|及|与|和|由|对|于|按|附)+")
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)

# 3. 事实抽取（extract.py）：时间格式、噪音实体黑名单、并列说话人拆分
ISO_EVENT_TIME_RE = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2}(?:\s\d{2}:\d{2})?)?)?$")

GENERIC_NOISE_ENTITIES: frozenset[str] = frozenset({
    "学生", "有学生", "投诉学生", "教师", "相关教师", "工作人员", "学校工作人员",
    "社区开发者", "网民", "网友", "知情人士", "消息人士", "未具名报道", "未具名消息源",
    "反对者", "部分官员", "随行人员", "随行团队", "研究人员", "研究者", "受访者",
})
GENERIC_NOISE_SUFFIXES: tuple[str, ...] = (
    "工作人员", "研究人员", "研究者", "研究员", "受访者",
    "学生", "教师", "作者", "合作伙伴", "天文学家", "物理学家",
    "网友", "网民", "知情人士", "消息人士", "负责人", "发言人",
)
GENERIC_NOISE_PREFIXES: tuple[str, ...] = ("未具名", "匿名", "若干", "部分", "多名")
GENERIC_DOC_ALIASES: frozenset[str] = frozenset({
    "解释", "条例", "办法", "规定", "决定", "通知", "意见",
    "通报", "方案", "草案", "公告", "声明", "报告", "指南",
})

# 并列说话人拆分：
# - 支持顿号 `、`、`&`、英文 `and`、带空格的 `和`/`与`
# - 支持无空格中文并列：相邻书名号 `》《`、书名号后接 `和`/`与`（如 `《自由时报》和汇流新闻网`）、
#   中文媒体/机构/英文名之间出现 `和`/`与`/`及`（避开 `中华人民共和国`/`和平`/`和谐`/`参与`/`与其` 等常见构词）
_SPEAKER_CONNECTOR_STOP_NAMES: frozenset[str] = frozenset({
    "中华人民共和国", "共和国", "和平", "和谐", "和解", "和谈", "和尚", "和睦",
    "参与", "与其", "与会", "与否",
})
_SPEAKER_SPLIT_PRIMARY_RE = re.compile(
    r"[、&]+|\s+(?:and|和|与|及)\s+|(?<=》)\s*(?=《)|(?<=》)(?:和|与|及)|(?<=[A-Za-z0-9\)）])(?:和|与|及)(?=[\u4e00-\u9fffA-Za-z《])|(?<=[\u4e00-\u9fff])(?:和|与|及)(?=[A-Za-z《])",
    re.IGNORECASE,
)
# 纯中文无书名号并列（如 `凤凰网科技、虎嗅网和TechWeb` 或 `新华社和央视新闻`）：仅在片段本身不像专名构词时触发
_SPEAKER_SPLIT_ZH_CONJ_RE = re.compile(
    r"(?<=[\u4e00-\u9fff]{2})(?:和|与)(?=[\u4e00-\u9fffA-Za-z]{2})"
)


def split_parallel_speakers(speaker: str) -> list[str]:
    """拆分并列说话人/媒体（如 `台湾《联合报》《自由时报》和汇流新闻网`、`凤凰网科技、虎嗅网和TechWeb`）。"""
    raw = (speaker or "").strip()
    if not raw:
        return []
    if any(sw in raw for sw in _SPEAKER_CONNECTOR_STOP_NAMES):
        # 仅按明确标点拆，不按无空格“和/与”拆
        parts = [p.strip() for p in re.split(r"[、&]+|\s+(?:and|和|与|及)\s+", raw, flags=re.IGNORECASE) if p.strip()]
    else:
        stage1 = [p.strip() for p in _SPEAKER_SPLIT_PRIMARY_RE.split(raw) if p.strip()]
        parts: list[str] = []
        for seg in stage1:
            if any(sw in seg for sw in _SPEAKER_CONNECTOR_STOP_NAMES):
                parts.append(seg)
                continue
            sub = [p.strip() for p in _SPEAKER_SPLIT_ZH_CONJ_RE.split(seg) if p.strip()]
            # 只有拆出的每个子段长度 >= 2 且总段数合理时才采纳
            if len(sub) >= 2 and all(len(x) >= 2 for x in sub):
                parts.extend(sub)
            else:
                parts.append(seg)
    # 清理残留地区前缀如 `台湾《联合报》` -> 保留原样或清理孤立书名号
    cleaned: list[str] = []
    for p in parts:
        p2 = p.strip(" ,，;；")
        if p2.startswith("《") and p2.endswith("》") and p2.count("《") == 1:
            p2 = p2[1:-1].strip()
        if p2:
            cleaned.append(p2)
    if len(cleaned) <= 1 or len(cleaned) > 5:
        return [raw]
    return cleaned


# 4. 实体裸词隔离（entities.py）
ANON_ZH_RE = re.compile(r"^[\u4e00-\u9fff]{1,2}(?:某+|先生|女士|小姐|同学|老师)$")
SINGLE_LATIN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,24}$")
RESEARCHER_ANON_RE = re.compile(r"(?:Researcher\s*\d+|受访者\s*\d*)", re.IGNORECASE)
SCOPED_SUFFIX_RE = re.compile(r"\s+\[art#\d+\]$")
AMBIGUOUS_PRODUCT_WORDS: frozenset[str] = frozenset({"dots", "sol", "flow", "feed", "logger", "aria", "nexus"})

# 5. 实体消歧停用词（cleanup.py）
CLEANUP_STOP_KEYS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "from", "into", "new", "app", "api", "sdk",
    "ai", "llm", "ml", "model", "models", "team", "teams", "group", "groups",
    "blog", "news", "research", "lab", "labs", "inc", "corp", "ltd", "llc",
    "bench", "benchmark", "benchmarks", "v1", "v2", "v3", "v4", "pro", "plus",
    "公司", "集团", "团队", "部门", "系统", "平台", "工具", "模型", "研究",
    "报告", "协议", "技术", "项目", "计划", "中心", "学院", "大学", "医院",
})

# 6. 事件聚簇早报/合集识别（events.py）
ROUNDUP_KEYWORDS_LOWER: tuple[str, ...] = tuple(
    k.lower()
    for k in (
        "早报", "晚报", "周报", "周刊", "月刊", "精选", "汇总", "一览",
        "直通部委", "行业大事", "盘点", "要闻", "简讯", "速递", "合集", "大事记",
        "Roundup", "Digest", "Weekly", "Daily", "Newsletter",
    )
)
MULTI_TOPIC_BRANCH_THRESHOLD = 8

# 7. 预测账本（speculations.py）
SPEC_YEAR_RE = re.compile(r"(?:20[2-4]\d)")
SPEC_NEGATION_RE = re.compile(
    r"(不会|不再|取消|否认|暂停|无计划|未计划|不推出|不参与|放弃|停止|not\s+will|won't|will\s+not|cancel|deny|denies|halt)",
    re.IGNORECASE,
)
