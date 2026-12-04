"""通用长文按段落智能分段工具（供双速览、事实抽取、预测抽取共用，避免硬截断或中段挖空）。"""

from __future__ import annotations

import re

_PARA_SPLIT_RE = re.compile(r"\n{2,}")


def split_text_chunks(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int = 400,
) -> list[str]:
    """按段落边界将超长文本切分为多个片段；短文原样返回单元素列表。

    规则：
    1. len(text) <= max_chars 时直接返回 [text]；
    2. 优先按双换行段落聚合，单段超长时再按单换行或字符边界切分；
    3. 相邻分块保留尾部 overlap_chars（不超过 max_chars // 4）上下文，降低跨块断句漏抽风险。
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(500, int(max_chars))
    if len(cleaned) <= limit:
        return [cleaned]

    eff_overlap = max(0, min(int(overlap_chars), limit // 4))

    raw_paras = [p.strip() for p in _PARA_SPLIT_RE.split(cleaned) if p.strip()]
    units: list[str] = []
    for p in raw_paras:
        if len(p) <= limit:
            units.append(p)
            continue
        # 单段超长：先按单换行拆，仍超长则按硬窗口拆
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        for ln in lines:
            if len(ln) <= limit:
                units.append(ln)
            else:
                step = max(1, limit - eff_overlap)
                for start in range(0, len(ln), step):
                    piece = ln[start : start + limit].strip()
                    if piece:
                        units.append(piece)
                    if start + limit >= len(ln):
                        break

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for u in units:
        add_len = len(u) + (2 if cur else 0)
        if cur and cur_len + add_len > limit:
            chunk_str = "\n\n".join(cur)
            chunks.append(chunk_str)
            # 从上一块末尾回溯保留 overlap 段落（或尾部切片）
            if eff_overlap > 0:
                tail_paras: list[str] = []
                tail_len = 0
                for prev in reversed(cur):
                    if tail_len + len(prev) + (2 if tail_paras else 0) <= eff_overlap:
                        tail_paras.append(prev)
                        tail_len += len(prev) + (2 if len(tail_paras) > 1 else 0)
                    else:
                        break
                tail_paras.reverse()
                if not tail_paras and cur:
                    # 末尾单段超长时截取尾部并在句号/换行边界对齐，杜绝 0 字重叠断链
                    raw_tail = cur[-1][-eff_overlap:]
                    m_boundary = re.search(r"[。！？.!?\n]+\s*", raw_tail)
                    if m_boundary and 0 < m_boundary.end() < len(raw_tail) - 40:
                        raw_tail = raw_tail[m_boundary.end() :].strip()
                    if raw_tail:
                        tail_paras = [raw_tail]
                cur = tail_paras
                cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1) * 2
            else:
                cur = []
                cur_len = 0
            # 如果 overlap + 当前段仍超过 limit，放弃 overlap 直接放当前段
            if cur and cur_len + 2 + len(u) > limit:
                cur = []
                cur_len = 0
        cur.append(u)
        cur_len += len(u) + (2 if len(cur) > 1 else 0)

    if cur:
        last_chunk = "\n\n".join(cur)
        if not chunks or last_chunk != chunks[-1]:
            chunks.append(last_chunk)
    return chunks
