"""纯 SQLite 跨库只读检索模块（零重型 ML/爬虫依赖，供 CLI 与极薄 Web 壳共用）。"""

from __future__ import annotations

import sqlite3

from illa.config import Settings
from illa.db import has_attached_facts, open_combined_ro

_BASE_SELECT = """
    SELECT a.id, a.source_id, s.name AS source_name, a.title, a.link,
           a.published_at, a.effective_at, a.is_read, a.is_starred,
           a.summary_human, a.translate_status, a.content_state
    FROM articles a
    JOIN sources s ON s.id = a.source_id
"""


def _escape_like(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_fts5_query(raw: str) -> str:
    tokens = [t.strip() for t in raw.split() if t.strip()]
    if not tokens:
        return ""
    return " ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)


def _build_like_clauses(tokens: list[str], *, include_body: bool = True) -> tuple[str, list[str]]:
    clauses: list[str] = []
    params: list[str] = []
    for tok in tokens:
        like = f"%{_escape_like(tok)}%"
        if include_body:
            clauses.append(
                "(a.title LIKE ? ESCAPE '\\' OR a.content_text LIKE ? ESCAPE '\\' "
                "OR a.translated_html LIKE ? ESCAPE '\\' "
                "OR a.summary_ai LIKE ? ESCAPE '\\' OR a.summary_human LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like, like, like])
        else:
            clauses.append(
                "(a.title LIKE ? ESCAPE '\\' OR a.summary_ai LIKE ? ESCAPE '\\' "
                "OR a.summary_human LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])
    return " AND ".join(clauses), params


def search_articles(
    settings: Settings,
    query: str | None = None,
    *,
    source_id: str | None = None,
    limit: int = 20,
) -> list[dict]:
    if limit <= 0:
        return []
    con = open_combined_ro(settings)
    try:
        has_facts = has_attached_facts(con)
        out: list[dict] = []
        seen_ids: set[int] = set()
        query = (query or "").strip()
        if query:
            tokens = [t.strip() for t in query.split() if t.strip()]
            if not tokens:
                return []
            use_fts = all(len(t) >= 3 for t in tokens)
            fts_failed = False
            if use_fts:
                fts_q = _build_fts5_query(query)
                sql = """
                    SELECT a.id, a.source_id, s.name AS source_name, a.title, a.link,
                           a.published_at, a.effective_at, a.is_read, a.is_starred,
                           a.summary_human, a.translate_status, a.content_state
                    FROM articles_fts f
                    JOIN articles a ON a.id = f.article_id
                    JOIN sources s ON s.id = a.source_id
                    WHERE articles_fts MATCH ?
                """
                params: list = [fts_q]
                if source_id:
                    sql += " AND a.source_id = ?"
                    params.append(source_id)
                sql += " ORDER BY a.effective_at DESC LIMIT ?"
                params.append(limit)
                try:
                    for r in con.execute(sql, params).fetchall():
                        d = dict(r)
                        seen_ids.add(int(d["id"]))
                        out.append(d)
                except sqlite3.OperationalError:
                    fts_failed = True

                # 仅在 FTS 正常执行时对已 --drop-text 移出 FTS 的 pruned 文章补查标题与速览
                if not fts_failed:
                    like_where_pruned, p2 = _build_like_clauses(tokens, include_body=False)
                    sql2 = f"{_BASE_SELECT} WHERE a.content_state = 'pruned' AND {like_where_pruned}"
                    if source_id:
                        sql2 += " AND a.source_id = ?"
                        p2.append(source_id)
                    sql2 += " ORDER BY a.effective_at DESC LIMIT ?"
                    p2.append(limit)
                    for r in con.execute(sql2, p2).fetchall():
                        d = dict(r)
                        if int(d["id"]) not in seen_ids:
                            seen_ids.add(int(d["id"]))
                            out.append(d)

            if not out or fts_failed:
                like_where, p3 = _build_like_clauses(tokens)
                sql3 = f"{_BASE_SELECT} WHERE {like_where}"
                if source_id:
                    sql3 += " AND a.source_id = ?"
                    p3.append(source_id)
                sql3 += " ORDER BY a.effective_at DESC LIMIT ?"
                p3.append(limit)
                out = [dict(r) for r in con.execute(sql3, p3).fetchall()]
            else:
                out.sort(key=lambda x: str(x["effective_at"]), reverse=True)
                out = out[:limit]
        else:
            sql = f"{_BASE_SELECT} WHERE 1=1"
            params = []
            if source_id:
                sql += " AND a.source_id = ?"
                params.append(source_id)
            sql += " ORDER BY a.effective_at DESC LIMIT ?"
            params.append(limit)
            out = [dict(r) for r in con.execute(sql, params).fetchall()]

        if has_facts and out:
            aids = [int(x["id"]) for x in out]
            ph = ",".join("?" for _ in aids)
            cnt_map = {
                int(r["article_id"]): int(r["cnt"])
                for r in con.execute(
                    f"SELECT article_id, COUNT(*) AS cnt FROM facts.claims WHERE article_id IN ({ph}) AND node_role != 'root' GROUP BY article_id",
                    aids,
                ).fetchall()
            }
            for item in out:
                item["claims_count"] = cnt_map.get(int(item["id"]), 0)
        else:
            for item in out:
                item["claims_count"] = 0
        return out
    finally:
        con.close()
