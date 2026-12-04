"""祖先归因链增强叶子节点 Embedding 生成与模型/维度元数据锁校验。"""

from __future__ import annotations

import sqlite3

from illa.config import Settings
from illa.db import acquire_lock, open_facts
from illa.llm import embed_texts


def format_contextualized_leaf(
    leaf_speaker: str,
    leaf_content: str,
    relay_ancestors: list[tuple[str, str]],
) -> str:
    """带祖先 relay 场景前缀的叶子文本拼装（严禁拼入订阅源名称防同模板自相似）。"""
    core = f"{leaf_speaker}: {leaf_content}".strip()
    if not relay_ancestors:
        return core
    chain = " -> ".join(
        f"{spk}（{txt[:50]}）" if txt else spk for spk, txt in relay_ancestors
    )
    return f"{chain} -> {core}"


def verify_and_lock_embed_meta(con: sqlite3.Connection, model_id: str, dim: int) -> None:
    """首次落库自动探测并锁定模型与维度；切换模型时同步刷新元数据，同模维度突变更直接拦截。"""
    m_row = con.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
    d_row = con.execute("SELECT value FROM meta WHERE key = 'embed_dim'").fetchone()
    if not m_row or not d_row or m_row["value"] != model_id:
        with con:
            con.execute(
                "INSERT INTO meta(key, value) VALUES ('embed_model', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (model_id,),
            )
            con.execute(
                "INSERT INTO meta(key, value) VALUES ('embed_dim', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(dim),),
            )
        return
    if int(d_row["value"]) != dim:
        raise RuntimeError(f"模型 {model_id} 维度异常变化: 期望 {d_row['value']}, 实际 {dim}")


def build_leaf_texts_for_article(con: sqlite3.Connection, article_id: int) -> list[tuple[int, str, str]]:
    """返回该篇需要计算向量的 [(claim_id, effective_at, text)]。"""
    ing = con.execute("SELECT effective_at FROM ingest_log WHERE article_id = ?", (article_id,)).fetchone()
    if not ing:
        return []
    eff = str(ing["effective_at"])
    rows = con.execute(
        "SELECT id, parent_id, node_role, speaker, content FROM claims WHERE article_id = ? ORDER BY id",
        (article_id,),
    ).fetchall()
    by_id = {int(r["id"]): r for r in rows}

    out: list[tuple[int, str, str]] = []
    for r in rows:
        if r["node_role"] != "leaf":
            continue
        ancestors: list[tuple[str, str]] = []
        pid = r["parent_id"]
        seen: set[int] = set()
        while pid is not None and int(pid) in by_id and int(pid) not in seen:
            seen.add(int(pid))
            pr = by_id[int(pid)]
            if pr["node_role"] == "relay":
                ancestors.append((str(pr["speaker"]), str(pr["content"])))
            pid = pr["parent_id"]
        ancestors.reverse()
        txt = format_contextualized_leaf(str(r["speaker"]), str(r["content"]), ancestors)
        out.append((int(r["id"]), eff, txt))
    return out


def _build_leaf_texts_for_articles(
    con: sqlite3.Connection, article_ids: list[int]
) -> dict[int, list[tuple[int, str, str]]]:
    """批量构建多篇文章的 Contextualized Leaf 文本（2 条 SQL 替代 2N 串行查询）。"""
    if not article_ids:
        return {}
    ph = ",".join("?" for _ in article_ids)
    eff_map = {
        int(r["article_id"]): str(r["effective_at"])
        for r in con.execute(
            f"SELECT article_id, effective_at FROM ingest_log WHERE article_id IN ({ph})",
            article_ids,
        ).fetchall()
    }
    if not eff_map:
        return {}
    rows_by_art: dict[int, list[sqlite3.Row]] = {}
    for r in con.execute(
        f"SELECT id, article_id, parent_id, node_role, speaker, content FROM claims WHERE article_id IN ({ph})",
        article_ids,
    ).fetchall():
        aid = int(r["article_id"])
        if aid in eff_map:
            rows_by_art.setdefault(aid, []).append(r)

    result: dict[int, list[tuple[int, str, str]]] = {}
    for aid, rows in rows_by_art.items():
        eff = eff_map[aid]
        by_id = {int(r["id"]): r for r in rows}
        out: list[tuple[int, str, str]] = []
        for r in rows:
            if r["node_role"] != "leaf":
                continue
            chain: list[str] = []
            cur_pid = r["parent_id"]
            guard = 0
            while cur_pid is not None and cur_pid in by_id and guard < 12:
                parent = by_id[int(cur_pid)]
                if parent["node_role"] != "root":
                    chain.append(f"{parent['speaker']}（{str(parent['content'])[:50]}）")
                cur_pid = parent["parent_id"]
                guard += 1
            chain.reverse()
            leaf_txt = f"{r['speaker']}: {r['content']}"
            txt = " -> ".join(chain + [leaf_txt]) if chain else leaf_txt
            out.append((int(r["id"]), eff, txt))
        if out:
            result[aid] = out
    return result


def embed_missing_for_articles(settings: Settings, con: sqlite3.Connection, article_ids: list[int]) -> int:
    """跨篇合并 Embedding 请求：一次拉齐多篇缺失叶子，满载批处理后单事务落库。"""
    if not settings.embed_api_key or not article_ids:
        return 0
    unique_aids = list(dict.fromkeys(int(a) for a in article_ids))
    ph = ",".join("?" for _ in unique_aids)
    existing = {
        int(r[0])
        for r in con.execute(
            f"SELECT claim_id FROM claim_embeddings WHERE article_id IN ({ph}) AND model_id = ?",
            [*unique_aids, settings.embed_model],
        ).fetchall()
    }
    leaves_by_art = _build_leaf_texts_for_articles(con, unique_aids)
    todo: list[tuple[int, int, str, str]] = []  # (claim_id, article_id, eff, text)
    art_effs: dict[int, str] = {}
    touched_aids: set[int] = set()
    for aid in unique_aids:
        leaf_items = leaves_by_art.get(aid)
        if not leaf_items:
            continue
        art_effs[aid] = leaf_items[0][1]
        for cid, eff, txt in leaf_items:
            if cid not in existing:
                todo.append((cid, aid, eff, txt))
                touched_aids.add(aid)

    if not todo:
        # 复用叶子的文章若 effective_at 发生变更（如重抓补了发布日期），顺手对齐向量时间轴
        if art_effs:
            with con:
                con.executemany(
                    "UPDATE claim_embeddings SET effective_at = ? WHERE article_id = ? AND model_id = ? AND effective_at != ?",
                    [(eff, aid, settings.embed_model, eff) for aid, eff in art_effs.items()],
                )
        return 0

    vecs = embed_texts(settings, [x[3] for x in todo])
    if not vecs:
        return 0
    if len(vecs) != len(todo):
        raise RuntimeError(f"Embedding 返回向量数不匹配: {len(vecs)} != {len(todo)}")
    dim = int(vecs[0].shape[0])
    if settings.embed_dim is not None and dim != settings.embed_dim:
        raise RuntimeError(f"Embedding 实际维度 {dim} 与配置 ILLA_EMBED_DIM={settings.embed_dim} 不符")
    verify_and_lock_embed_meta(con, settings.embed_model, dim)

    with con:
        todo_cids = [cid for cid, _, _, _ in todo]
        live_cids: set[int] = set()
        for i in range(0, len(todo_cids), 400):
            chunk = todo_cids[i : i + 400]
            c_ph = ",".join("?" for _ in chunk)
            live_cids.update(
                int(r[0]) for r in con.execute(f"SELECT id FROM claims WHERE id IN ({c_ph})", chunk).fetchall()
            )
        rows_to_insert = [
            (cid, aid, eff, settings.embed_model, vec.tobytes())
            for (cid, aid, eff, _), vec in zip(todo, vecs)
            if cid in live_cids
        ]
        if rows_to_insert:
            con.executemany(
                """
                INSERT INTO claim_embeddings(claim_id, article_id, effective_at, model_id, vec)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(claim_id) DO UPDATE SET
                    effective_at=excluded.effective_at,
                    model_id=excluded.model_id,
                    vec=excluded.vec
                """,
                rows_to_insert,
            )
        # 对同篇内原本被复用的老叶子同步对齐最新 effective_at，并失效陈旧撞边状态触发补撞
        if art_effs:
            con.executemany(
                "UPDATE claim_embeddings SET effective_at = ? WHERE article_id = ? AND model_id = ? AND effective_at != ?",
                [(eff, aid, settings.embed_model, eff) for aid, eff in art_effs.items()],
            )
        if touched_aids:
            t_list = list(touched_aids)
            t_ph = ",".join("?" for _ in t_list)
            con.execute(f"UPDATE ingest_log SET correlated_hash = NULL WHERE article_id IN ({t_ph})", t_list)
            con.execute(f"DELETE FROM evaluated_pairs WHERE art_a IN ({t_ph}) OR art_b IN ({t_ph})", t_list + t_list)
    return len(todo)


def run_reembed(settings: Settings, *, limit: int | None = None) -> int:
    """按当前活跃 ILLA_EMBED_MODEL 补全或重建向量。"""
    with acquire_lock(settings, "extract"):
        con = open_facts(settings)
        try:
            aids = [
                int(r[0])
                for r in con.execute(
                    """
                    SELECT DISTINCT i.article_id
                    FROM ingest_log i
                    JOIN claims c ON c.article_id = i.article_id AND c.node_role = 'leaf'
                    WHERE i.content_hash IS NOT NULL
                      AND NOT EXISTS (
                        SELECT 1 FROM claim_embeddings e
                        WHERE e.claim_id = c.id AND e.model_id = ?
                      )
                    ORDER BY i.effective_at DESC
                    """,
                    (settings.embed_model,),
                ).fetchall()
            ]
            if limit is not None:
                aids = aids[:limit]
            total = 0
            chunk_size = 30
            for i in range(0, len(aids), chunk_size):
                chunk = aids[i : i + chunk_size]
                try:
                    total += embed_missing_for_articles(settings, con, chunk)
                except Exception as exc:
                    print(f"[reembed][WARN] batch={chunk[:3]}..: {exc}")
            return total
        finally:
            con.close()
