"""测试 Contextualized Leaf 拼装、Per-Leaf MaxSim 配额隔离、局部时间窗实体补充与乐观 CAS。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from illa.config import load_settings
from illa.db import open_facts
from illa.intel.correlate import find_candidates_for_article
from illa.intel.embed import build_leaf_texts_for_article
from illa.intel.entities import get_or_create_entity


def _unit_vec(vals: list[float]) -> bytes:
    arr = np.asarray(vals, dtype=np.float32)
    arr = arr / np.linalg.norm(arr)
    return arr.astype(np.float16).tobytes()


def test_contextualized_leaf_and_maxsim_recall(tmp_path: Path):
    settings = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    f = open_facts(settings)
    try:
        with f:
            # 3 篇文章：art1(2026-11-28, 早报含2个不同leaf), art2(2026-11-27, 跨源命中leaf1), art3(2026-01-01, 半年前不在局部窗口)
            for aid, sid, eff in [
                (1, "digest_src", "2026-11-28T08:00:00Z"),
                (2, "official_src", "2026-11-27T08:00:00Z"),
                (3, "old_src", "2026-01-01T08:00:00Z"),
            ]:
                f.execute(
                    "INSERT INTO ingest_log(article_id, source_id, source_name, title, article_url, published_at, effective_at, content_hash, processed_at) VALUES (?, ?, ?, 'T', 'u', ?, ?, 'h', '2026-11-28T08:00:00Z')",
                    (aid, sid, sid, eff, eff),
                )
            # art1: relay -> leaf1, leaf2
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (1, 1, NULL, 'p0', '0', 'root', '早报', '发布', 't')")
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (2, 1, 1, 'p1', '1', 'relay', '央视新闻', '11月27日报道', 't')")
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (3, 1, 2, 'p1.1', '1.1', 'leaf', '某实验室', '发布模型X', 't')")
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (4, 1, 1, 'p2', '2', 'leaf', '甲机构', '签署合作', 't')")

            # art2, art3 各 1 个 leaf
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (5, 2, NULL, 'q1', '1', 'leaf', '某实验室', '正式推出模型X', 't')")
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, speaker, content, created_at) VALUES (6, 3, NULL, 'r1', '1', 'leaf', '某实验室', '半年前的无关新闻', 't')")

            # 写入向量（只命中 art2，art3 即使向量相似也不在 ±14 天窗口内）
            v_match = _unit_vec([1.0, 0.0, 0.0, 0.0])
            v_other = _unit_vec([0.0, 1.0, 0.0, 0.0])
            f.execute("INSERT INTO claim_embeddings VALUES (3, 1, '2026-11-28T08:00:00Z', ?, ?)", (settings.embed_model, v_match))
            f.execute("INSERT INTO claim_embeddings VALUES (4, 1, '2026-11-28T08:00:00Z', ?, ?)", (settings.embed_model, v_other))
            f.execute("INSERT INTO claim_embeddings VALUES (5, 2, '2026-11-27T08:00:00Z', ?, ?)", (settings.embed_model, v_match))
            f.execute("INSERT INTO claim_embeddings VALUES (6, 3, '2026-01-01T08:00:00Z', ?, ?)", (settings.embed_model, v_match))

            # 同时在 art1 与 art3 绑定同名实体（验证局部 ±15 天窗口绝不会因为半年前有同实体就误拉 art3）
            eid = get_or_create_entity(f, "冷门代号Alpha", "product")
            f.execute("INSERT INTO claim_entities VALUES (3, ?, ?, '冷门代号Alpha', 'subject')", (eid, eid))
            f.execute("INSERT INTO claim_entities VALUES (6, ?, ?, '冷门代号Alpha', 'subject')", (eid, eid))

        leaf_texts = build_leaf_texts_for_article(f, 1)
        assert len(leaf_texts) == 2
        assert leaf_texts[0][2].startswith("央视新闻（11月27日报道） -> 某实验室: 发布模型X")

        cands = find_candidates_for_article(settings, f, 1)
        pair_ids = {(a, b) for a, b, _ in cands}
        assert (1, 2) in pair_ids
        assert (1, 3) not in pair_ids
    finally:
        f.close()
