"""测试完整归因路径 path_key 原位复用、人工锁边留存与 publisher_mode 一手校验。"""

from __future__ import annotations

from pathlib import Path

from illa.config import load_settings
from illa.db import open_content, open_facts
from illa.intel.entities import get_or_create_entity
from illa.intel.extract import _save_extracted_article
from illa.intel.query import add_manual_edge


def test_path_key_reuse_and_locked_edge_preserved(tmp_path: Path):
    settings = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    c = open_content(settings)
    f = open_facts(settings)
    try:
        with f:
            other_org = get_or_create_entity(f, "Anthropic", "org")
            f.execute("INSERT INTO source_entities(source_id, entity_id) VALUES ('other_src', ?)", (other_org,))
            self_org = get_or_create_entity(f, "OpenAI", "org")
            f.execute("INSERT INTO source_entities(source_id, entity_id) VALUES ('self_src', ?)", (self_org,))

        art = {
            "id": 100,
            "source_id": "self_src",
            "source_name": "OpenAI News",
            "publisher_mode": "self_published",
            "title": "Test Release",
            "link": "https://openai.com/news/test",
            "published_at": "2026-11-28T10:00:00Z",
            "first_seen_at": "2026-11-28T10:05:00Z",
            "effective_at": "2026-11-28T10:00:00Z",
            "ingest_mode": "live",
        }
        nodes_v1 = [
            {
                "node_code": "1", "effective_code": "1", "parent_code": "0", "effective_role": "leaf",
                "is_firsthand": 1, "speaker": "OpenAI", "speaker_type": "org",
                "content": "OpenAI 发布测试版本 1.0。", "entities": [], "refs": [],
            },
            {
                "node_code": "2", "effective_code": "2", "parent_code": "0", "effective_role": "leaf",
                "is_firsthand": 1, "speaker": "Anthropic", "speaker_type": "org",
                "content": "Anthropic 发布了某竞品。", "entities": [], "refs": [],
            },
        ]
        _save_extracted_article(settings, f, art, "cleaned", "h_v1", nodes_v1)

        rows_v1 = f.execute("SELECT id, speaker, is_firsthand FROM claims WHERE article_id=100 AND node_role='leaf' ORDER BY id").fetchall()
        assert len(rows_v1) == 2
        id_keep, id_drop = int(rows_v1[0]["id"]), int(rows_v1[1]["id"])
        # self_published 里他源官方主体发言被压回 0
        assert int(rows_v1[0]["is_firsthand"]) == 1
        assert int(rows_v1[1]["is_firsthand"]) == 0

        # 挂一条人工锁边到即将被删掉的 id_drop
        edge_id = add_manual_edge(settings, id_keep, id_drop, "corroborates", "人工锁定测试边")

        # 模拟重抽 v2：第 1 条路径未变，第 2 条正文修改
        nodes_v2 = [
            nodes_v1[0],
            {
                "node_code": "2", "effective_code": "2", "parent_code": "0", "effective_role": "leaf",
                "is_firsthand": 1, "speaker": "Anthropic", "speaker_type": "org",
                "content": "Anthropic 更新了该竞品数据。", "entities": [], "refs": [],
            },
        ]
        _save_extracted_article(settings, f, art, "cleaned2", "h_v2", nodes_v2)

        rows_v2 = f.execute("SELECT id, content FROM claims WHERE article_id=100 AND node_role='leaf' ORDER BY id").fetchall()
        assert int(rows_v2[0]["id"]) == id_keep  # 完整路径命中，原位复用 ID！
        assert int(rows_v2[1]["id"]) != id_drop

        # 人工锁边仍留存在库内且带引语快照，to_claim_id 已安全置 NULL
        rel = f.execute("SELECT from_claim_id, to_claim_id, to_quote, locked FROM claim_relations WHERE id=?", (edge_id,)).fetchone()
        assert rel["from_claim_id"] == id_keep and rel["to_claim_id"] is None and "竞品" in rel["to_quote"] and rel["locked"] == 1
    finally:
        c.close()
        f.close()
