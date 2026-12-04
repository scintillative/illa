"""测试双库、双时间轴分流、prune 列级瘦身防误删与软合并森林。"""

from __future__ import annotations

from pathlib import Path

from illa.config import load_settings
from illa.db import compute_effective_at, open_content, open_facts
from illa.intel.entities import get_or_create_entity, merge_entity_into, resolve_root_entity
from illa.intel.query import format_article_detail, prune_content, purge_article_hard


def test_bitemporal_split():
    # live 正常延迟内保留 published_at
    assert compute_effective_at("2026-11-28T10:00:00Z", "2026-11-28T12:00:00Z", "live", "daily") == "2026-11-28T10:00:00Z"
    # live 未来脏时钟（> first_seen + 2h）截断到 first_seen_at
    assert compute_effective_at("2026-12-05T10:00:00Z", "2026-11-28T12:00:00Z", "live", "daily") == "2026-11-28T12:00:00Z"
    # live 超过周期容忍度（疑似回填伪造早发）取 first_seen_at
    assert compute_effective_at("2026-01-01T10:00:00Z", "2026-11-28T12:00:00Z", "live", "daily") == "2026-11-28T12:00:00Z"
    # backfill 强制保留原 published_at，绝不向导入日坍缩
    assert compute_effective_at("2025-05-01T08:00:00Z", None, "backfill", "daily") == "2025-05-01T08:00:00Z"


def test_prune_and_independent_facts(tmp_path: Path):
    settings = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    c = open_content(settings)
    f = open_facts(settings)
    try:
        with c:
            c.execute(
                "INSERT INTO sources(id, name, kind, url, created_at, updated_at) VALUES ('s1', '测试源', 'rss', 'https://example.com/rss', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z')"
            )
            c.execute(
                """
                INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, ingest_mode, content_state, published_at, effective_at, is_starred, created_at)
                VALUES
                  (1, 's1', 'g1', '已抽事实老文章', 'https://example.com/1', '<p>HTML内容</p>', '这是保留的纯文本内容足够长超过八十字符用于测试瘦身与独立留存。', 'h1', 'live', 'full', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z', 0, '2025-01-01T00:00:00Z'),
                  (2, 's1', 'g2', '未抽事实老文章', 'https://example.com/2', '<p>HTML2</p>', '尚未抽取事实的文章纯文本不能被误标为pruned。', 'h2', 'live', 'full', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z', 0, '2025-01-01T00:00:00Z'),
                  (3, 's1', 'g3', '收藏老文章', 'https://example.com/3', '<p>HTML3</p>', '收藏文章必须跳过瘦身。', 'h3', 'live', 'full', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z', 1, '2025-01-01T00:00:00Z')
                """
            )
        with f:
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, content_hash, processed_at)
                VALUES (1, 's1', '测试源', 'media_or_aggregator', '已抽事实老文章', 'https://example.com/1', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z', 'h1', '2025-01-01T00:00:00Z')
                """
            )
            f.execute(
                """
                INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at)
                VALUES (10, 1, NULL, 'pk', '0', 'root', 1, '测试源', '发布文章', '2025-01-01T00:00:00Z')
                """
            )
    finally:
        c.close()
        f.close()

    # 默认瘦身：清空 HTML，但保留 content_text 与 content_state='full'
    cnt1 = prune_content(settings, before_days=30, drop_text=False)
    assert cnt1 == 2  # 文章 1 和 2，跳过收藏 3
    c_ro = open_content(settings, readonly=True)
    r1 = c_ro.execute("SELECT content_html, content_text, content_state FROM articles WHERE id = 1").fetchone()
    assert r1["content_html"] is None and r1["content_text"] is not None and r1["content_state"] == "full"
    c_ro.close()

    # --drop-text 瘦身：仅清空已入 facts.db 的文章 1，不误清未抽取的文章 2；facts.db 事实仍完整可读
    cnt2 = prune_content(settings, before_days=30, drop_text=True)
    assert cnt2 == 1
    c_ro = open_content(settings, readonly=True)
    assert c_ro.execute("SELECT content_state, content_text FROM articles WHERE id = 1").fetchone()["content_state"] == "pruned"
    assert c_ro.execute("SELECT content_state, content_text FROM articles WHERE id = 2").fetchone()["content_state"] == "full"
    c_ro.close()

    detail = format_article_detail(settings, 1)
    assert "发布文章" in detail

    # 硬删文章 2 必须写入墓碑
    assert purge_article_hard(settings, 2) is True
    c_ro = open_content(settings, readonly=True)
    assert c_ro.execute("SELECT 1 FROM ignored_items WHERE source_id='s1' AND item_key='g2'").fetchone() is not None
    c_ro.close()


def test_soft_merge_forest(tmp_path: Path):
    settings = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    f = open_facts(settings)
    try:
        with f:
            f.execute(
                "INSERT INTO ingest_log(article_id, source_id, source_name, title, article_url, published_at, effective_at, content_hash, correlated_hash, processed_at) VALUES (1, 's1', '源1', 'T1', 'u1', '2026-05-01T00:00:00Z', '2026-05-01T00:00:00Z', 'h1', 'h1', '2026-05-01T00:00:00Z')"
            )
            f.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, 1, NULL, 'p', '1', 'leaf', 0, 'X', 'fact', '2026-05-01T00:00:00Z')"
            )
            e1 = get_or_create_entity(f, "稀宇科技", "org")
            e2 = get_or_create_entity(f, "MiniMax", "org")
            e3 = get_or_create_entity(f, "MiniMax Inc", "org")
            f.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (1, ?, ?, '稀宇科技', 'subject')", (e1, e1))

        info = merge_entity_into(f, e1, e2, source="cleanup_agent")
        assert info["affected_articles"] == [1]
        merge_entity_into(f, e2, e3, source="cleanup_agent")

        # 根实体应指向 e3，活跃指针在 e3，initial_entity_id 仍保持 e1，且 correlated_hash 被置空触发补撞
        assert resolve_root_entity(f, e1) == e3
        ce = f.execute("SELECT entity_id, initial_entity_id FROM claim_entities WHERE claim_id = 1").fetchone()
        assert ce["entity_id"] == e3 and ce["initial_entity_id"] == e1
        assert f.execute("SELECT correlated_hash FROM ingest_log WHERE article_id = 1").fetchone()["correlated_hash"] is None
        old_row = f.execute("SELECT merged_into_id, merged_effective_at FROM entities WHERE id = ?", (e1,)).fetchone()
        assert old_row["merged_into_id"] == e2 and old_row["merged_effective_at"] == "2026-05-01T00:00:00Z"
    finally:
        f.close()
