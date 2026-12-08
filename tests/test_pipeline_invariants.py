from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from datetime import timedelta

from illa.config import load_settings, now_utc, now_utc_iso
from illa.db import open_content, open_facts
from illa.http_safe import is_public_ip, is_safe_public_url
from illa.ingest.clean import sha256_text
from illa.ingest.collector import _text_edit_distance
from illa.intel.correlate import _compute_edge_effective_at, run_correlate
from illa.intel.entities import get_or_create_entity, merge_entity_into
from illa.intel.extract import _save_extracted_article, run_extract
from illa.intel.query import prune_content, search_articles
from illa.intel.refs import extract_regex_refs
from illa.llm import parse_json_lenient
from illa.reader.translate import run_translate, translate_html


def _make_settings(tmp_path: Path):
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    return dataclasses.replace(s, llm_api_key="test-key")


def test_http_safe_blocks_cgnat_tailscale() -> None:
    assert not is_public_ip("100.64.0.1")
    assert not is_public_ip("100.100.100.100")
    assert not is_public_ip("::ffff:100.64.0.1")
    assert not is_public_ip("127.0.0.1")
    assert is_public_ip("8.8.8.8")
    assert not is_safe_public_url("http://100.64.0.5/secret")


def test_extract_pagination_no_starvation(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    c = open_content(s)
    f = open_facts(s)
    base_now = now_utc()
    with c:
        c.execute(
            "INSERT INTO sources(id, name, kind, url, publisher_mode, created_at, updated_at) VALUES ('s1', 'Src1', 'rss', 'https://example.com/rss', 'media_or_aggregator', ?, ?)",
            (now_utc_iso(), now_utc_iso()),
        )
        # 插入 75 篇，前 74 篇较新且已在 ingest_log 抽完，第 75 篇较老且未抽（窗口内回拉队列）
        for idx in range(1, 76):
            eff = (base_now - timedelta(hours=idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            body = f"Article body number {idx} with enough length for extraction testing and validation." * 2
            c.execute(
                """
                INSERT INTO articles(id, source_id, guid, title, link, content_text, content_source, content_hash, ingest_mode, content_state, published_at, effective_at, created_at)
                VALUES (?, 's1', ?, ?, ?, ?, 'rss', ?, 'backfill', 'full', ?, ?, ?)
                """,
                (idx, f"g{idx}", f"Title {idx}", f"https://example.com/{idx}", body, sha256_text(body), eff, eff, now_utc_iso()),
            )
    with f:
        ext_id = f"{s.extract_model}:v2.2"
        for idx in range(1, 75):
            body = f"Article body number {idx} with enough length for extraction testing and validation." * 2
            eff = (base_now - timedelta(hours=idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, 's1', 'Src1', 'media_or_aggregator', ?, ?, ?, ?, 'backfill', ?, ?, ?)
                """,
                (idx, f"Title {idx}", f"https://example.com/{idx}", eff, eff, sha256_text(body), ext_id, eff),
            )
    c.close()
    f.close()

    def fake_chat(_settings, messages, **_kwargs):
        return (
            {
                "nodes": [
                    {
                        "node_code": "1",
                        "parent_code": "0",
                        "node_role": "leaf",
                        "is_firsthand": 0,
                        "speaker": "Src1",
                        "speaker_type": "org",
                        "event_time": None,
                        "content": f"Fact extracted from {messages[1]['content'][:20]}",
                    }
                ]
            },
            {},
        )

    with patch("illa.intel.extract.chat_json", side_effect=fake_chat):
        done = run_extract(s, limit=5, workers=1)
    assert done == [75]


def test_correlate_failed_pair_keeps_correlated_hash_null(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        for aid, url in ((1, "https://example.com/shared-ref"), (2, "https://example.com/shared-ref")):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, correlated_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, ?, ?, 'live', ?, NULL, 'm', ?)
                """,
                (aid, f"s{aid}", f"S{aid}", f"T{aid}", f"https://s{aid}.com/{aid}", now_ts, now_ts, f"hash-{aid}", now_ts),
            )
            cur = f.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, ?, '1', 'leaf', 0, 'Spk', ?, ?)",
                (aid, f"pk-{aid}", f"Claim {aid}", now_ts),
            )
            f.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, 'url', 'example.com/shared-ref')",
                (aid, int(cur.lastrowid or 0)),
            )
    f.close()

    with patch("illa.intel.correlate.chat_json", side_effect=RuntimeError("LLM timeout")):
        run_correlate(s, limit=10, workers=1)

    f = open_facts(s, readonly=True)
    rows = f.execute("SELECT article_id, correlated_hash FROM ingest_log ORDER BY article_id").fetchall()
    f.close()
    assert all(r["correlated_hash"] is None for r in rows)


def test_correlate_cas_skip_prevents_dirty_mark(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        for aid in (1, 2):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, correlated_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, ?, ?, 'live', ?, NULL, 'm', ?)
                """,
                (aid, f"s{aid}", f"S{aid}", f"T{aid}", f"https://s{aid}.com/{aid}", now_ts, now_ts, f"hash-{aid}", now_ts),
            )
            cur = f.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, ?, '1', 'leaf', 0, 'Spk', ?, ?)",
                (aid, f"pk-{aid}", f"Claim {aid}", now_ts),
            )
            f.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, 'url', 'example.com/shared-cas')",
                (aid, int(cur.lastrowid or 0)),
            )
    f.close()

    def mutate_during_llm(*_args, **_kwargs):
        f2 = open_facts(s)
        with f2:
            f2.execute("UPDATE ingest_log SET content_hash='hash-1-updated' WHERE article_id=1")
        f2.close()
        return {"relations": []}, {}

    with patch("illa.intel.correlate.chat_json", side_effect=mutate_during_llm):
        run_correlate(s, limit=10, workers=1)

    f3 = open_facts(s, readonly=True)
    rows = f3.execute("SELECT article_id, correlated_hash FROM ingest_log ORDER BY article_id").fetchall()
    f3.close()
    assert all(r["correlated_hash"] is None for r in rows)


def test_reextract_parent_is_firsthand_change_does_not_cascade_wipe_child(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    f = open_facts(s)
    art = {
        "id": 10,
        "source_id": "src_a",
        "source_name": "OrgA",
        "publisher_mode": "hosted_multi_author",
        "title": "Test Tree",
        "link": "https://orga.com/p1",
        "published_at": "2026-11-28T00:00:00Z",
        "first_seen_at": "2026-11-28T00:00:00Z",
        "effective_at": "2026-11-28T00:00:00Z",
        "ingest_mode": "live",
    }
    nodes_v1 = [
        {"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "relay", "is_firsthand": 0, "speaker": "Reporter", "speaker_type": "person", "event_time": None, "content": "Reported statement"},
        {"node_code": "1.1", "parent_code": "1", "effective_code": "1.1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Alice", "speaker_type": "person", "event_time": "2026-11-28", "content": "Alice announced v1"},
        {"node_code": "1.2", "parent_code": "1", "effective_code": "1.2", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Alice", "speaker_type": "person", "event_time": "2026-11-28", "content": "Alice announced v1"},
    ]
    _save_extracted_article(s, f, art, "text1", "h1", nodes_v1)

    # 重抽时父节点 is_firsthand 由 0 变为 1（旧节点 id 将被 DELETE），子节点 content 没变但必须换新 parent_id 或重建而不被级联删空！
    nodes_v2 = [
        {"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "relay", "is_firsthand": 1, "speaker": "Reporter", "speaker_type": "person", "event_time": None, "content": "Reported statement"},
        {"node_code": "1.1", "parent_code": "1", "effective_code": "1.1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Alice", "speaker_type": "person", "event_time": "2026-11-28", "content": "Alice announced v1"},
        {"node_code": "1.2", "parent_code": "1", "effective_code": "1.2", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Alice", "speaker_type": "person", "event_time": "2026-11-28", "content": "Alice announced v1"},
    ]
    _save_extracted_article(s, f, art, "text2", "h2", nodes_v2)

    rows = f.execute("SELECT id, node_role, parent_id FROM claims WHERE article_id = 10 ORDER BY id").fetchall()
    f.close()
    roles = [r["node_role"] for r in rows]
    assert roles.count("root") == 1
    assert roles.count("relay") == 1
    assert roles.count("leaf") == 2


def test_edge_effective_at_follows_initial_entity_merge_chain(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    f = open_facts(s)
    with f:
        e1 = get_or_create_entity(f, "Entity One", "org")
        e2 = get_or_create_entity(f, "Entity Two", "org")
        e3 = get_or_create_entity(f, "Entity Three", "org")
        for aid in (1, 2):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, 's', 'S', 'media_or_aggregator', 'T', 'https://a.com', '2026-10-01T00:00:00Z', '2026-10-01T00:00:00Z', 'live', 'h', 'm', '2026-10-01T00:00:00Z')
                """,
                (aid,),
            )
            cur = f.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, ?, '1', 'leaf', 0, 'S', 'C', '2026-10-01T00:00:00Z')",
                (aid, f"p{aid}"),
            )
            eid = e1 if aid == 1 else e2
            f.execute(
                "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'X', 'subject')",
                (int(cur.lastrowid or 0), eid, eid),
            )
    # 先合并 e1 -> e2（设一未来时间），再合并 e2 -> e3（设更晚时间）；模拟 e1/e2 的 claim_entities.entity_id 现全指 e3
    merge_entity_into(f, e1, e2, source="manual")
    merge_entity_into(f, e2, e3, source="manual")
    with f:
        f.execute("UPDATE entities SET merged_effective_at = '2026-12-05T00:00:00Z' WHERE id = ?", (e1,))
        f.execute("UPDATE entities SET merged_effective_at = '2026-12-10T00:00:00Z' WHERE id = ?", (e2,))

    eff = _compute_edge_effective_at(f, 1, 2, "2026-10-01T00:00:00Z", "2026-10-01T00:00:00Z")
    f.close()
    assert eff == "2026-12-10T00:00:00Z"


def test_self_published_domain_and_speaker_epistemology(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    f = open_facts(s)
    with f:
        eid_self = get_or_create_entity(f, "Go Team", "org", source="official_seed", official_domains=["go.dev"])
        eid_other = get_or_create_entity(f, "OpenAI", "org", source="official_seed", official_domains=["openai.com"])
        f.execute("INSERT INTO source_entities(source_id, entity_id, role) VALUES ('go_blog', ?, 'official')", (eid_self,))
        f.execute("INSERT INTO source_entities(source_id, entity_id, role) VALUES ('openai_blog', ?, 'official')", (eid_other,))

    art_bad_domain = {
        "id": 1,
        "source_id": "go_blog",
        "source_name": "Go Team",
        "publisher_mode": "self_published",
        "official_domains": json.dumps(["go.dev"]),
        "title": "Offsite mirror",
        "link": "https://mirror.random.org/post",
        "published_at": "2026-11-28T00:00:00Z",
        "effective_at": "2026-11-28T00:00:00Z",
    }
    nodes = [
        {"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Go Team", "speaker_type": "org", "event_time": None, "content": "Released Go 1.25"},
    ]
    _save_extracted_article(s, f, art_bad_domain, "t1", "h1", nodes)
    r1 = f.execute("SELECT is_firsthand FROM claims WHERE article_id=1 AND node_role='leaf'").fetchone()
    assert r1["is_firsthand"] == 0

    art_good_domain = dict(art_bad_domain, id=2, link="https://go.dev/blog/go125")
    nodes2 = [
        {"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Go Team", "speaker_type": "org", "event_time": None, "content": "Released Go 1.25"},
        {"node_code": "2", "parent_code": "0", "effective_code": "2", "effective_role": "leaf", "is_firsthand": 1, "speaker": "ThirdPartyCorp", "speaker_type": "org", "event_time": None, "content": "Third party claim"},
    ]
    _save_extracted_article(s, f, art_good_domain, "t2", "h2", nodes2)
    rows2 = f.execute("SELECT speaker, is_firsthand FROM claims WHERE article_id=2 AND node_role='leaf' ORDER BY id").fetchall()
    f.close()
    assert rows2[0]["is_firsthand"] == 1
    assert rows2[1]["is_firsthand"] == 0


def test_translate_preserves_sup_sub_and_fails_on_untranslated(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    with patch("illa.reader.translate.chat_json", return_value=({"translations": ["估值达到 10⟦0⟧9⟦1⟧ 美元"]}, {})):
        html_out, failed = translate_html(s, "<p>Valuation reached 10<sup>9</sup> USD</p>")
    assert failed == 0
    assert html_out is not None and "<sup>9</sup>" in html_out

    c = open_content(s)
    with c:
        c.execute("INSERT INTO sources(id, name, kind, url, created_at, updated_at) VALUES ('en', 'EN', 'rss', 'https://example.com', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')")
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, content_state, published_at, effective_at, created_at)
            VALUES (1, 'en', 'g1', 'English Title', 'https://example.com/1', '<p>Long English paragraph with enough content to pass summary threshold easily.</p>',
                    'Long English paragraph with enough content to pass summary threshold easily and trigger translation check.', 'h1', 'full', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')
            """
        )
    c.close()

    with patch("illa.reader.translate.summarize_dual", return_value=("人看", "AI看")), patch(
        "illa.reader.translate.translate_html", return_value=(None, 1)
    ):
        done = run_translate(s, limit=5)
    assert done == 0
    c = open_content(s, readonly=True)
    st = c.execute("SELECT translate_status FROM articles WHERE id = 1").fetchone()["translate_status"]
    c.close()
    assert st == "failed"


def test_stage1_deep_audit_regressions(tmp_path: Path) -> None:
    import sys
    import subprocess
    from illa.ingest.adapters import _url_matches_prefix
    from illa.ingest.sources import sync_sources_if_changed
    from illa.intel.extract import _save_extracted_article, _topo_sort_and_normalize_nodes
    from illa.intel.refs import is_noise_shell_url

    s = _make_settings(tmp_path)
    f = open_facts(s)
    art = {
        "id": 1, "source_id": "s1", "source_name": "Src1", "source_url": "https://s1.example/rss",
        "publisher_mode": "self_published", "official_domains": "[]",
        "title": "原标题", "link": "https://s1.example/p1",
        "published_at": "2026-11-28T00:00:00Z", "effective_at": "2026-11-28T00:00:00Z",
    }
    n1 = [{"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Src1", "content": "首发消息"}]
    _save_extracted_article(s, f, art, "body", "h1", n1)
    with f:
        f.execute("INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at) VALUES (2, 's2', 'S2', 'media_or_aggregator', 'T2', 'https://s2.example/2', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z', 'live', 'h2', 'm', '2026-11-28T00:00:00Z')")
        f.execute("INSERT INTO evaluated_pairs(art_a, art_b, hash_a, hash_b, evaluated_at) VALUES (1, 2, 'h1', 'h2', '2026-11-28T00:00:00Z')")

    # P0-1: 空 nodes 不得清空已有事实树
    with pytest.raises(ValueError):
        _save_extracted_article(s, f, art, "body", "h1", [])
    assert f.execute("SELECT COUNT(*) FROM claims WHERE article_id=1 AND node_role='leaf'").fetchone()[0] == 1

    # P1-5 & P0-2: 改标题重抽后 root ID 原位复用不震荡，且 evaluated_pairs 被自动失效
    old_ids = [r[0] for r in f.execute("SELECT id FROM claims WHERE article_id=1 ORDER BY id").fetchall()]
    art_renamed = dict(art, title="修改后的标题")
    _save_extracted_article(s, f, art_renamed, "body", "h1", n1)
    new_ids = [r[0] for r in f.execute("SELECT id FROM claims WHERE article_id=1 ORDER BY id").fetchall()]
    assert old_ids == new_ids
    assert f.execute("SELECT COUNT(*) FROM evaluated_pairs WHERE art_a=1 OR art_b=1").fetchone()[0] == 0

    # P1-9: 无任何 official_domains 且无绑定实体也无 source_url 时 fail-closed
    art_evil = {
        "id": 3, "source_id": "evil", "source_name": "Evil",
        "publisher_mode": "self_published", "official_domains": "[]",
        "title": "Fake", "link": "https://evil.example/post",
        "published_at": "2026-11-28T00:00:00Z", "effective_at": "2026-11-28T00:00:00Z",
    }
    _save_extracted_article(s, f, art_evil, "body3", "h3", [{"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "Evil", "content": "自称一手"}])
    assert f.execute("SELECT is_firsthand FROM claims WHERE article_id=3 AND node_role='leaf'").fetchone()[0] == 0
    f.close()

    # P1-6: 自指 parent 不重复输出
    topo = _topo_sort_and_normalize_nodes([
        {"node_code": "1", "parent_code": "1", "speaker": "A", "content": "self parent"},
        {"node_code": "2", "parent_code": "0", "speaker": "B", "content": "normal"},
    ])
    assert len(topo) == 2

    # P1-10: 缺少 sources 键时不误归档现有源
    c = open_content(s)
    with c:
        c.execute("INSERT INTO sources(id, name, kind, url, status, created_at, updated_at) VALUES ('keep_me', 'Keep', 'rss', 'https://a.com/rss', 'active', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')")
    s.sources_file.write_text("broad_stop_entities: [中国]\n", encoding="utf-8")
    assert sync_sources_if_changed(s, c) == 0
    assert c.execute("SELECT status FROM sources WHERE id='keep_me'").fetchone()[0] == "active"
    c.close()

    # P1-12 & P2: URL 前缀边界与噪声路径段精确匹配
    assert _url_matches_prefix("https://example.com/news/post1", "https://example.com/news")
    assert not _url_matches_prefix("https://example.com/news.evil.com/post1", "https://example.com/news")
    assert not is_noise_shell_url("https://example.com/accountability/report")
    assert is_noise_shell_url("https://example.com/user/login")

    # P1-14: 导入 illa.cli 不应预先拉入 trafilatura/numpy
    out = subprocess.check_output(
        [sys.executable, "-c", "import sys, illa.cli; print(int('trafilatura' in sys.modules), int('numpy' in sys.modules))"],
        text=True,
    ).strip()
    assert out == "0 0"


def test_search_fts_escape_and_prune_fallback_and_misc(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    c = open_content(s)
    with c:
        c.execute("INSERT INTO sources(id, name, kind, url, created_at, updated_at) VALUES ('s1', 'S1', 'rss', 'https://example.com', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z')")
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, content_state, published_at, effective_at, created_at)
            VALUES (1, 's1', 'g1', 'C++ & Go: "Memory" Safety', 'https://example.com/1', '<p>Body</p>', 'Body text with special chars 华为旧闻', 'h1', 'full', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z')
            """
        )
        c.execute(
            "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (1, 'C++ & Go: \"Memory\" Safety', 'Body text with special chars 华为旧闻', '', '', '')"
        )
        from illa.config import now_utc_iso
        recent_ts = now_utc_iso()
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, content_state, published_at, effective_at, created_at)
            VALUES (2, 's1', 'g2', '华为今日新动态', 'https://example.com/2', '<p>新发布</p>', '华为今天发布重要产品更新', 'h2', 'full', ?, ?, ?)
            """,
            (recent_ts, recent_ts, recent_ts),
        )
        c.execute(
            "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (2, '华为今日新动态', '华为今天发布重要产品更新', '', '', '')"
        )
    c.close()

    # 特殊字符不抛 OperationalError
    res1 = search_articles(s, 'C++ "Memory"')
    assert len(res1) == 1

    # 常规 prune 清除老文章(id=1)的 HTML 与 FTS5，保留 content_text；仍可搜出该历史文章且不掩盖近期文章(id=2)的双字短词检索
    pruned = prune_content(s, before_days=30, drop_text=False)
    assert pruned == 1
    assert prune_content(s, before_days=30, drop_text=False) == 0  # 二次幂等不虚报
    res2 = search_articles(s, "special chars")
    assert len(res2) == 1 and res2[0]["id"] == 1
    res_short = search_articles(s, "华为")
    assert {r["id"] for r in res_short} == {1, 2}

    # 文号兼容性与 think 标签剥离与 SequenceMatcher 错位修复
    refs = extract_regex_refs("依据最高检[2026]12号及国发【2025】8号文件")
    assert ("doc_no", "最高检〔2026〕12号") in refs
    assert ("doc_no", "国发〔2025〕8号") in refs
    assert parse_json_lenient("<think>reasoning...</think>\n```json\n{\"ok\": 1}\n```") == {"ok": 1}
    assert _text_edit_distance("甲乙丙丁戊己庚辛壬癸" * 10, "A" + ("甲乙丙丁戊己庚辛壬癸" * 10)) == 1


def test_translate_code_only_succeeds_and_yield_flag_cleaned(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    c = open_content(s)
    with c:
        c.execute("INSERT INTO sources(id, name, kind, url, created_at, updated_at) VALUES ('en', 'EN', 'rss', 'https://example.com', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')")
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, content_state, published_at, effective_at, created_at)
            VALUES (1, 'en', 'g1', 'Code Sample Post', 'https://example.com/1', '<pre><code>func main() { println("hello world from golang example snippet") }</code></pre>',
                    'func main() { println("hello world from golang example snippet with enough chars to pass summary gate") }', 'h1', 'full', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')
            """
        )
    c.close()

    with patch("illa.reader.translate.summarize_dual", return_value=("一段代码示例", "Go main 示例")):
        done = run_translate(s, limit=5)
    assert done == 1
    c = open_content(s, readonly=True)
    st = c.execute("SELECT translate_status FROM articles WHERE id = 1").fetchone()["translate_status"]
    c.close()
    assert st == "succeeded"

    # 测试 yield_flag 清理：占用锁期间触发 live 超时后不残留 fetch.yield
    from illa.db import acquire_lock
    from illa.ingest.collector import _acquire_fetch_with_yield

    with acquire_lock(s, "fetch"):
        with patch("illa.ingest.collector.time.monotonic", side_effect=[0.0, 10.0]):
            try:
                _acquire_fetch_with_yield(s, is_backfill=False)
                raise AssertionError("应超时抛出 RuntimeError")
            except RuntimeError:
                pass
    assert not (s.locks_dir / "fetch.yield").exists()


def test_sanitize_and_correlate_invariants(tmp_path: Path) -> None:
    import time
    from illa.db import acquire_lock
    from illa.http_safe import is_public_ip, is_safe_public_url
    from illa.ingest.clean import decode_html, looks_chinese, sanitize_html
    from illa.intel.entities import get_or_create_entity, merge_entity_into
    from illa.intel.extract import _save_extracted_article
    from illa.intel.query import add_manual_edge
    from illa.reader.translate import _restore, _to_prompt_form, _validate_placeholder_nesting
    from illa.web.app import _is_safe_local_path, proxy_images
    from bs4 import BeautifulSoup

    # 1. P0: proxy_images DOM 解析防 alt 属性逃逸并拦截 svg data URI
    tricky = '<img alt="foo src=https://evil.com style=position:fixed" src="https://img.example.com/a.png">'
    proxied = proxy_images(tricky)
    assert 'src="/img?url=https%3A%2F%2Fimg.example.com%2Fa.png"' in proxied
    assert 'alt="foo src=https://evil.com style=position:fixed"' in proxied
    svg_proxied = proxy_images('<img src="data:image/svg+xml,<svg onload=alert(1)>">')
    assert "svg+xml" not in svg_proxied

    # 2. P0: 翻译恢复先转义译文，防 LLM 注入 HTML 标签并保留 <T> 技术尖括号
    restored = _restore('泛型 List<T> 与注入 <a href="https://evil.com">钓鱼</a> 及 ⟦0⟧合法链接⟦1⟧', ['<a href="https://ok.com">', "</a>"])
    assert "&lt;T&gt;" in restored
    assert "https://evil.com" in restored and '<a href="https://evil.com">' not in restored
    assert '<a href="https://ok.com">合法链接</a>' in restored

    # 3. P1: 占位符嵌套严格校验 pair_id 与禁止 <a> 内嵌 <a>
    p_el = BeautifulSoup('<p><a href="https://a.com">A</a> <a href="https://b.com">B</a></p>', "html.parser").p
    assert p_el is not None
    _, _, meta = _to_prompt_form(p_el)
    assert _validate_placeholder_nesting(["0", "1", "2", "3"], meta) is True
    assert _validate_placeholder_nesting(["0", "2", "1", "3"], meta) is False

    # 4. P1: sanitize_html 移除 script/style 内部文本，强制 target 外链 noopener noreferrer；日语不误判为中文
    cleaned = sanitize_html('<style>.x{color:red}</style><script>alert(1)</script><p>正文 <a href="https://a.com" target="_blank" rel="opener">链接</a></p>')
    assert "alert(1)" not in cleaned and ".x{color:red}" not in cleaned
    assert 'rel="noopener noreferrer"' in cleaned
    assert not looks_chinese("これは日本語のニュース記事です。東京で新しいAIモデルが発表されました。")
    assert decode_html("测试".encode("gb18030"), {"content-type": 'text/html; charset="gb2312"'}) == "测试"

    # 5. P1/P2: SSRF 拦截尾点单标签主机名与 NAT64，合法 JSON 含 <think> 不被误截断，路径校验拒绝 CRLF
    assert not is_safe_public_url("http://localhost./")
    assert not is_safe_public_url("http://redis./")
    assert not is_public_ip("64:ff9b::127.0.0.1")
    assert parse_json_lenient('{"text": "mention <think> tag without close"}') == {"text": "mention <think> tag without close"}
    assert not _is_safe_local_path("/unread\r\nX-Inject: 1")

    # 6. P1: Windows 非阻塞锁立即失败（< 2s，不再像 msvcrt.locking 阻塞 10s）
    s = _make_settings(tmp_path)
    t0 = time.monotonic()
    with acquire_lock(s, "fetch"):
        with pytest.raises(RuntimeError):
            with acquire_lock(s, "fetch"):
                pass
    assert time.monotonic() - t0 < 2.0

    # 7. P0/P1: 实体软合并继承 official_domains 与 affiliation，清空旧软壳 affiliation；锁定别名优先于非锁定精确匹配
    f = open_facts(s)
    with f:
        parent_id = get_or_create_entity(f, "母公司", "org")
        old_id = get_or_create_entity(f, "旧子公司", "org", official_domains=["old.example.com"])
        tgt_id = get_or_create_entity(f, "目标子公司", "org", official_domains=["new.example.com"])
        f.execute("UPDATE entities SET affiliation_entity_id = ? WHERE id = ?", (parent_id, old_id))
        merge_entity_into(f, old_id, tgt_id, source="manual")
        old_row = f.execute("SELECT merged_into_id, affiliation_entity_id FROM entities WHERE id = ?", (old_id,)).fetchone()
        tgt_row = f.execute("SELECT official_domains, affiliation_entity_id FROM entities WHERE id = ?", (tgt_id,)).fetchone()
        assert old_row["merged_into_id"] == tgt_id and old_row["affiliation_entity_id"] is None
        assert tgt_row["affiliation_entity_id"] == parent_id
        assert set(json.loads(tgt_row["official_domains"])) == {"new.example.com", "old.example.com"}

        # 锁定别名优先于不同大小写的非锁定别名
        e_auto = get_or_create_entity(f, "openai", "org", source="auto_extract")
        e_seed = get_or_create_entity(f, "OpenAI Official", "org", source="official_seed")
        f.execute("INSERT INTO entity_aliases(alias, entity_id, source, locked, created_at) VALUES ('OpenAI', ?, 'official_seed', 1, '2026-11-28T00:00:00Z')", (e_seed,))
        assert get_or_create_entity(f, "openai", "org") == e_seed and e_auto != e_seed

    # 8. P1: self_published 泛指第三方发言人压回 is_firsthand=0；add_manual_edge 拒绝 root 节点
    art = {
        "id": 99, "source_id": "official_src", "source_name": "官方号",
        "publisher_mode": "self_published", "official_domains": json.dumps(["official.example.com"]),
        "title": "官方动态", "link": "https://official.example.com/p1",
        "published_at": "2026-11-28T00:00:00Z", "effective_at": "2026-11-28T00:00:00Z",
    }
    _save_extracted_article(
        s, f, art, "正文", "h99",
        [{"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 1, "speaker": "知情人士", "speaker_type": "person", "content": "匿名传闻"}],
    )
    row_leaf = f.execute("SELECT id, is_firsthand FROM claims WHERE article_id=99 AND node_role='leaf'").fetchone()
    row_root = f.execute("SELECT id FROM claims WHERE article_id=99 AND node_role='root'").fetchone()
    f.close()
    assert row_leaf["is_firsthand"] == 0
    with pytest.raises(ValueError):
        add_manual_edge(s, int(row_root["id"]), int(row_leaf["id"]), "corroborates", "bad root edge")


def test_contradiction_second_pass_verification(tmp_path: Path) -> None:
    from illa.intel.correlate import _verify_contradictions

    s = _make_settings(tmp_path)
    meta = {
        1: {"article_id": 1, "source_id": "s1", "publisher_mode": "media_or_aggregator", "node_role": "leaf", "is_firsthand": 0, "event_time": "2026-11-25", "effective_at": "2026-11-25T10:00:00Z", "content": "阿里乘神舟二十四号发射进入天宫"},
        2: {"article_id": 2, "source_id": "s2", "publisher_mode": "media_or_aggregator", "node_role": "leaf", "is_firsthand": 0, "event_time": "2026-11-30", "effective_at": "2026-11-30T10:00:00Z", "content": "阿里乘神舟二十三号返回舱着陆"},
        3: {"article_id": 1, "source_id": "s1", "publisher_mode": "media_or_aggregator", "node_role": "leaf", "is_firsthand": 0, "event_time": "2026-11-30", "effective_at": "2026-11-30T10:00:00Z", "content": "某党赢得 10 席"},
        4: {"article_id": 2, "source_id": "s2", "publisher_mode": "media_or_aggregator", "node_role": "leaf", "is_firsthand": 0, "event_time": "2026-11-30", "effective_at": "2026-11-30T10:00:00Z", "content": "某党赢得 11 席"},
    }

    # 1. 无 contradicts 时零额外 LLM 调用
    only_corr = [{"from_claim_id": 1, "to_claim_id": 2, "relation_type": "corroborates", "rationale": "一致"}]
    with patch("illa.intel.correlate.chat_json") as mock_chat:
        out = _verify_contradictions(s, only_corr, meta, "trees", require_cross_article=True)
    assert out == only_corr
    mock_chat.assert_not_called()

    # 2. 含假冲突 + 真冲突 + 普通边：二审驳回假冲突、保留并精炼真冲突、原样保留普通边
    mixed = [
        {"from_claim_id": 1, "to_claim_id": 2, "relation_type": "contradicts", "focus_point": "神舟任务编号", "rationale": "初审误判"},
        {"from_claim_id": 3, "to_claim_id": 4, "relation_type": "contradicts", "focus_point": "席位数", "rationale": "10席 vs 11席"},
        {"from_claim_id": 1, "to_claim_id": 4, "relation_type": "same_origin", "rationale": "同源"},
    ]
    fake_verdicts = {
        "verdicts": [
            {"idx": 0, "compatible_scenario": "上行搭神舟二十四号、返回搭神舟二十三号，可同时为真", "keep": False, "focus_point": None, "rationale": "阶段错位"},
            {"idx": 1, "compatible_scenario": None, "keep": True, "focus_point": "某党赢得的席位数", "rationale": "两篇报道对同一选举席位数分别给出10席与11席，直接互斥"},
        ]
    }
    with patch("illa.intel.correlate.chat_json", return_value=(fake_verdicts, {})) as mock_chat:
        out2 = _verify_contradictions(s, mixed, meta, "trees", require_cross_article=True)
    mock_chat.assert_called_once()
    assert len(out2) == 2
    types = [r["relation_type"] for r in out2]
    assert types == ["same_origin", "contradicts"]
    kept_contra = [r for r in out2 if r["relation_type"] == "contradicts"][0]
    assert kept_contra["from_claim_id"] == 3 and kept_contra["to_claim_id"] == 4
    assert kept_contra["focus_point"] == "某党赢得的席位数"


def test_extract_no_auto_reextract_on_model_change_and_window_cutoff(tmp_path: Path) -> None:
    """更换模型名/版本不触发自动重洗，且超窗历史未抽旧文在增量抽取/碰撞中自动跳过。"""
    s = _make_settings(tmp_path)
    c = open_content(s)
    f = open_facts(s)
    now_dt = now_utc()
    recent_ts = (now_dt - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old_ts = (now_dt - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")

    recent_body = "Recent article body long enough to pass stub gate for extraction verification test." * 2
    old_body = "Very old historical article body long enough to pass stub gate if ever reached." * 2
    with c:
        c.execute(
            "INSERT INTO sources(id, name, kind, url, publisher_mode, created_at, updated_at) VALUES ('s1', 'Src1', 'rss', 'https://example.com/rss', 'media_or_aggregator', ?, ?)",
            (recent_ts, recent_ts),
        )
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_text, content_source, content_hash, ingest_mode, content_state, published_at, effective_at, created_at)
            VALUES (1, 's1', 'g1', 'Recent', 'https://example.com/1', ?, 'rss', ?, 'live', 'full', ?, ?, ?)
            """,
            (recent_body, sha256_text(recent_body), recent_ts, recent_ts, recent_ts),
        )
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_text, content_source, content_hash, ingest_mode, content_state, published_at, effective_at, created_at)
            VALUES (2, 's1', 'g2', 'Old Backlog', 'https://example.com/2', ?, 'backfill', ?, 'backfill', 'full', ?, ?, ?)
            """,
            (old_body, sha256_text(old_body), old_ts, old_ts, old_ts),
        )
    c.close()
    f.close()

    calls: list[str] = []

    def fake_extract_llm(_settings, art, *, cleaned=None):
        calls.append(str(art["title"]))
        return (
            "raw",
            [
                {
                    "node_code": "1",
                    "parent_code": "0",
                    "effective_code": "1",
                    "effective_role": "leaf",
                    "is_firsthand": 0,
                    "speaker": "Src1",
                    "speaker_type": "org",
                    "event_time": None,
                    "content": f"Fact for {art['title']}",
                }
            ],
            0,
        )

    # 1. 增量抽只处理窗口内文章（#1），跳过 60 天前历史积压（#2）
    with patch("illa.intel.extract._call_extract_llm", side_effect=fake_extract_llm):
        done1 = run_extract(s, limit=10, workers=1)
    assert done1 == [1]
    assert calls == ["Recent"]

    # 2. 切换 extract_model（例如直连模型改为代理池别名），无 force 且正文未改时绝不自动重洗
    s_new_model = dataclasses.replace(s, extract_model="alt-extract-model")
    with patch("illa.intel.extract._call_extract_llm", side_effect=fake_extract_llm):
        done2 = run_extract(s_new_model, limit=10, workers=1)
    assert done2 == []
    assert calls == ["Recent"]

    # 3. 只有显式传 force=True 才会重洗窗口内文章
    with patch("illa.intel.extract._call_extract_llm", side_effect=fake_extract_llm):
        done3 = run_extract(s_new_model, limit=10, workers=1, force=True)
    assert done3 == [1]
    assert calls == ["Recent", "Recent"]

    # 4. 指定 article_ids 或显式 window_days=0 时才补历史未抽旧文（#2）
    with patch("illa.intel.extract._call_extract_llm", side_effect=fake_extract_llm):
        done_by_id = run_extract(s_new_model, article_ids=[2], workers=1)
    assert done_by_id == [2]
    # 清回 #2 抽取记录再测 window_days=0 放行路径
    f_reset = open_facts(s_new_model)
    with f_reset:
        f_reset.execute("DELETE FROM claims WHERE article_id = 2")
        f_reset.execute("DELETE FROM ingest_log WHERE article_id = 2")
    f_reset.close()
    with patch("illa.intel.extract._call_extract_llm", side_effect=fake_extract_llm):
        done4 = run_extract(s_new_model, limit=10, workers=1, window_days=0)
    assert done4 == [2]

    # 5. correlate 默认仅处理 recent_days 窗口内未对齐文章：刚补抽的 60 天前 #2 不会被增量 correlate 自动扫起
    f2 = open_facts(s_new_model)
    with f2:
        f2.execute("UPDATE ingest_log SET correlated_hash = content_hash WHERE article_id = 1")
    f2.close()
    with patch("illa.intel.correlate.find_candidates_for_article", side_effect=AssertionError("超窗历史文不应进增量碰撞")):
        assert run_correlate(s_new_model, limit=10, workers=1) == 0

    # 6. 显式 recent_days=0 或 article_ids=[2] 时放行超窗历史文章进入 correlate
    with patch("illa.intel.correlate.find_candidates_for_article", return_value=[]):
        run_correlate(s_new_model, limit=10, workers=1, recent_days=0)
    f3 = open_facts(s_new_model, readonly=True)
    row_after_zero = f3.execute("SELECT correlated_hash, content_hash FROM ingest_log WHERE article_id = 2").fetchone()
    f3.close()
    assert row_after_zero["correlated_hash"] == row_after_zero["content_hash"]

    f4 = open_facts(s_new_model)
    with f4:
        f4.execute("UPDATE ingest_log SET correlated_hash = NULL WHERE article_id = 2")
    f4.close()
    with patch("illa.intel.correlate.find_candidates_for_article", return_value=[]):
        run_correlate(s_new_model, article_ids=[2], workers=1)
    f5 = open_facts(s_new_model, readonly=True)
    row_after_aid = f5.execute("SELECT correlated_hash, content_hash FROM ingest_log WHERE article_id = 2").fetchone()
    f5.close()
    assert row_after_aid["correlated_hash"] == row_after_aid["content_hash"]


def test_window_env_config_and_cli_days_validation(tmp_path: Path, monkeypatch) -> None:
    """校验 ILLA_EXTRACT_WINDOW_DAYS / ILLA_CORRELATE_RECENT_DAYS 解析与 CLI --days 边界校验。"""
    from illa.cli import build_parser

    monkeypatch.setenv("ILLA_ENV_FILE", str(tmp_path / "nonexistent.env"))
    monkeypatch.setenv("ILLA_EXTRACT_WINDOW_DAYS", "0")
    monkeypatch.setenv("ILLA_CORRELATE_RECENT_DAYS", "-5")
    s1 = load_settings(data_dir=tmp_path / "cfg1", sources_file=tmp_path / "s1.yaml")
    assert s1.extract_window_days == 0
    assert s1.correlate_recent_days == 30  # 负数回退默认值

    monkeypatch.setenv("ILLA_EXTRACT_WINDOW_DAYS", "abc")
    monkeypatch.setenv("ILLA_CORRELATE_RECENT_DAYS", "12")
    s2 = load_settings(data_dir=tmp_path / "cfg2", sources_file=tmp_path / "s2.yaml")
    assert s2.extract_window_days == 30  # 非法字符串回退默认值
    assert s2.correlate_recent_days == 12

    ap = build_parser()
    with pytest.raises(SystemExit):
        ap.parse_args(["run", "all", "--days", "-1"]).func(ap.parse_args(["run", "all", "--days", "-1"]))
    with pytest.raises(SystemExit):
        ap.parse_args(["run", "fetch", "--days", "0"]).func(ap.parse_args(["run", "fetch", "--days", "0"]))

    # run all --days 0 时不向 run_fetch 传递 days=0（避免过滤掉全部实时文章），同时放行 extract/correlate 历史窗口
    seen: dict[str, object] = {}
    with (
        patch("illa.ingest.collector.run_fetch", side_effect=lambda _s, **kw: seen.setdefault("fetch_days", kw.get("days")) or 0),
        patch("illa.reader.translate.run_translate", return_value=0),
        patch("illa.intel.extract.run_extract", side_effect=lambda _s, **kw: seen.setdefault("extract_days", kw.get("window_days")) or []),
        patch("illa.intel.correlate.run_correlate", side_effect=lambda _s, **kw: seen.setdefault("correlate_days", kw.get("recent_days")) or 0),
        patch("illa.intel.events.build_events", return_value=0),
    ):
        args = ap.parse_args(["--data-dir", str(tmp_path / "cli_data"), "run", "all", "--days", "0"])
        args.func(args)
    assert seen == {"fetch_days": None, "extract_days": 0, "correlate_days": 0}
