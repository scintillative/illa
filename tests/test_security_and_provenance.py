"""网络安全、归因转述链与多方分歧卡片聚合单元测试。"""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from illa.config import load_settings, now_utc, now_utc_iso
from illa.db import acquire_lock, open_content, open_facts
from illa.http_safe import is_safe_public_url
from illa.intel.cleanup import _extract_cluster_keys
from illa.intel.correlate import _validate_and_normalize_edge, run_correlate
from illa.intel.events import build_events, get_event_detail, list_events
from illa.intel.extract import _save_extracted_article, _topo_sort_and_normalize_nodes
from illa.intel.query import prune_content
from illa.intel.refs import extract_regex_refs, is_specific_ref, normalize_ref
from illa.reader.search import search_articles
from illa.reader.translate import _translate_with_fallback, translate_html
from illa.llm import LLMError


def _make_settings(tmp_path: Path):
    sf = tmp_path / "sources.yaml"
    sf.write_text("sources: []\n", encoding="utf-8")
    return load_settings(data_dir=tmp_path / "data", sources_file=sf)


def test_extract_renumber_preserves_parent_child_topology(tmp_path: Path) -> None:
    """P0: 扁平序号 / 空节点折叠后，子节点仍正确挂在重编号后的父节点下，不退回 root。"""
    s = _make_settings(tmp_path)
    facts = open_facts(s)
    try:
        raw_nodes = [
            {"node_code": "1", "parent_code": "0", "speaker": "空节点", "content": ""},
            {"node_code": "2", "parent_code": "0", "speaker": "路透社", "content": "报道称高管回应"},
            {"node_code": "3", "parent_code": "2", "speaker": "某高管", "content": "将于下月发布新芯片"},
        ]
        nodes = _topo_sort_and_normalize_nodes(raw_nodes)
        assert len(nodes) == 2
        assert nodes[0]["effective_code"] == "1"
        assert nodes[0]["effective_parent_code"] == "0"
        assert nodes[1]["effective_code"] == "1.1"
        assert nodes[1]["effective_parent_code"] == "1"

        art = {
            "id": 10,
            "source_id": "media1",
            "source_name": "科技媒体",
            "publisher_mode": "media_or_aggregator",
            "title": "芯片进展",
            "link": "https://example.com/10",
            "published_at": "2026-11-28T00:00:00Z",
            "effective_at": "2026-11-28T00:00:00Z",
            "ingest_mode": "live",
        }
        _save_extracted_article(s, facts, art, "cleaned", "hash10", nodes)
        rows = {
            r["node_code"]: r
            for r in facts.execute("SELECT id, parent_id, node_code, node_role FROM claims WHERE article_id = 10").fetchall()
        }
        assert rows["1.1"]["parent_id"] == rows["1"]["id"]
        assert rows["1"]["parent_id"] == rows["0"]["id"]
    finally:
        facts.close()


def test_correlate_rejects_root_and_same_article_and_handles_reextract_cas(tmp_path: Path) -> None:
    """P0/P1: 跨篇拒绝 root 与同篇节点；同文重抽更新 processed_at 时 CAS 拦截不炸外键。"""
    meta = {
        1: {"article_id": 1, "node_role": "root", "is_firsthand": 1, "content": "root"},
        2: {"article_id": 1, "node_role": "leaf", "is_firsthand": 1, "content": "leaf A"},
        3: {"article_id": 1, "node_role": "leaf", "is_firsthand": 0, "content": "leaf A2"},
        4: {"article_id": 2, "node_role": "leaf", "is_firsthand": 0, "content": "leaf B"},
    }
    assert _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 4, "relation_type": "chain_closure", "rationale": "r"},
        meta,
        require_cross_article=True,
    ) is None
    assert _validate_and_normalize_edge(
        {"from_claim_id": 2, "to_claim_id": 3, "relation_type": "corroborates", "rationale": "r"},
        meta,
        require_cross_article=True,
    ) is None
    ok = _validate_and_normalize_edge(
        {"from_claim_id": 2, "to_claim_id": 4, "relation_type": "chain_closure", "rationale": "r"},
        meta,
        require_cross_article=True,
    )
    assert ok is not None and ok[:3] == (2, 4, "chain_closure")

    # 模拟 LLM 碰撞期间同文重抽（content_hash 不变，但 processed_at 改变且旧 claim.id 被删）
    s = _make_settings(tmp_path)
    facts = open_facts(s)
    now_ts = now_utc_iso()
    with facts:
        for aid, sid in ((1, "s1"), (2, "s2")):
            facts.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url,
                    published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', 'T', 'https://e.com', ?, ?, 'live', 'same_hash', 'm:v2.2', ?)
                """,
                (aid, sid, sid, now_ts, now_ts, now_ts),
            )
            facts.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) "
                "VALUES (?, ?, NULL, ?, '1', 'leaf', 0, 'S', 'fact', ?)",
                (aid * 10, aid, f"pk{aid}", now_ts),
            )
            facts.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, 'cve', 'CVE-2026-12345')",
                (aid, aid * 10),
            )
    facts.close()

    def _fake_chat(settings, messages, **kwargs):
        # 模拟并发重抽：content_hash 不变，但 processed_at 变更且删掉旧 claim 20
        f2 = open_facts(s)
        with f2:
            f2.execute("DELETE FROM claims WHERE id = 20")
            f2.execute("UPDATE ingest_log SET processed_at = '2099-01-01T00:00:00Z' WHERE article_id = 2")
        f2.close()
        return {"relations": [{"from_claim_id": 10, "to_claim_id": 20, "relation_type": "corroborates", "rationale": "ok"}]}, {}

    with patch("illa.intel.correlate.chat_json", side_effect=_fake_chat):
        added = run_correlate(s, article_ids=[1], workers=1)
    assert added == 0


def test_event_heat_single_decay_and_detail_consistency(tmp_path: Path) -> None:
    """P0: 事件热度不发生双重衰减，且 list_events 与 get_event_detail 数值一致。"""
    s = _make_settings(tmp_path)
    facts = open_facts(s)
    ts_48h_ago = (now_utc() - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with facts:
        for aid, sid in ((1, "s1"), (2, "s2")):
            facts.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url,
                    published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', '同一事件报道', 'https://e.com', ?, ?, 'live', 'h', 'm', ?)
                """,
                (aid, sid, sid, ts_48h_ago, ts_48h_ago, ts_48h_ago),
            )
            facts.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) "
                "VALUES (?, ?, NULL, ?, '1', 'leaf', 0, 'S', '某机构发布重要公告', ?)",
                (aid * 10, aid, f"pk{aid}", ts_48h_ago),
            )
            facts.execute(
                "INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (?, ?, 'cve', 'CVE-2026-99999')",
                (aid, aid * 10),
            )
    facts.close()

    n = build_events(s, days=7, min_sources=2, use_llm=False)
    assert n == 1
    evs = list_events(s, limit=10)
    assert len(evs) == 1
    detail = get_event_detail(s, int(evs[0]["id"]))
    assert detail is not None
    # 2 个 48h 前信源，单次衰减约 2 * exp(-1) ≈ 0.7358（旧双重衰减会错误变成 ~0.2707）
    expected = 2.0 * math.exp(-1.0)
    assert abs(evs[0]["heat_score"] - expected) < 0.02
    assert abs(detail["heat_score"] - evs[0]["heat_score"]) < 0.005


def test_prune_default_keeps_fts_and_multiword_like_search(tmp_path: Path) -> None:
    """P0/P1: prune(drop_text=False) 保留 FTS5 索引；多词短词 LIKE 检索不要求相邻。"""
    s = _make_settings(tmp_path)
    c = open_content(s)
    with c:
        c.execute("INSERT INTO sources(id, name, kind, url, created_at, updated_at) VALUES ('s1', 'S1', 'rss', 'https://e.com', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z')")
        c.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_hash, content_state, published_at, effective_at, created_at)
            VALUES (1, 's1', 'g1', 'AI 系统架构与代理协议', 'https://e.com/1', '<p>正文内容</p>', '人工智能多源代理协作框架', 'h1', 'full', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z', '2020-01-01T00:00:00Z')
            """
        )
        c.execute(
            "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (1, 'AI 系统架构与代理协议', '人工智能多源代理协作框架', '', '', '')"
        )
    c.close()

    assert prune_content(s, before_days=30, drop_text=False) == 1
    c = open_content(s, readonly=True)
    fts_cnt = c.execute("SELECT COUNT(*) FROM articles_fts WHERE article_id = 1").fetchone()[0]
    c.close()
    assert fts_cnt == 1

    # 多词短词（"AI" 与 "框架" 不相邻）仍能命中
    res = search_articles(s, "AI 框架")
    assert len(res) == 1 and res[0]["id"] == 1
    assert res[0]["claims_count"] == 0


def test_translate_placeholder_escape_nesting_and_llm_error_bisect(tmp_path: Path) -> None:
    """P0: 原文含 ⟦/⟧ 可正常还原；标签乱序被拦截；LLMError 触发二分拆半。"""
    s = _make_settings(tmp_path)

    # 1. 原文含 ⟦ 和 ⟧，还原后仍保持原字符
    with patch("illa.reader.translate.chat_json", return_value=({"translations": ["数学记号 \uE000x\uE001 与 ⟦0⟧链接⟦1⟧"]}, {})):
        out, failed = translate_html(s, '<p>Math ⟦x⟧ and <a href="https://a.com">link</a></p>')
    assert failed == 0 and out is not None
    assert "⟦x⟧" in out and 'href="https://a.com"' in out

    # 2. 标签开闭乱序（⟦1⟧...⟦0⟧）被校验拦截
    with patch("illa.reader.translate.chat_json", return_value=({"translations": ["乱序 ⟦1⟧链接⟦0⟧"]}, {})):
        out2, failed2 = translate_html(s, '<p>See <a href="https://a.com">link</a></p>')
    assert failed2 == 1

    # 3. 批量调用遇 LLMError（非鉴权错误）触发二分拆半
    calls = []

    def _bisect_chat(settings, messages, **kwargs):
        txt = messages[0]["content"]
        calls.append(txt)
        if "[2] b" in txt:
            raise LLMError("流式总耗时超过 300s")
        return {"translations": ["译文"]}, {}

    with patch("illa.reader.translate.chat_json", side_effect=_bisect_chat):
        res = _translate_with_fallback(s, [{"text": "a", "meta": []}, {"text": "b", "meta": []}])
    assert res == ["译文", "译文"]
    assert len(calls) == 3


def test_refs_cleanup_and_http_safe_ipv6(tmp_path: Path) -> None:
    """P1: 公文文号不截断常见机关名、相对路径不入硬锚点、逗号别名不切碎、IPv6 字面量不被误杀。"""
    refs = extract_regex_refs("我们依据工信部〔2025〕1号与落实教育部〔2025〕1号文件")
    assert ("doc_no", "工信部〔2025〕1号") in refs
    assert ("doc_no", "教育部〔2025〕1号") in refs
    assert normalize_ref("url", "/relative/path/123") == ""
    assert is_specific_ref("url", "example.com?p=12345") is True

    keys = _extract_cluster_keys("OpenAI", "OpenAI, Inc.\x1fOpenAI LP")
    assert "full:openaiinc" in keys
    assert is_safe_public_url("https://[2606:4700:4700::1111]/") is True
    assert is_safe_public_url("https://[::1]/") is False

    # 跨平台文件锁（含 Windows msvcrt）重入拦截验证
    s = _make_settings(tmp_path)
    with acquire_lock(s, "test_stage"):
        with pytest.raises(RuntimeError):
            with acquire_lock(s, "test_stage"):
                pass


def test_web_provenance_chain_and_multi_party_conflict_grouping(tmp_path: Path) -> None:
    """验证多层转述链计算、3+方冲突合并与同源二手转述折叠。"""
    from illa.web.app import _build_claim_provenance_map, _enrich_edges_with_provenance, _group_conflict_cards

    s = _make_settings(tmp_path)
    object.__setattr__(s, "llm_api_key", "dummy-key")
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        for aid, sid, sname in ((1, "sA", "官方A"), (2, "sB", "媒体D"), (3, "sC", "媒体G"), (4, "sD", "媒体C")):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url,
                    published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', 'T', 'https://e.com', ?, ?, 'live', 'h', 'm', ?)
                """,
                (aid, sid, sname, now_ts, now_ts, now_ts),
            )
        # 文章1：官方A一手称定价 100 元
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (10, 1, NULL, 'p10', '0', 'root', 1, '官方A', 'root', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (11, 1, 10, 'p11', '1', 'leaf', 1, '官方A', '售价100元', ?)", (now_ts,))
        # 文章2：媒体D直接引述B称定价 80 元（1层转述）
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (20, 2, NULL, 'p20', '0', 'root', 1, '媒体D', 'root', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (21, 2, 20, 'p21', '1', 'leaf', 0, 'B', '售价80元', ?)", (now_ts,))
        # 文章3：媒体G -> 媒体F -> 媒体D -> B（多层转述链，且与21同源）
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (30, 3, NULL, 'p30', '0', 'root', 1, '媒体G', 'root', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (31, 3, 30, 'p31', '1', 'relay', 0, '媒体F', '转述', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (32, 3, 31, 'p32', '1.1', 'relay', 0, '媒体D', '转述', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (33, 3, 32, 'p33', '1.1.1', 'leaf', 0, 'B', '售价80元', ?)", (now_ts,))
        # 文章4：第三方C称定价 60 元（第3方独立立场）
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (40, 4, NULL, 'p40', '0', 'root', 1, '媒体C', 'root', ?)", (now_ts,))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (41, 4, 40, 'p41', '1', 'leaf', 0, 'C', '售价60元', ?)", (now_ts,))
        # 21 与 33 为同源转述
        f.execute(
            """
            INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id,
                from_quote, to_quote, relation_type, rationale, created_by, locked, effective_at, recorded_at)
            VALUES (21, 33, 2, 3, '售价80元', '售价80元', 'same_origin', '同源转述B', 'cross_check_ai', 0, ?, ?)
            """,
            (now_ts, now_ts),
        )

    prov = _build_claim_provenance_map(f, {11, 21, 33, 41}, db_prefix="")
    assert prov[11]["hops"] == 0 and prov[11]["is_firsthand"] is True
    assert prov[21]["hops"] == 1
    assert prov[33]["hops"] == 3 and "媒体G → 媒体F → 媒体D → B" == prov[33]["chain_text"]

    edges = [
        {"from_claim_id": 11, "to_claim_id": 21, "from_article_id": 1, "to_article_id": 2, "from_source_name": "官方A", "to_source_name": "媒体D", "from_speaker": "官方A", "to_speaker": "B", "from_quote": "售价100元", "to_quote": "售价80元", "relation_type": "contradicts", "focus_point": "商品定价", "rationale": "100 vs 80", "effective_at": now_ts, "locked": 0},
        {"from_claim_id": 11, "to_claim_id": 33, "from_article_id": 1, "to_article_id": 3, "from_source_name": "官方A", "to_source_name": "媒体G", "from_speaker": "官方A", "to_speaker": "B", "from_quote": "售价100元", "to_quote": "售价80元", "relation_type": "contradicts", "focus_point": "商品定价", "rationale": "100 vs 80", "effective_at": now_ts, "locked": 0},
        {"from_claim_id": 11, "to_claim_id": 41, "from_article_id": 1, "to_article_id": 4, "from_source_name": "官方A", "to_source_name": "媒体C", "from_speaker": "官方A", "to_speaker": "C", "from_quote": "售价100元", "to_quote": "售价60元", "relation_type": "contradicts", "focus_point": "商品定价", "rationale": "100 vs 60", "effective_at": now_ts, "locked": 0},
    ]
    p2 = _enrich_edges_with_provenance(f, edges, db_prefix="")
    cards = _group_conflict_cards(f, edges, p2, db_prefix="")
    f.close()

    # 3 条两两冲突边被聚合成 1 张“3方对账卡”（官方A、B据媒体D、C据媒体C），且媒体G被折叠进 B 的 relayed_by
    assert len(cards) == 1
    assert len(cards[0]["stances"]) == 3
    b_stance = [st for st in cards[0]["stances"] if st["speaker"] == "B"][0]
    assert b_stance["source_name"] == "媒体D"
    assert [rb["source_name"] for rb in b_stance["relayed_by"]] == ["媒体G"]


def test_evolved_event_reuses_summary_cache(tmp_path: Path) -> None:
    """事件新增成员后保留初始 cluster_key，再次 build_events 时若成员未变应命中摘要缓存不重调 LLM。"""
    from illa.config import now_utc_iso
    from illa.intel.events import build_events

    s = _make_settings(tmp_path)
    object.__setattr__(s, "llm_api_key", "dummy-key")
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        for aid, sid in [(1, "s1"), (2, "s2"), (3, "s3")]:
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url,
                    ingest_mode, published_at, effective_at, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, 'live', ?, ?, ?, 'e1', ?)
                """,
                (aid, sid, f"Src{aid}", f"T{aid}", f"https://example.com/{aid}", now_ts, now_ts, f"h{aid}", now_ts),
            )
            f.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, ?, NULL, ?, '1', 'leaf', 0, 'X', ?, ?)",
                (aid * 10, aid, f"p{aid}", f"声明{aid}", now_ts),
            )
        # 初始事件只含 {10, 20}，保留旧 cluster_key，但后续已扩展到 {10, 20, 30}
        f.execute(
            """
            INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id,
                from_quote, to_quote, relation_type, rationale, created_by, locked, effective_at, recorded_at)
            VALUES (10, 20, 1, 2, 'q1', 'q2', 'corroborates', 'r1', 'cross_check_ai', 0, ?, ?),
                   (20, 30, 2, 3, 'q2', 'q3', 'corroborates', 'r2', 'cross_check_ai', 0, ?, ?)
            """,
            (now_ts, now_ts, now_ts, now_ts),
        )
        f.execute(
            """
            INSERT INTO events(id, cluster_key, title, summary, first_effective_at, last_effective_at,
                unique_sources, claim_count, contradiction_count, heat_score, status, created_at, updated_at)
            VALUES (1, 'legacy_old_key_not_matching', '缓存标题', '缓存摘要', ?, ?, 3, 3, 0, 5.0, 'open', ?, ?)
            """,
            (now_ts, now_ts, now_ts, now_ts),
        )
        for aid, sid in [(1, "s1"), (2, "s2"), (3, "s3")]:
            f.execute("INSERT INTO event_claims(event_id, claim_id, article_id, source_id) VALUES (1, ?, ?, ?)", (aid * 10, aid, sid))
    f.close()

    with patch("illa.llm.chat_json", side_effect=AssertionError("成员未变时不应重调 LLM")):
        build_events(s, days=7, use_llm=True)
    f = open_facts(s, readonly=True)
    ev = f.execute("SELECT title, summary FROM events WHERE id = 1").fetchone()
    f.close()
    assert ev["title"] == "缓存标题" and ev["summary"] == "缓存摘要"


def test_source_intel_enabled_switch_and_migration(tmp_path: Path) -> None:
    """验证 default_intel_enabled 与单源 intel_enabled 开关：关闭源正常保留订阅阅读，但跳过事实抽取与核验。"""
    from illa.config import now_utc_iso
    from illa.ingest.sources import sync_sources_if_changed
    from illa.intel.correlate import run_correlate
    from illa.intel.extract import run_extract

    s = _make_settings(tmp_path)
    object.__setattr__(s, "llm_api_key", "dummy-key")
    s.sources_file.write_text(
        """
default_intel_enabled: false
sources:
  - id: intel_on
    name: 重点源
    kind: rss
    url: https://on.example.com/rss
    intel_enabled: true
  - id: rss_only
    name: 纯订阅源
    kind: rss
    url: https://only.example.com/rss
""",
        encoding="utf-8",
    )

    c = open_content(s)
    sync_sources_if_changed(s, c, force=True)
    rows = {r["id"]: int(r["intel_enabled"]) for r in c.execute("SELECT id, intel_enabled FROM sources").fetchall()}
    assert rows == {"intel_on": 1, "rss_only": 0}

    now_ts = now_utc_iso()
    with c:
        for aid, sid in [(1, "intel_on"), (2, "rss_only")]:
            c.execute(
                """
                INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text,
                    content_source, content_hash, content_state, published_at, effective_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'scraped', ?, 'full', ?, ?, ?)
                """,
                (aid, sid, f"g{aid}", f"Title {aid}", f"https://example.com/{aid}", "<p>" + "足够长的测试正文内容用于触发事实抽取流程" * 10 + "</p>", "足够长的测试正文内容用于触发事实抽取流程" * 10, f"h{aid}", now_ts, now_ts, now_ts),
            )
    c.close()

    extracted_aids: list[int] = []

    def _fake_extract(settings, art, *, cleaned):
        extracted_aids.append(int(art["id"]))
        return cleaned, [
            {"node_code": "1", "parent_code": "0", "effective_code": "1", "effective_role": "leaf", "is_firsthand": 0, "speaker": "A", "speaker_type": "org", "event_time": None, "content": "测试陈述"}
        ]

    with patch("illa.intel.extract._call_extract_llm", side_effect=_fake_extract):
        done = run_extract(s, limit=10)
    assert done == [1]
    assert extracted_aids == [1]

    # 即使 facts.db 中历史已存在 rss_only 的记录，关闭后增量 correlate 也会自动跳过它
    f = open_facts(s)
    with f:
        f.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url,
                ingest_mode, published_at, effective_at, content_hash, extractor_id, processed_at)
            VALUES (2, 'rss_only', '纯订阅源', 'media_or_aggregator', 'T2', 'https://example.com/2', 'live', ?, ?, 'h2', 'e1', ?)
            """,
            (now_ts, now_ts, now_ts),
        )
        f.execute("UPDATE ingest_log SET correlated_hash = content_hash WHERE article_id = 1")
    f.close()

    with patch("illa.intel.correlate.find_candidates_for_article", side_effect=AssertionError("关闭源不应进入增量核验")):
        assert run_correlate(s, limit=10) == 0


def test_http_safe_verifies_httpcore_server_addr(monkeypatch) -> None:
    """回归：httpcore 1.x 仅暴露 server_addr 时应正确放行公网、拦截私网/CGNAT 并在缺失时 fail-closed。"""
    import contextlib
    import pytest
    from illa.http_safe import safe_http_get

    monkeypatch.delenv("ILLA_ALLOW_PRIVATE_FETCH", raising=False)
    monkeypatch.delenv("ILLA_USE_ENV_PROXY", raising=False)

    def _make_client(server_addr):
        class _Stream:
            def get_extra_info(self, key: str):
                return server_addr if key == "server_addr" else None

        class _Resp:
            status_code = 200
            url = "https://example.com/ok"
            headers = {"content-type": "text/plain"}
            extensions = {"network_stream": _Stream()}

            def iter_bytes(self):
                yield b"hello"

        class _Client:
            @contextlib.contextmanager
            def stream(self, method: str, url: str, headers=None, timeout=None):
                yield _Resp()

        return _Client()

    with patch("illa.http_safe.is_safe_public_url", return_value=True):
        with patch("illa.http_safe._get_http_client", return_value=_make_client(("93.184.216.34", 443))):
            _, status, _, body = safe_http_get("https://example.com/ok")
            assert status == 200 and body == b"hello"

        with patch("illa.http_safe._get_http_client", return_value=_make_client(("100.64.0.1", 443))):
            with pytest.raises(ValueError, match="blocked non-public peer ip"):
                safe_http_get("https://example.com/ok")

        with patch("illa.http_safe._get_http_client", return_value=_make_client(None)):
            with pytest.raises(ValueError, match="unable to verify peer ip"):
                safe_http_get("https://example.com/ok")




