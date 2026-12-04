"""认识论边界护栏单元测试（主干命题对等原则、同源降级、跨窗事件合并与发布方对称匹配）。"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from illa.config import load_settings, now_utc, now_utc_iso, sha256_text
from illa.db import init_content_db, init_facts_db, open_content, open_facts
from illa.ingest.clean import html_to_text, sanitize_html
from illa.ingest.collector import process_pending_refetches
from illa.intel.cleanup import run_entity_cleanup
from illa.intel.correlate import _validate_and_normalize_edge, _verify_contradictions
from illa.intel.entities import get_or_create_entity
from illa.intel.events import build_events
from illa.intel.extract import _merge_chunk_raw_nodes
from illa.intel.query import lock_or_delete_edge
from illa.prompts import load_prompt
from illa.text_chunk import split_text_chunks
from illa.web.queries import enrich_edges_with_provenance, group_relation_cards, is_same_publisher


def test_nh3_preserves_div_breaks_cleans_svg_and_guards_data_img() -> None:
    raw = (
        "<div>第一段内容。</div><div>第二段内容。</div>"
        "<svg><text>SVG垃圾文字</text></svg>"
        "<button>点击订阅</button>"
        '<img src="data:image/svg+xml;base64,PHN2Zz4=" alt="bad">'
        '<img src="data:image/png;base64,iVBORw0KGgo=" alt="ok">'
    )
    cleaned = sanitize_html(raw)
    assert "<div>第一段内容。</div>" in cleaned
    assert "SVG垃圾文字" not in cleaned
    assert "点击订阅" not in cleaned
    assert "image/svg+xml" not in cleaned
    assert "data:image/png;base64,iVBORw0KGgo=" in cleaned

    txt = html_to_text(cleaned)
    assert "第一段内容。\n\n第二段内容。" in txt


def test_rss_full_article_refetch_keeps_revision_but_skips_teaser_append(tmp_path: Path, monkeypatch) -> None:
    s = load_settings(data_dir=tmp_path / "rss_rev", sources_file=tmp_path / "sources.yaml")
    con = init_content_db(s)
    ts = now_utc_iso()
    full_rss = "这是一篇字数充足的完整官方公告正文。" * 10 + "预计营收增长15%。"
    edited_html = "<p>" + ("这是一篇字数充足的完整官方公告正文。" * 10) + "预计营收增长8%。</p>"
    teaser_rss = "这是简短导语摘要。"
    completed_html = "<p>这是简短导语摘要。这里是补抓回来的后半段完整正文内容。</p>"

    with con:
        con.execute(
            "INSERT INTO sources(id, name, kind, url, status, created_at, updated_at) VALUES ('s1', '源', 'rss', 'https://example.com/rss', 'active', ?, ?)",
            (ts, ts),
        )
        con.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_source, content_hash, ingest_mode, content_state, needs_refetch, published_at, effective_at, created_at)
            VALUES (1, 's1', 'g1', '全文改稿', 'https://example.com/1', ?, ?, 'rss', ?, 'live', 'full', 1, ?, ?, ?)
            """,
            (f"<p>{full_rss}</p>", full_rss, sha256_text(full_rss), ts, ts, ts),
        )
        con.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_html, content_text, content_source, content_hash, ingest_mode, content_state, needs_refetch, published_at, effective_at, created_at)
            VALUES (2, 's1', 'g2', '导语补全', 'https://example.com/2', ?, ?, 'rss_fallback', ?, 'live', 'full', 1, ?, ?, ?)
            """,
            (f"<p>{teaser_rss}</p>", teaser_rss, sha256_text(teaser_rss), ts, ts, ts),
        )

    monkeypatch.setattr(
        "illa.ingest.collector.fetch_full_text",
        lambda url: edited_html if url.endswith("/1") else completed_html,
    )
    assert process_pending_refetches(con) == 2
    revs = con.execute("SELECT article_id, old_text FROM article_revisions").fetchall()
    assert len(revs) == 1 and int(revs[0]["article_id"]) == 1
    con.close()


def test_chunk_long_paragraph_overlap_and_dead_relay_pruning() -> None:
    # 单段超过 overlap_chars 时仍能保留尾部重叠上下文，不退化为 0 字重叠
    p1 = "第一句铺垫。" + ("长段落中间内容。" * 80) + "末尾关键指代：该公司宣布新计划。"
    p2 = "紧接着第二大段继续展开。" + ("后续详情。" * 80)
    chunks = split_text_chunks(f"{p1}\n\n{p2}", max_chars=800, overlap_chars=150)
    assert len(chunks) >= 2
    assert "该公司宣布新计划" in chunks[1]

    # 分段合并时：第 2 段的 relay 若其下叶节点因重叠去重被删光，必须连同空壳 relay 一起清除
    c1 = [
        {"node_code": "1", "parent_code": "0", "node_role": "relay", "speaker": "路透社", "content": "11月19日报道"},
        {"node_code": "1.1", "parent_code": "1", "node_role": "leaf", "speaker": "知情人士", "content": "核心爆料A"},
    ]
    c2 = [
        {"node_code": "1", "parent_code": "0", "node_role": "relay", "speaker": "路透社", "content": "11月19日报道"},
        {"node_code": "1.1", "parent_code": "1", "node_role": "leaf", "speaker": "知情人士", "content": "核心爆料A"},
        {"node_code": "2", "parent_code": "0", "node_role": "leaf", "speaker": "某报", "content": "第二段新事实B"},
    ]
    merged = _merge_chunk_raw_nodes([c1, c2])
    # c2 的空壳 relay 已被剔除，总节点应为 c1 的 2 个 + c2 的新事实B = 3 个
    assert len(merged) == 3
    assert sum(1 for n in merged if n["content"] == "11月19日报道") == 1


def test_cleanup_never_merges_scoped_anonymous_entities_across_articles(tmp_path: Path, monkeypatch) -> None:
    s = replace(
        load_settings(data_dir=tmp_path / "cln_scoped", sources_file=tmp_path / "sources.yaml"),
        embed_api_key="test-key",
    )
    con = init_facts_db(s)
    ts = now_utc_iso()
    with con:
        # 两篇不同报道里的“王先生”均带单篇隔离后缀 scoped:low_uniqueness
        e1 = get_or_create_entity(con, "王先生", "person", scope_article_id=10)
        e2 = get_or_create_entity(con, "王先生", "person", scope_article_id=20)
        assert e1 != e2
        for aid, eid in ((10, e1), (20, e2)):
            con.execute(
                "INSERT INTO ingest_log(article_id, source_id, title, published_at, effective_at, content_hash, processed_at) VALUES (?, 's1', 't', ?, ?, 'h', ?)",
                (aid, ts, ts, ts),
            )
            cid = con.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, 'p', '1', 'leaf', 0, '王先生', '目击陈述', ?)",
                (aid, ts),
            ).lastrowid
            con.execute(
                "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, '王先生', 'speaker')",
                (cid, eid, eid),
            )
    con.close()

    called = {"llm": 0, "emb": 0}
    monkeypatch.setattr("illa.intel.cleanup.embed_texts", lambda *a, **kw: (called.__setitem__("emb", called["emb"] + 1) or []))
    monkeypatch.setattr("illa.intel.cleanup.chat_json", lambda *a, **kw: (called.__setitem__("llm", called["llm"] + 1) or ({"merges": []}, {})))
    assert run_entity_cleanup(s, workers=1) == 0
    assert called["llm"] == 0 and called["emb"] == 0


def test_correlate_upstream_guards_supersedes_order_and_id_strip(tmp_path: Path, monkeypatch) -> None:
    # 1. 两家聚合早报各自单条 leaf(speaker="路透社") -> 强制归为 same_origin，绝不放行 corroborates
    meta_leaf_same = {
        1: {"article_id": 1, "parent_id": None, "source_id": "d1", "source_name": "早报甲", "node_role": "leaf", "is_firsthand": 0, "speaker": "路透社", "event_time": None, "effective_at": "2026-12-01T00:00:00Z", "content": "裁员10%", "refs": set()},
        2: {"article_id": 2, "parent_id": None, "source_id": "d2", "source_name": "早报乙", "node_role": "leaf", "is_firsthand": 0, "speaker": "路透社", "event_time": None, "effective_at": "2026-12-01T01:00:00Z", "content": "裁员10%", "refs": set()},
    }
    r1 = _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 2, "relation_type": "corroborates", "focus_point": "1 明确裁员；#2 补充细节", "rationale": "id=1 与 #2 一致"},
        meta_leaf_same,
        require_cross_article=True,
    )
    assert r1 is not None and r1[2] == "same_origin"
    assert "#" not in (r1[3] or "") and "id=" not in r1[4]

    # 2. 文章 A 本身是路透社，文章 B 转引路透社 -> 强制归为 same_origin
    meta_src_match = {
        1: {"article_id": 1, "parent_id": None, "source_id": "reuters", "source_name": "路透社", "node_role": "leaf", "is_firsthand": 0, "speaker": "路透社", "event_time": None, "effective_at": "2026-12-01T00:00:00Z", "content": "X", "refs": set()},
        2: {"article_id": 2, "parent_id": None, "source_id": "hq", "source_name": "环球日报 · 科技版", "node_role": "leaf", "is_firsthand": 0, "speaker": "路透社", "event_time": None, "effective_at": "2026-12-01T02:00:00Z", "content": "X", "refs": set()},
    }
    r2 = _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 2, "relation_type": "corroborates", "rationale": "一致"},
        meta_src_match,
        require_cross_article=True,
    )
    assert r2 is not None and r2[2] == "same_origin"

    # 3. 文章 B 的 leaf 引用了挂在文章 A root 上的原文 URL -> 强制归为 same_origin
    meta_root_url = {
        10: {"article_id": 1, "parent_id": None, "source_id": "s1", "source_name": "源A", "node_role": "root", "is_firsthand": 1, "speaker": "源A", "refs": {("url", "a.com/post/123")}},
        11: {"article_id": 1, "parent_id": 10, "source_id": "s1", "source_name": "源A", "node_role": "leaf", "is_firsthand": 0, "speaker": "源A", "event_time": None, "effective_at": "2026-12-01T00:00:00Z", "content": "X", "refs": set()},
        20: {"article_id": 2, "parent_id": None, "source_id": "s2", "source_name": "源B", "node_role": "leaf", "is_firsthand": 0, "speaker": "源B", "event_time": None, "effective_at": "2026-12-01T01:00:00Z", "content": "X", "refs": {("url", "a.com/post/123")}},
    }
    r3 = _validate_and_normalize_edge(
        {"from_claim_id": 11, "to_claim_id": 20, "relation_type": "corroborates", "rationale": "一致"},
        meta_root_url,
        require_cross_article=True,
    )
    assert r3 is not None and r3[2] == "same_origin"

    # 4. supersedes 新旧方向填反时自动纠正为 from=新节点, to=旧节点
    meta_sup = {
        1: {"article_id": 1, "parent_id": None, "node_role": "leaf", "is_firsthand": 0, "speaker": "A", "event_time": "2026-11-01", "effective_at": "2026-11-01T00:00:00Z", "content": "初版"},
        2: {"article_id": 2, "parent_id": None, "node_role": "leaf", "is_firsthand": 0, "speaker": "B", "event_time": "2026-11-20", "effective_at": "2026-11-20T00:00:00Z", "content": "新版"},
    }
    r_sup = _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 2, "relation_type": "supersedes", "rationale": "后续更新"},
        meta_sup,
        require_cross_article=True,
    )
    assert r_sup is not None and (r_sup[0], r_sup[1]) == (2, 1)

    # 5. 二审 _verify_contradictions 当 fcid > tcid 时保持初审原始 陈述A/B 顺序，且携带标题上下文
    s = load_settings(data_dir=tmp_path / "ver", sources_file=tmp_path / "sources.yaml")
    captured_prompt: list[str] = []

    def fake_verify(settings, messages, **kwargs):
        captured_prompt.append(messages[1]["content"])
        return {"verdicts": [{"idx": 0, "keep": False, "compatible_scenario": "顺带头衔定语非主干命题"}]}, {}

    monkeypatch.setattr("illa.intel.correlate.chat_json", fake_verify)
    meta_ver = {
        50: {"article_id": 2, "parent_id": None, "source_id": "s2", "source_name": "早报", "title": "融资调查", "node_role": "leaf", "is_firsthand": 0, "speaker": "路透社", "event_time": None, "effective_at": "2026-11-25T00:00:00Z", "content": "陈述五十"},
        10: {"article_id": 1, "parent_id": None, "source_id": "s1", "source_name": "GD", "title": "人事变动", "node_role": "leaf", "is_firsthand": 0, "speaker": "GD", "event_time": None, "effective_at": "2026-11-12T00:00:00Z", "content": "陈述十"},
    }
    kept = _verify_contradictions(
        s,
        [{"from_claim_id": 50, "to_claim_id": 10, "relation_type": "contradicts", "rationale": "前者五十，后者十"}],
        meta_ver,
        "### 文章",
        require_cross_article=True,
    )
    assert kept == []
    assert "陈述A [来源=早报, 标题=《融资调查》" in captured_prompt[0]
    assert "陈述五十" in captured_prompt[0].split("陈述B")[0]

    # 验证内置提示词已包含“顺带头衔定语 vs 状态变更报道”拦截规则
    assert "顺带" in load_prompt("correlate_cross")
    assert "顺带头衔" in load_prompt("verify_contradiction")


def test_events_cross_window_conflict_breaks_cooldown_and_isolated_conflict_gate(tmp_path: Path, monkeypatch) -> None:
    base_s = load_settings(data_dir=tmp_path / "ev_cw", sources_file=tmp_path / "sources.yaml")
    s = replace(base_s, llm_api_key="test-key", event_brief_cooldown_hours=6.0)
    con = init_facts_db(s)
    now = now_utc()
    t_old = (now - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_w1 = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_w2 = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with con:
        e_spec = get_or_create_entity(con, "星海算力", "org")
        e_broad = get_or_create_entity(con, "英伟达", "org")
        # 10 天前窗外一手声明 art 1 + 窗内报道 art 2, art 3
        for aid, sid, pmode, ts_v, txt in (
            (1, "official", "self_published", t_old, "官方首发声明供货100台"),
            (2, "m1", "media_or_aggregator", t_w1, "媒体1跟进供货进展"),
            (3, "m2", "media_or_aggregator", t_w2, "媒体2称实际供货仅50台"),
            # art 4 是一篇只共享宽泛词“英伟达”的无关话题报道
            (4, "m3", "media_or_aggregator", t_w2, "英伟达1993年创立史考据"),
        ):
            con.execute(
                "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, published_at, effective_at, content_hash, processed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, sid, sid, pmode, f"标题{aid}", ts_v, ts_v, f"h{aid}", ts_v),
            )
            con.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, ?, NULL, ?, '1', 'leaf', ?, ?, ?, ?)",
                (aid, aid, f"pk{aid}", 1 if aid == 1 else 0, sid, txt, ts_v),
            )
            if aid <= 3:
                con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, '星海算力', 'subject')", (aid, e_spec, e_spec))
            con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, '英伟达', 'object')", (aid, e_broad, e_broad))

        con.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (2, 3, 2, 3, 'same_origin', '同题', 'llm', ?, ?)", (t_w2, t_w2))
        # art 3 与 art 4 仅有一条孤立 contradicts 边，且只共享宽泛停用词“英伟达” -> 绝不应把 art 4 粘进事件！
        con.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (3, 4, 3, 4, 'contradicts', '背景年份差异', 'llm', ?, ?)", (t_w2, t_w2))
        # 预置既有跨窗事件（含窗外 claim 1 + 窗内 claim 2, 3，冲突数原为 0，刚在 10 分钟前算过摘要）
        recent_sum_ts = (now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ev_id = con.execute(
            """
            INSERT INTO events(cluster_key, title, summary, first_effective_at, last_effective_at, unique_sources, claim_count, contradiction_count, heat_score, status, summary_updated_at, created_at, updated_at)
            VALUES ('ck_old', '旧标题', '旧摘要', ?, ?, 3, 3, 0, 2.5, 'open', ?, ?, ?)
            """,
            (t_old, t_w2, recent_sum_ts, t_old, recent_sum_ts),
        ).lastrowid
        for cid, sid in ((1, "official"), (2, "m1"), (3, "m2")):
            con.execute("INSERT INTO event_claims(event_id, claim_id, article_id, source_id) VALUES (?, ?, ?, ?)", (ev_id, cid, cid, sid))
    con.close()

    # 现在新增一条跨窗冲突边（窗内 claim 3 vs 10 天前窗外一手 claim 1），但无任何新增 claim_id！
    con = open_facts(s)
    with con:
        edge_cw = con.execute(
            "INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (1, 3, 1, 3, 'contradicts', '100台 vs 50台', 'llm', ?, ?)",
            (t_w2, t_w2),
        ).lastrowid
    con.close()

    prompts_seen: list[str] = []

    def fake_ev_llm(settings, messages, **kwargs):
        prompts_seen.append(messages[1]["content"])
        return {"title": "跨窗冲突更新标题", "summary": "跨窗冲突更新摘要"}, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_ev_llm)
    assert build_events(s, days=7, min_sources=2, use_llm=True, workers=1) == 1
    # 1) 未因无新节点被 continue 吞掉；2) 打破冷却重算了简报；3) 10 天前窗外一手声明出现在简报上下文里；4) 无关的 art 4 未混入事件！
    assert len(prompts_seen) == 1
    assert "官方首发声明供货100台" in prompts_seen[0]
    assert "英伟达1993年创立史考据" not in prompts_seen[0]

    con = open_facts(s, readonly=True)
    ev_after = con.execute("SELECT contradiction_count, heat_score FROM events WHERE id = ?", (ev_id,)).fetchone()
    art4_in = con.execute("SELECT COUNT(*) FROM event_claims WHERE article_id = 4").fetchone()[0]
    con.close()
    assert int(ev_after["contradiction_count"]) == 1
    assert art4_in == 0

    # CLI 删边后，事件的 contradiction_count 与 heat_score 同步回落
    before_heat = float(ev_after["heat_score"])
    assert lock_or_delete_edge(s, int(edge_cw), delete=True) is True
    con = open_facts(s, readonly=True)
    ev_del = con.execute("SELECT contradiction_count, heat_score FROM events WHERE id = ?", (ev_id,)).fetchone()
    con.close()
    assert int(ev_del["contradiction_count"]) == 0
    assert float(ev_del["heat_score"]) < before_heat


def test_web_publisher_symmetry_short_prefix_and_credibility_signals(tmp_path: Path) -> None:
    # 双向对称与书名号剥离
    assert is_same_publisher("路透社 (Reuters)", "路透社") is True
    assert is_same_publisher("《财新周刊》", "财新周刊") is True
    assert is_same_publisher("X (Twitter)", "X") is True
    # 短前缀防误伤
    assert is_same_publisher("X", "X-Lab 周报") is False
    assert is_same_publisher("AP", "AP-Monitor") is False

    # 验证冲突卡片自动挂载过往预测战绩（verified/refuted）与原文改稿次数
    s = load_settings(data_dir=tmp_path / "cred", sources_file=tmp_path / "sources.yaml")
    ccon = init_content_db(s)
    fcon = init_facts_db(s)
    ts = now_utc_iso()
    with ccon:
        ccon.execute("INSERT INTO sources(id, name, kind, url, status, created_at, updated_at) VALUES ('s1', '某报', 'rss', 'https://a.com', 'active', ?, ?)", (ts, ts))
        ccon.execute(
            "INSERT INTO articles(id, source_id, guid, title, link, content_text, content_source, content_hash, ingest_mode, content_state, published_at, effective_at, created_at) VALUES (1, 's1', 'g1', 'T1', 'https://a.com/1', 'txt', 'scraped', 'h1', 'live', 'full', ?, ?, ?)",
            (ts, ts, ts),
        )
        ccon.execute("INSERT INTO article_revisions(article_id, old_hash, old_text, recorded_at) VALUES (1, 'h0', 'old', ?)", (ts,))
    ccon.close()

    with fcon:
        fcon.execute("INSERT INTO ingest_log(article_id, source_id, source_name, title, article_url, published_at, effective_at, content_hash, processed_at) VALUES (1, 's1', '某报', 'T1', 'javascript:alert(1)', ?, ?, 'h1', ?)", (ts, ts, ts))
        fcon.execute("INSERT INTO ingest_log(article_id, source_id, source_name, title, article_url, published_at, effective_at, content_hash, processed_at) VALUES (2, 's2', '权威社', 'T2', 'https://ok.com/2', ?, ?, 'h2', ?)", (ts, ts, ts))
        fcon.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, 1, NULL, 'p1', '1', 'leaf', 0, '爆料机构甲', '说法A', ?)", (ts,))
        fcon.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, 2, NULL, 'p2', '1', 'leaf', 0, '权威社', '说法B', ?)", (ts,))
        fcon.execute(
            "INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, kind, prediction, status, effective_at, created_at, updated_at) VALUES (1, 'sk1', 'named', '爆料机构甲', 'rumor', 'p1', 'refuted', ?, ?, ?)",
            (ts, ts, ts),
        )
        fcon.execute(
            "INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, kind, prediction, status, effective_at, created_at, updated_at) VALUES (1, 'sk2', 'named', '爆料机构甲', 'rumor', 'p2', 'refuted', ?, ?, ?)",
            (ts, ts, ts),
        )
    fcon.close()

    from fastapi.testclient import TestClient
    from illa.db import open_combined_ro
    from illa.web.app import create_app

    wcon = open_combined_ro(s)
    try:
        edges = [{
            "id": 1, "from_claim_id": 1, "to_claim_id": 2, "from_article_id": 1, "to_article_id": 2,
            "from_source_name": "某报", "to_source_name": "权威社", "from_speaker": "爆料机构甲", "to_speaker": "权威社",
            "from_quote": "说法A", "to_quote": "说法B", "relation_type": "contradicts", "rationale": "矛盾", "effective_at": ts, "locked": 0,
        }]
        prov = enrich_edges_with_provenance(wcon, edges, db_prefix="facts.")
        cards = group_relation_cards(wcon, edges, prov, db_prefix="facts.")
    finally:
        wcon.close()

    st_by_aid = {st["article_id"]: st for st in cards[0]["stances"]}
    assert st_by_aid[1]["revisions_count"] == 1
    assert st_by_aid[1]["track_record"] == {"verified": 0, "refuted": 2}
    assert st_by_aid[2]["track_record"] is None

    # 验证 GET /logout 已禁用（405），POST /logout 正常清 Cookie，且页面渲染不泄露 javascript: 外链
    import os
    old_pub = os.environ.get("ILLA_WEB_PUBLIC")
    os.environ["ILLA_WEB_PUBLIC"] = "1"
    try:
        fcon_ctx = open_facts(s)
        with fcon_ctx:
            fcon_ctx.execute(
                "INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (1, 2, 1, 2, '说法A', '说法B', 'contradicts', '双方矛盾', 'llm', ?, ?)",
                (ts, ts),
            )
        fcon_ctx.close()
        client = TestClient(create_app(s))
        r_edges = client.get("/edges?type=contradicts")
        assert r_edges.status_code == 200
        assert "javascript:alert(1)" not in r_edges.text
        assert "曾改稿 1 次" in r_edges.text
        assert "0 应验 · 2 落空" in r_edges.text
        assert client.get("/logout").status_code == 405
    finally:
        if old_pub is None:
            os.environ.pop("ILLA_WEB_PUBLIC", None)
        else:
            os.environ["ILLA_WEB_PUBLIC"] = old_pub


def test_corroborates_four_cases_origin_counting_and_shared_claimant(tmp_path: Path) -> None:
    """验证多源一致报道 4 类典型场景：抄作业降级、同媒体连发降级/归并、多家独立采写同一当事人标注、真正多源一致。"""
    from illa.rules.intel import norm_media_key
    from illa.web.queries import enrich_edges_with_provenance, group_relation_cards

    assert norm_media_key("英国《金融时报》") == "金融时报"
    assert norm_media_key("英国《卫报》") == "卫报"
    assert norm_media_key("央视《新闻联播》") == "央视新闻"

    # 情况 2：同一家媒体（环球日报）连发多篇，或本报旁白回顾复述自家前一日转引的通稿 -> 降级 same_origin
    meta_same_media = {
        1: {"article_id": 10, "parent_id": None, "source_id": "hq", "source_name": "环球日报 · 国际版", "node_role": "leaf", "is_firsthand": 0, "speaker": "环球日报", "event_time": None, "effective_at": "2026-12-01T00:00:00Z", "content": "下月降价2万", "refs": set()},
        2: {"article_id": 11, "parent_id": None, "source_id": "hq", "source_name": "环球日报 · 国际版", "node_role": "leaf", "is_firsthand": 0, "speaker": "环球日报", "event_time": None, "effective_at": "2026-12-02T00:00:00Z", "content": "下月降价2万", "refs": set()},
        3: {"article_id": 12, "parent_id": None, "source_id": "hq", "source_name": "环球日报 · 国际版", "node_role": "leaf", "is_firsthand": 0, "speaker": "朝中社", "event_time": None, "effective_at": "2026-12-01T00:00:00Z", "content": "代表团抵京", "refs": set()},
    }
    e_self = _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 2, "relation_type": "corroborates", "rationale": "一致"},
        meta_same_media,
        require_cross_article=True,
    )
    assert e_self is not None and e_self[2] == "same_origin"

    e_recap = _validate_and_normalize_edge(
        {"from_claim_id": 1, "to_claim_id": 3, "relation_type": "corroborates", "rationale": "一致"},
        meta_same_media,
        require_cross_article=True,
    )
    assert e_recap is not None and e_recap[2] == "same_origin"

    # 情况 3：两家独立媒体（路透社、彭博社）各自直接采访同一当事人（马斯克）-> 保留 corroborates，且卡片标“均引述马斯克”
    meta_indep_interview = {
        10: {"article_id": 21, "parent_id": None, "source_id": "reuters", "source_name": "路透社", "node_role": "leaf", "is_firsthand": 0, "speaker": "马斯克", "event_time": "2026-12-01", "effective_at": "2026-12-01T00:00:00Z", "content": "下月降价2万", "refs": set()},
        20: {"article_id": 22, "parent_id": None, "source_id": "bloomberg", "source_name": "彭博社", "node_role": "leaf", "is_firsthand": 0, "speaker": "马斯克", "event_time": "2026-12-02", "effective_at": "2026-12-02T00:00:00Z", "content": "下月降价2万", "refs": set()},
    }
    e_musk = _validate_and_normalize_edge(
        {"from_claim_id": 10, "to_claim_id": 20, "relation_type": "corroborates", "rationale": "两家独立采访马斯克均确认降价"},
        meta_indep_interview,
        require_cross_article=True,
    )
    assert e_musk is not None and e_musk[2] == "corroborates"

    # Web 卡片归并验证：
    # (a) 情况 3 卡片 -> source_count == 2, shared_claimant == '马斯克'
    # (b) 存量虚胖卡（环球日报 2 篇引朝中社 + 环球日报 2 篇自述回顾 + 每日经济新闻 1 篇引央视）-> 剔除转述管道自述复述并合并同源后收敛为 2 源（朝中社 + 央视新闻）
    s = load_settings(data_dir=tmp_path / "corr4", sources_file=tmp_path / "sources.yaml")
    con = init_facts_db(s)
    ts = "2026-12-03T08:00:00Z"
    with con:
        for aid, sid, sname in [
            (21, "reuters", "路透社"),
            (22, "bloomberg", "彭博社"),
            (31, "hq", "环球日报 · 国际版"),
            (32, "hq", "环球日报 · 国际版"),
            (33, "hq", "环球日报 · 国际版"),
            (34, "nbd", "每日经济新闻"),
        ]:
            con.execute(
                "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, published_at, effective_at, content_hash, processed_at) VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, ?, ?, ?)",
                (aid, sid, sname, f"标题{aid}", ts, ts, f"h{aid}", ts),
            )
        # 情况 3 节点
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (10, 21, NULL, 'p10', '1', 'leaf', 0, '马斯克', '下月降价2万', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (20, 22, NULL, 'p20', '1', 'leaf', 0, '马斯克', '下月降价2万', ?)", (ts,))
        # 存量多篇混合节点：31 引朝中社(leaf)，32 引朝中社(relay->leaf)，33 环球日报无出处自述，34 引央视新闻(relay->leaf)
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (301, 31, NULL, 'p301', '1', 'leaf', 0, '朝中社', '会谈举行', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (302, 32, NULL, 'r302', '1', 'relay', 0, '朝中社', '通报', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (303, 32, 302, 'p303', '1.1', 'leaf', 0, '双方代表', '会谈在京举行', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (304, 33, NULL, 'p304', '1', 'leaf', 0, '环球日报', '双方昨日举行会谈', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (305, 34, NULL, 'r305', '1', 'relay', 0, '央视新闻', '报道', ?)", (ts,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (306, 34, 305, 'p306', '1.1', 'leaf', 0, '央视新闻', '下午举行会谈', ?)", (ts,))

    edges = [
        {"id": 1, "from_claim_id": 10, "to_claim_id": 20, "from_article_id": 21, "to_article_id": 22, "from_source_name": "路透社", "to_source_name": "彭博社", "from_speaker": "马斯克", "to_speaker": "马斯克", "from_quote": "下月降价2万", "to_quote": "下月降价2万", "relation_type": "corroborates", "focus_point": "下月降价2万", "rationale": "两家独立采访马斯克", "effective_at": ts, "locked": 0},
        {"id": 2, "from_claim_id": 301, "to_claim_id": 306, "from_article_id": 31, "to_article_id": 34, "from_source_name": "环球日报 · 国际版", "to_source_name": "每日经济新闻", "from_speaker": "朝中社", "to_speaker": "央视新闻", "from_quote": "会谈举行", "to_quote": "下午举行会谈", "relation_type": "corroborates", "focus_point": "双方在北京举行会谈", "rationale": "朝中社与央视一致", "effective_at": ts, "locked": 0},
        {"id": 3, "from_claim_id": 303, "to_claim_id": 306, "from_article_id": 32, "to_article_id": 34, "from_source_name": "环球日报 · 国际版", "to_source_name": "每日经济新闻", "from_speaker": "双方代表", "to_speaker": "央视新闻", "from_quote": "会谈在京举行", "to_quote": "下午举行会谈", "relation_type": "corroborates", "focus_point": "双方在北京举行会谈", "rationale": "一致", "effective_at": ts, "locked": 0},
        {"id": 4, "from_claim_id": 304, "to_claim_id": 306, "from_article_id": 33, "to_article_id": 34, "from_source_name": "环球日报 · 国际版", "to_source_name": "每日经济新闻", "from_speaker": "环球日报", "to_speaker": "央视新闻", "from_quote": "双方昨日举行会谈", "to_quote": "下午举行会谈", "relation_type": "corroborates", "focus_point": "双方在北京举行会谈", "rationale": "被剔除的自述桶残留总结不应被选中", "effective_at": ts, "locked": 0},
    ]
    prov = enrich_edges_with_provenance(con, edges, db_prefix="")
    cards = group_relation_cards(con, edges, prov, db_prefix="")
    con.close()

    by_focus = {c["focus"]: c for c in cards}
    musk_card = by_focus["下月降价2万"]
    assert musk_card["source_count"] == 2
    assert musk_card["shared_claimant"] == "马斯克"

    summit_card = by_focus["双方在北京举行会谈"]
    assert summit_card["source_count"] == 2  # 朝中社 + 央视新闻（同属朝中社的2篇归并，转述管道无出处复述剔除）
    assert len(summit_card["stances"]) == 2
    assert summit_card["rationales"] == ["朝中社与央视一致"]
    assert summit_card["shared_claimant"] == ""

