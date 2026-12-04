"""外置提示词、规则模块、长文分段与语义消歧单元测试。"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from illa.config import load_settings, now_utc, now_utc_iso, sha256_text
from illa.db import init_content_db, init_facts_db, open_content, open_facts
from illa.ingest.clean import is_truncated_stub, preprocess_html_inline_links, sanitize_html
from illa.ingest.collector import process_pending_refetches
from illa.intel.cleanup import _build_candidate_batches, run_entity_cleanup
from illa.intel.correlate import _validate_and_normalize_edge, find_candidates_for_article
from illa.intel.entities import get_or_create_entity
from illa.intel.events import _select_claims_for_briefing, build_events
from illa.intel.extract import _call_extract_llm
from illa.intel.refs import normalize_ref
from illa.intel.speculations import _extract_article_speculations
from illa.prompts import list_prompts, load_prompt
from illa.reader.translate import summarize_dual
from illa.rules.ingest import TEASER_TAIL_RE
from illa.rules.intel import split_parallel_speakers
from illa.web.queries import enrich_edges_with_provenance, group_relation_cards, is_same_publisher


def test_prompts_externalization_and_override(tmp_path: Path) -> None:
    builtin = list_prompts()
    names = {name for name, _, _ in builtin}
    assert {
        "translate_html",
        "summarize_dual",
        "summarize_dual_merge",
        "extract_claims",
        "cleanup_entities",
        "correlate_cross",
        "correlate_intra",
        "verify_contradiction",
        "event_summary",
        "extract_speculations",
    }.issubset(names)

    # 验证 speaker 语义边界与 corroborates 克制语义已写入内置提示词
    ext_prompt = load_prompt("extract_claims")
    assert "信息声称方" in ext_prompt and "客观叙述句" in ext_prompt
    corr_prompt = load_prompt("correlate_cross")
    assert "多源一致报道" in corr_prompt and "共享同一上游转述媒体" in corr_prompt

    # 验证外部覆盖目录热生效
    override_dir = tmp_path / "custom_prompts"
    override_dir.mkdir()
    (override_dir / "event_summary.md").write_text("CUSTOM_EVENT_PROMPT", encoding="utf-8")
    assert load_prompt("event_summary", override_dir) == "CUSTOM_EVENT_PROMPT"
    overridden = {name: is_ov for name, _, is_ov in list_prompts(override_dir)}
    assert overridden["event_summary"] is True
    assert overridden["extract_claims"] is False


def test_ingest_nh3_teaser_cn_and_no_site_hardcode() -> None:
    # nh3 消毒：清除 script/style 子树、拦 javascript:、保留合法链接与 target rel
    dirty = '<script>alert(1)</script><style>.x{}</style><p>正文 <a href="javascript:evil()">坏</a> <a href="https://ok.com" target="_blank">好</a></p>'
    clean = sanitize_html(dirty)
    assert "alert(1)" not in clean and ".x{}" not in clean
    assert "javascript:" not in clean
    assert 'href="https://ok.com"' in clean and 'rel="noopener noreferrer"' in clean

    # 中英文截断导语尾巴检测
    for sample in (
        "摘要内容... Read more",
        "摘要内容... 阅读全文",
        "摘要内容... 点击查看原文 >>",
        "摘要内容... 展开全文…",
        "摘要内容... 继续阅读",
    ):
        assert TEASER_TAIL_RE.search(sample), f"未命中导语截断: {sample}"
    assert is_truncated_stub("这是一段不到六百字的短新闻摘要，详细内容请点击查看原文。", "rss") is True

    # 去除特定中文站硬编码正则：普通包含“上一篇 / 相关报道”的文本不再被静默整段截掉
    raw_txt = "第一段正文内容。\n\n栏目 上一篇 某标题 相关报道"
    processed = preprocess_html_inline_links(None, raw_txt)
    assert "相关报道" in processed


def test_revision_snapshot_captures_small_critical_edits(tmp_path: Path, monkeypatch) -> None:
    s = load_settings(data_dir=tmp_path / "rev_data", sources_file=tmp_path / "sources.yaml")
    con = init_content_db(s)
    ts = now_utc_iso()
    old_txt = "公司宣布将于2026年10月15日正式发布新产品，首批定价为100美元，不会延期。"
    new_html = "<p>公司宣布将于2026年11月18日正式发布新产品，首批定价为120美元，将会延期。</p>"
    with con:
        con.execute(
            "INSERT INTO sources(id, name, kind, url, status, created_at, updated_at) VALUES ('s1', '源1', 'rss', 'https://example.com/rss', 'active', ?, ?)",
            (ts, ts),
        )
        con.execute(
            """
            INSERT INTO articles(
                source_id, guid, title, link, content_html, content_text, content_source,
                content_hash, ingest_mode, content_state, needs_refetch, published_at, effective_at, created_at
            ) VALUES ('s1', 'g1', '测试', 'https://example.com/1', ?, ?, 'scraped', ?, 'live', 'full', 1, ?, ?, ?)
            """,
            (f"<p>{old_txt}</p>", old_txt, sha256_text(old_txt), ts, ts, ts),
        )

    monkeypatch.setattr("illa.ingest.collector.fetch_full_text", lambda url: new_html)
    # 改动仅几个数字/否定词（远小于旧 30 字门槛），默认 min_diff_chars=1 应稳定写入快照
    done = process_pending_refetches(con, min_diff_chars=s.revision_min_diff_chars)
    assert done == 1
    revs = con.execute("SELECT old_text FROM article_revisions").fetchall()
    assert len(revs) == 1 and "100美元" in revs[0]["old_text"]
    con.close()


def test_refs_doc_no_halfwidth_parens_and_parallel_speakers() -> None:
    # 修复公文文号半角括号归一化 bug
    assert normalize_ref("doc_no", "国办发(2026)1号") == "国办发〔2026〕1号"
    assert normalize_ref("doc_no", "根据国办发(2026)1号") == "国办发〔2026〕1号"
    assert normalize_ref("doc_no", "依据财税（2025）12号") == "财税〔2025〕12号"

    # 修复中文无空格并列说话人拆分
    p1 = split_parallel_speakers("台湾《联合报》《自由时报》和汇流新闻网")
    assert p1 == ["台湾《联合报》", "自由时报", "汇流新闻网"]
    p2 = split_parallel_speakers("凤凰网科技、虎嗅网和TechWeb")
    assert p2 == ["凤凰网科技", "虎嗅网", "TechWeb"]
    # 避免误拆常见专名构词
    assert split_parallel_speakers("中华人民共和国") == ["中华人民共和国"]
    assert split_parallel_speakers("联合国和平委员会") == ["联合国和平委员会"]


def test_long_article_chunking_for_summary_extract_and_speculation(tmp_path: Path, monkeypatch) -> None:
    base_s = load_settings(data_dir=tmp_path / "chunk_data", sources_file=tmp_path / "sources.yaml")
    s = replace(
        base_s,
        summary_max_chars=1200,
        summary_chunk_chars=1000,
        extract_chunk_chars=2200,
        speculation_chunk_chars=1200,
    )

    # 1. 双速览分段摘要再汇总
    sum_calls: list[str] = []

    def fake_sum_json(settings, messages, **kwargs):
        sum_calls.append(messages[1]["content"])
        if "分段速览" in messages[1]["content"]:
            return {"summary_human": "合并人话总结", "summary_ai": "- 合并AI要点"}, {}
        return {"summary_human": "单段人话", "summary_ai": "- 单段要点"}, {}

    monkeypatch.setattr("illa.reader.translate.chat_json", fake_sum_json)
    long_doc = "\n\n".join(f"第{i}段深度报告内容。" + ("详述细节" * 40) for i in range(1, 12))
    sh, sa = summarize_dual(s, "超长深度报告", long_doc, compact=True)
    assert sh == "合并人话总结" and "合并AI要点" in sa
    assert len(sum_calls) >= 3  # 至少 2 个分段 + 1 次汇总

    # 2. 事实抽取长文分段合并与去重
    ext_calls = {"n": 0}

    def fake_ext_json(settings, messages, **kwargs):
        ext_calls["n"] += 1
        idx = ext_calls["n"]
        return {
            "has_speculation": (idx == 2),
            "nodes": [
                {"node_code": "1", "parent_code": "0", "node_role": "leaf", "is_firsthand": 0, "speaker": "某报", "content": "重叠段共同事实"},
                {"node_code": "2", "parent_code": "0", "node_role": "leaf", "is_firsthand": 0, "speaker": "某报", "content": f"第{idx}段独有事实"},
            ],
        }, {}

    monkeypatch.setattr("illa.intel.extract.chat_json", fake_ext_json)
    long_extract = "\n\n".join(f"第{i}段报道内容。" + ("事实详情" * 80) for i in range(1, 15))
    _, nodes, has_spec = _call_extract_llm(
        s,
        {"id": 1, "title": "超长报道", "source_id": "s1", "source_name": "某报", "published_at": now_utc_iso(), "link": "https://example.com/a"},
        cleaned=long_extract,
    )
    assert ext_calls["n"] >= 2
    assert has_spec == 1
    contents = [n["content"] for n in nodes]
    assert contents.count("重叠段共同事实") == 1  # 重叠区去重
    assert "第1段独有事实" in contents and "第2段独有事实" in contents

    # 3. 预测抽取长文分段不丢中段预测
    spec_calls = {"n": 0}

    def fake_spec_json(settings, messages, **kwargs):
        spec_calls["n"] += 1
        user_txt = messages[1]["content"]
        items = []
        if "中段重磅爆料" in user_txt:
            items.append({
                "accountability_type": "named",
                "backer": "某机构",
                "anonymous_source_desc": "",
                "relayers": [],
                "kind": "forecast",
                "prediction": "某机构预测2027年全球销量突破一千万台",
                "target_timeframe": "2027年",
                "verification_criteria": "2027年销量是否超1000万台",
                "quote": "中段重磅爆料",
            })
        return {"items": items}, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_spec_json)
    mid_body = ("开头背景介绍。\n\n" * 120) + "中段重磅爆料：某机构预测2027年全球销量突破一千万台。\n\n" + ("结尾总结段落。\n\n" * 120)
    specs = _extract_article_speculations(
        s,
        {"source_name": "科技媒", "publisher_mode": "media_or_aggregator", "effective_at": now_utc_iso(), "title": "长文专访", "content_text": mid_body},
    )
    assert spec_calls["n"] >= 2
    assert len(specs) == 1 and "2027年全球销量突破一千万台" in specs[0]["prediction"]


def test_cleanup_semantic_embedding_cluster_and_cache(tmp_path: Path, monkeypatch) -> None:
    base_s = load_settings(data_dir=tmp_path / "cln_data", sources_file=tmp_path / "sources.yaml")
    s = replace(base_s, embed_api_key="test-key", cleanup_embed_threshold=0.72)
    con = init_facts_db(s)
    ts = now_utc_iso()
    with con:
        e1 = get_or_create_entity(con, "特朗普", "person")
        e2 = get_or_create_entity(con, "川普", "person")
        e3 = get_or_create_entity(con, "拜登", "person")
        con.execute(
            "INSERT INTO ingest_log(article_id, source_id, title, published_at, effective_at, content_hash, processed_at) VALUES (1, 's1', 't', ?, ?, 'h1', ?)",
            (ts, ts, ts),
        )
        cid = con.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p1', '1', 'leaf', 0, '某报', '测试', ?)",
            (ts,),
        ).lastrowid
        for eid, nm in ((e1, "特朗普"), (e2, "川普"), (e3, "拜登")):
            con.execute(
                "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, ?, 'subject')",
                (cid, eid, eid, nm),
            )
    con.close()

    embed_calls = {"n": 0}

    def fake_embed(settings, texts):
        embed_calls["n"] += 1
        out = []
        for t in texts:
            if t in ("特朗普", "川普"):
                out.append([0.95, 0.31, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0, 0.0])
        return out

    llm_batches: list[str] = []

    def fake_cleanup_llm(settings, messages, **kwargs):
        llm_batches.append(messages[1]["content"])
        return {"merges": [], "uncertain": []}, {}

    monkeypatch.setattr("illa.intel.cleanup.embed_texts", fake_embed)
    monkeypatch.setattr("illa.intel.cleanup.chat_json", fake_cleanup_llm)

    run_entity_cleanup(s, workers=1)
    assert embed_calls["n"] == 1
    assert len(llm_batches) == 1
    assert "特朗普" in llm_batches[0] and "川普" in llm_batches[0]
    assert "拜登" not in llm_batches[0]

    # 二次运行命中 entity_embeddings 缓存，不再重调 embed_texts
    run_entity_cleanup(s, workers=1, force=True)
    assert embed_calls["n"] == 1


def test_correlate_corroborates_same_origin_guard() -> None:
    # 共享同一上游 relay（路透社）时，corroborates 必须被程序层强制降级为 same_origin
    meta_relay = {
        1: {"article_id": 10, "parent_id": None, "node_role": "root", "is_firsthand": 1, "speaker": "媒体A", "refs": set()},
        2: {"article_id": 10, "parent_id": 1, "node_role": "relay", "is_firsthand": 0, "speaker": "路透社", "refs": set()},
        3: {"article_id": 10, "parent_id": 2, "node_role": "leaf", "is_firsthand": 0, "speaker": "知情人士", "refs": set()},
        4: {"article_id": 20, "parent_id": None, "node_role": "root", "is_firsthand": 1, "speaker": "媒体B", "refs": set()},
        5: {"article_id": 20, "parent_id": 4, "node_role": "relay", "is_firsthand": 0, "speaker": "路透社", "refs": set()},
        6: {"article_id": 20, "parent_id": 5, "node_role": "leaf", "is_firsthand": 0, "speaker": "消息人士", "refs": set()},
    }
    res = _validate_and_normalize_edge(
        {"from_claim_id": 3, "to_claim_id": 6, "relation_type": "corroborates", "rationale": "一致"},
        meta_relay,
        require_cross_article=True,
    )
    assert res is not None and res[2] == "same_origin"

    # 共享同一外部硬锚点（如 CVE）时，corroborates 也必须降级为 same_origin
    meta_ref = {
        10: {"article_id": 10, "parent_id": None, "node_role": "leaf", "is_firsthand": 0, "speaker": "媒体A", "refs": {("cve", "CVE-2026-1234")}},
        20: {"article_id": 20, "parent_id": None, "node_role": "leaf", "is_firsthand": 0, "speaker": "媒体B", "refs": {("cve", "CVE-2026-1234")}},
    }
    res2 = _validate_and_normalize_edge(
        {"from_claim_id": 10, "to_claim_id": 20, "relation_type": "corroborates", "rationale": "一致"},
        meta_ref,
        require_cross_article=True,
    )
    assert res2 is not None and res2[2] == "same_origin"


def test_event_briefing_sampling_and_cooldown(tmp_path: Path, monkeypatch) -> None:
    # 1. 验证简报采样优先冲突边与最新节点，不再被老 ID 截断
    art_map = {
        i: {"article_id": i, "effective_at": f"2026-12-{i:02d}T00:00:00Z"}
        for i in range(1, 21)
    }
    claims = [
        {"id": i, "article_id": i, "is_firsthand": 1 if i <= 15 else 0, "speaker": f"S{i}", "content": f"事实{i}"}
        for i in range(1, 21)
    ]
    rels = [{"id": 99, "relation_type": "contradicts", "from_claim_id": 19, "to_claim_id": 20}]
    picked = _select_claims_for_briefing(claims, rels, art_map, limit=12)
    picked_ids = {c["id"] for c in picked}
    assert 19 in picked_ids and 20 in picked_ids  # 冲突边节点必入选
    assert 18 in picked_ids  # 最新进展节点必入选

    # 2. 验证热点事件冷却防抖（方案 A）：冷却期内加 1 篇同源新报道复用旧简报；新增冲突边时打破冷却重算
    base_s = load_settings(data_dir=tmp_path / "ev_cool", sources_file=tmp_path / "sources.yaml")
    s = replace(base_s, llm_api_key="test-key", event_brief_cooldown_hours=6.0)
    con = init_facts_db(s)
    now = now_utc()
    t1 = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t2 = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t3 = (now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with con:
        for aid, sid, ts_v in ((1, "s1", t1), (2, "s2", t2)):
            con.execute(
                "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, published_at, effective_at, content_hash, processed_at) VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, ?, ?, ?)",
                (aid, sid, sid, f"标题{aid}", ts_v, ts_v, f"h{aid}", ts_v),
            )
            con.execute(
                "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, ?, NULL, ?, '1', 'leaf', 0, ?, ?, ?)",
                (aid, aid, f"pk{aid}", sid, f"陈述{aid}", ts_v),
            )
        con.execute(
            "INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (1, 2, 1, 2, 'same_origin', '同源', 'llm', ?, ?)",
            (t2, t2),
        )
    con.close()

    llm_calls = {"n": 0}

    def fake_ev_llm(settings, messages, **kwargs):
        llm_calls["n"] += 1
        return {"title": f"事件标题v{llm_calls['n']}", "summary": f"事件简报v{llm_calls['n']}"}, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_ev_llm)
    assert build_events(s, days=7, min_sources=2, use_llm=True, workers=1) == 1
    assert llm_calls["n"] == 1

    # 10 分钟后加第 3 篇报道（仅 +1 源，无新冲突）-> 冷却期内不重调 LLM
    con = open_facts(s)
    with con:
        con.execute(
            "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, published_at, effective_at, content_hash, processed_at) VALUES (3, 's3', 's3', 'media_or_aggregator', '标题3', ?, ?, 'h3', ?)",
            (t3, t3, t3),
        )
        con.execute(
            "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (3, 3, NULL, 'pk3', '1', 'leaf', 0, 's3', '陈述3', ?)",
            (t3,),
        )
        con.execute(
            "INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (2, 3, 2, 3, 'same_origin', '同源', 'llm', ?, ?)",
            (t3, t3),
        )
    con.close()
    assert build_events(s, days=7, min_sources=2, use_llm=True, workers=1) == 1
    assert llm_calls["n"] == 1  # 命中冷却防抖

    # 突然冒出一条新的冲突边 -> 打破冷却立即重算！
    con = open_facts(s)
    with con:
        con.execute(
            "INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (1, 3, 1, 3, 'contradicts', '日期打架', 'llm', ?, ?)",
            (t3, t3),
        )
    con.close()
    assert build_events(s, days=7, min_sources=2, use_llm=True, workers=1) == 1
    assert llm_calls["n"] == 2


def test_web_conflict_card_metadata_and_anti_nesting(tmp_path: Path) -> None:
    assert is_same_publisher("环球日报", "环球日报 · 科技版") is True
    assert is_same_publisher("环球日报", "环球日报") is True
    assert is_same_publisher("陈某", "环球日报 · 科技版") is False

    s = load_settings(data_dir=tmp_path / "web_q", sources_file=tmp_path / "sources.yaml")
    con = init_facts_db(s)
    ts1 = "2026-11-30T08:00:00Z"
    ts2 = "2026-12-02T08:00:00Z"
    with con:
        con.execute(
            "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, content_hash, processed_at) VALUES (101, 'hq', '环球日报 · 科技版', 'media_or_aggregator', '报道A', 'https://example.org/a', ?, ?, 'ha', ?)",
            (ts1, ts1, ts1),
        )
        con.execute(
            "INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, content_hash, processed_at) VALUES (102, 'hq', '环球日报 · 科技版', 'media_or_aggregator', '报道B', 'https://example.org/b', ?, ?, 'hb', ?)",
            (ts2, ts2, ts2),
        )
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, 101, NULL, 'r1', '0', 'root', 1, '环球日报 · 科技版', 'rootA', ?)", (ts1,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, 101, 1, 'rel1', '1', 'relay', 0, '凤凰网科技', '转述', ?)", (ts1,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at) VALUES (3, 101, 2, 'l1', '1.1', 'leaf', 0, '环球日报', '2026-10', '陈某出席行业技术峰会', ?)", (ts1,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (4, 102, NULL, 'r2', '0', 'root', 1, '环球日报 · 科技版', 'rootB', ?)", (ts2,))
        con.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at) VALUES (5, 102, 4, 'l2', '1', 'leaf', 0, '环球日报', '2026-11-18', '陈某出席行业技术峰会', ?)", (ts2,))

    edges = [{
        "id": 3388,
        "from_claim_id": 3,
        "to_claim_id": 5,
        "from_article_id": 101,
        "to_article_id": 102,
        "from_source_name": "环球日报 · 科技版",
        "to_source_name": "环球日报 · 科技版",
        "from_speaker": "环球日报",
        "to_speaker": "环球日报",
        "from_quote": "陈某出席行业技术峰会",
        "to_quote": "陈某出席行业技术峰会",
        "relation_type": "contradicts",
        "focus_point": "登台日期冲突",
        "rationale": "两篇报道日期不一致",
        "effective_at": ts2,
        "locked": 0,
    }]
    prov = enrich_edges_with_provenance(con, edges, db_prefix="")
    cards = group_relation_cards(con, edges, prov, db_prefix="")
    con.close()

    assert len(cards) == 1
    stances = cards[0]["stances"]
    assert len(stances) == 2
    by_aid = {st["article_id"]: st for st in stances}
    assert by_aid[101]["event_time"] == "2026-10"
    assert by_aid[101]["article_title"] == "报道A"
    assert by_aid[101]["published_at"][:10] == "2026-11-30"
    assert by_aid[101]["article_url"] == "https://example.org/a"
    assert by_aid[101]["relay_chain"] == ["凤凰网科技"]
    assert by_aid[101]["speaker_matches_source"] is True  # 消除同源套娃
    assert by_aid[102]["event_time"] == "2026-11-18"
    assert by_aid[102]["speaker_matches_source"] is True
