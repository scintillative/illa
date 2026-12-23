from __future__ import annotations

from pathlib import Path
import pytest

from illa.config import load_settings, now_utc_iso
from illa.db import open_content, open_facts
from illa.intel.speculations import (
    delete_speculation,
    group_speculation_cards,
    list_speculations,
    run_speculations,
    set_speculation_verdict,
)


def _seed_articles_and_facts(tmp_path: Path):
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    ts = now_utc_iso()
    ccon = open_content(s)
    with ccon:
        ccon.execute(
            "INSERT INTO sources(id, name, kind, url, publisher_mode, created_at, updated_at) VALUES ('hq', '环球财经', 'rss', 'https://example.com/hq', 'media_or_aggregator', ?, ?)",
            (ts, ts),
        )
        ccon.execute(
            "INSERT INTO sources(id, name, kind, url, publisher_mode, created_at, updated_at) VALUES ('digest', '每日科技早报', 'rss', 'https://example.com/digest', 'media_or_aggregator', ?, ?)",
            (ts, ts),
        )
        body1 = "路透社引述四名知情人士报道，多家云厂商正将2027年原定用于采购进口算力芯片的部分预算转向自研替代方案。" * 3
        body2 = "据路透社消息人士称，多家云厂商将2027年采购算力芯片的部分预算转向自研替代方案；另外野村证券预计2027年GDP增长目标定在4.5%左右。" * 3
        ccon.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_text, content_hash, ingest_mode, content_state, published_at, effective_at, created_at)
            VALUES (1, 'hq', 'g1', '环球财经转述路透', 'https://example.com/1', ?, 'h1', 'live', 'full', ?, ?, ?)
            """,
            (body1, ts, ts, ts),
        )
        ccon.execute(
            """
            INSERT INTO articles(id, source_id, guid, title, link, content_text, content_hash, ingest_mode, content_state, published_at, effective_at, created_at)
            VALUES (2, 'digest', 'g2', '早报转述路透与野村', 'https://example.com/2', ?, 'h2', 'live', 'full', ?, ?, ?)
            """,
            (body2, ts, ts, ts),
        )
    ccon.close()

    fcon = open_facts(s)
    with fcon:
        fcon.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
            VALUES (1, 'hq', '环球财经', 'media_or_aggregator', '环球财经转述路透', 'https://example.com/1', ?, ?, 'live', 'h1', 'm', ?)
            """,
            (ts, ts, ts),
        )
        fcon.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
            VALUES (2, 'digest', '每日科技早报', 'media_or_aggregator', '早报转述路透与野村', 'https://example.com/2', ?, ?, 'live', 'h2', 'm', ?)
            """,
            (ts, ts, ts),
        )
    fcon.close()
    return s


def test_speculations_plugin_dedup_and_reextract_protection(tmp_path: Path, monkeypatch) -> None:
    s = _seed_articles_and_facts(tmp_path)

    def fake_chat_json(settings, messages, **kwargs):
        user_text = messages[1]["content"]
        if "环球财经转述路透" in user_text:
            return (
                {
                    "items": [
                        {
                            "accountability_type": "anonymous_backed",
                            "backer": "路透社",
                            "anonymous_source_desc": "四名知情人士",
                            "relayers": ["环球财经"],
                            "kind": "rumor",
                            "prediction": "多家云厂商正将2027年部分算力芯片采购预算转向自研替代方案",
                            "target_timeframe": "2027年",
                            "verification_criteria": "2027年云厂商采购预算是否明显转向自研替代",
                            "quote": "正将2027年原定用于采购进口算力芯片的部分预算转向自研替代方案",
                        }
                    ]
                },
                {},
            )
        return (
            {
                "items": [
                    {
                        "accountability_type": "anonymous_backed",
                        "backer": "路透社",
                        "anonymous_source_desc": "消息人士",
                        "relayers": [],  # 测试媒体聚合源自动补挂到转述链
                        "kind": "rumor",
                        "prediction": "多家云厂商正将2027年部分算力芯片采购预算转向自研替代方案",
                        "target_timeframe": "2027年",
                        "verification_criteria": "2027年云厂商采购预算是否转向自研替代",
                        "quote": "将2027年采购算力芯片的部分预算转向自研替代方案",
                    },
                    {
                        "accountability_type": "named",
                        "backer": "野村证券",
                        "anonymous_source_desc": "",
                        "relayers": ["每日科技早报"],
                        "kind": "forecast",
                        "prediction": "预计2027年GDP增长目标设定在4.5%左右",
                        "target_timeframe": "2027年",
                        "verification_criteria": "2027年官方GDP目标是否为4.5%左右",
                        "quote": "野村证券预计2027年GDP增长目标定在4.5%左右",
                    },
                ]
            },
            {},
        )

    monkeypatch.setattr("illa.llm.chat_json", fake_chat_json)

    stats = run_speculations(s, limit=10, workers=1)
    assert stats == {"processed": 2, "extracted": 3, "failed": 0}

    # 再次运行应命中 plugin_runs 水位，不再重复调用
    stats2 = run_speculations(s, limit=10, workers=1)
    assert stats2 == {"processed": 0, "extracted": 0, "failed": 0}

    rows = list_speculations(s, status="all")
    assert len(rows) == 3

    # 归并卡片：两条路透匿名爆料自动合并为 1 张卡，且转述链包含环球财经与每日科技早报
    cards = group_speculation_cards(rows)
    assert len(cards) == 2
    anon_cards = [c for c in cards if c["accountability_type"] == "anonymous_backed"]
    named_cards = [c for c in cards if c["accountability_type"] == "named"]
    assert len(anon_cards) == 1 and len(named_cards) == 1
    assert anon_cards[0]["backer"] == "路透社"
    assert set(anon_cards[0]["relayers"]) == {"环球财经", "每日科技早报"}
    assert len(anon_cards[0]["sources"]) == 2

    # 人工定态后 force 重抽（且模拟 LLM 措辞微调），定态记录必须保留且不复活重复的 open 条目
    named_id = named_cards[0]["primary_id"]
    assert set_speculation_verdict(s, [named_id], status="verified", note="两会公布目标4.5%") == 1

    def fake_chat_json_rephrased(settings, messages, **kwargs):
        data, usage = fake_chat_json(settings, messages, **kwargs)
        for it in data.get("items", []):
            if it.get("backer") == "野村证券":
                it["prediction"] = "预计北京将2027年GDP增长目标定在4.5%左右"
        return data, usage

    monkeypatch.setattr("illa.llm.chat_json", fake_chat_json_rephrased)
    run_speculations(s, limit=10, workers=1, force=True)
    rows_after = list_speculations(s, status="all")
    assert len(rows_after) == 3
    verified_rows = [r for r in rows_after if r["id"] == named_id]
    assert len(verified_rows) == 1 and verified_rows[0]["status"] == "verified" and verified_rows[0]["locked"] == 1

    # 快捷切回 open 时应自动清空旧 verdict_note 并解锁
    assert set_speculation_verdict(s, [named_id], status="open", note=None) == 1
    reopened = [r for r in list_speculations(s, status="open") if r["id"] == named_id][0]
    assert reopened["verdict_note"] is None and reopened["locked"] == 0

    # 删除测试
    assert delete_speculation(s, [named_id]) == 1
    assert len(list_speculations(s, status="all")) == 2


def test_speculation_grouping_guards_and_event_verdict_decay(tmp_path: Path) -> None:
    from illa.intel.events import set_event_verdict

    # 跨年份与反极性预测不应误合并
    cards = group_speculation_cards([
        {
            "id": 1, "article_id": 1, "spec_key": "k1", "accountability_type": "named",
            "backer": "野村证券", "anonymous_source_desc": "", "relayers": ["A"],
            "kind": "forecast", "prediction": "预计2026年中国GDP增长目标定在4.8%左右",
            "target_timeframe": "2026年", "verification_criteria": "", "status": "open",
            "verdict_note": "", "locked": 0, "effective_at": "2026-12-01T00:00:00Z",
            "source_id": "a", "source_name": "A", "article_title": "T1", "quote": "",
        },
        {
            "id": 2, "article_id": 2, "spec_key": "k2", "accountability_type": "named",
            "backer": "野村证券", "anonymous_source_desc": "", "relayers": ["B"],
            "kind": "forecast", "prediction": "预计2027年中国GDP增长目标定在4.5%左右",
            "target_timeframe": "2027年", "verification_criteria": "", "status": "open",
            "verdict_note": "", "locked": 0, "effective_at": "2026-12-02T00:00:00Z",
            "source_id": "b", "source_name": "B", "article_title": "T2", "quote": "",
        },
        {
            "id": 3, "article_id": 3, "spec_key": "k3", "accountability_type": "named",
            "backer": "苹果", "anonymous_source_desc": "", "relayers": ["A"],
            "kind": "commitment", "prediction": "苹果将于明年推出折叠屏手机产品线",
            "target_timeframe": "2027年", "verification_criteria": "", "status": "open",
            "verdict_note": "", "locked": 0, "effective_at": "2026-12-01T00:00:00Z",
            "source_id": "a", "source_name": "A", "article_title": "T3", "quote": "",
        },
        {
            "id": 4, "article_id": 4, "spec_key": "k4", "accountability_type": "named",
            "backer": "苹果", "anonymous_source_desc": "", "relayers": ["B"],
            "kind": "commitment", "prediction": "苹果明年不会推出折叠屏手机产品线",
            "target_timeframe": "2027年", "verification_criteria": "", "status": "open",
            "verdict_note": "", "locked": 0, "effective_at": "2026-12-02T00:00:00Z",
            "source_id": "b", "source_name": "B", "article_title": "T4", "quote": "",
        },
    ])
    assert len(cards) == 4

    # 空库调用 set_event_verdict 不误建 facts.db
    s_empty = load_settings(data_dir=tmp_path / "empty_data", sources_file=tmp_path / "sources.yaml")
    assert set_event_verdict(s_empty, 1, "test", status="resolved") is False
    assert not s_empty.facts_db.exists()

    # 已有事件改状态且清空旧裁定时，必须先结算旧热度衰减
    s = _seed_articles_and_facts(tmp_path)
    fcon = open_facts(s)
    with fcon:
        ev_id = fcon.execute(
            """
            INSERT INTO events(cluster_key, title, summary, first_effective_at, last_effective_at, unique_sources, claim_count, contradiction_count, heat_score, status, verdict, created_at, updated_at)
            VALUES ('k_old', '老事件', '摘要', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 2, 2, 0, 100.0, 'resolved', '旧结论', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        ).lastrowid
    fcon.close()
    assert set_event_verdict(s, ev_id, "", status="open") is True
    fcon = open_facts(s, readonly=True)
    row = fcon.execute("SELECT heat_score, status, verdict FROM events WHERE id = ?", (ev_id,)).fetchone()
    fcon.close()
    assert row["status"] == "open" and row["verdict"] is None
    assert float(row["heat_score"]) < 1.0  # 经过长周期衰减，不会以 100.0 冲回榜首


def test_web_speculations_and_curation_routes(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    httpx = pytest.importorskip("httpx")
    from illa.web.app import create_app

    s = _seed_articles_and_facts(tmp_path)
    ts = now_utc_iso()
    fcon = open_facts(s)
    with fcon:
        c1 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p1', '1', 'leaf', 0, '路透社', '说法A', ?)",
            (ts,),
        ).lastrowid
        c2 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, NULL, 'p2', '1', 'leaf', 0, '野村证券', '说法B', ?)",
            (ts,),
        ).lastrowid
        edge_id = fcon.execute(
            """
            INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, focus_point, rationale, created_by, locked, effective_at, recorded_at)
            VALUES (?, ?, 1, 2, '说法A', '说法B', 'contradicts', '焦点', '互斥说明', 'llm', 0, ?, ?)
            """,
            (c1, c2, ts, ts),
        ).lastrowid
        ev_id = fcon.execute(
            """
            INSERT INTO events(cluster_key, title, summary, first_effective_at, last_effective_at, unique_sources, claim_count, contradiction_count, heat_score, status, created_at, updated_at)
            VALUES ('k1', '测试事件', '摘要', ?, ?, 2, 2, 1, 5.0, 'open', ?, ?)
            """,
            (ts, ts, ts, ts),
        ).lastrowid
        fcon.execute("INSERT INTO event_claims(event_id, claim_id, article_id, source_id) VALUES (?, ?, 1, 'hq')", (ev_id, c1))
        fcon.execute("INSERT INTO event_claims(event_id, claim_id, article_id, source_id) VALUES (?, ?, 2, 'digest')", (ev_id, c2))
        spec_id = fcon.execute(
            """
            INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, anonymous_source_desc, relayers_json, kind, prediction, target_timeframe, verification_criteria, quote, status, locked, effective_at, created_at, updated_at)
            VALUES (2, 'sk1', 'named', '野村证券', '', '["每日科技早报"]', 'forecast', '预计2027年GDP目标4.5%', '2027年', '官方公布目标', '原文', 'open', 0, ?, ?, ?)
            """,
            (ts, ts, ts),
        ).lastrowid
    fcon.close()

    monkeypatch.setenv("ILLA_WEB_PASSWORD", "pw123")
    monkeypatch.delenv("ILLA_WEB_PUBLIC", raising=False)
    app = create_app(s)

    async def _run_authed():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_login = await client.post("/login", data={"pw": "pw123"}, follow_redirects=False)
            assert r_login.status_code == 303

            # 预测账本页渲染
            r_spec = await client.get("/speculations")
            assert r_spec.status_code == 200
            assert "野村证券" in r_spec.text and "实名预测" in r_spec.text
            assert "script-src 'self'" in r_spec.headers.get("content-security-policy", "")

            # Web 轻纠偏：标为应验
            r_v = await client.post(
                "/speculations/verdict",
                data={"spec_ids": str(spec_id), "status": "verified", "note": "已兑现", "from": "/speculations"},
                follow_redirects=False,
            )
            assert r_v.status_code == 303
            assert list_speculations(s, status="verified")[0]["verdict_note"] == "已兑现"

            # Web 轻纠偏：事件人工裁定
            r_ev = await client.post(
                f"/events/{ev_id}/verdict",
                data={"verdict": "以官方发布为准", "status": "resolved"},
                follow_redirects=False,
            )
            assert r_ev.status_code == 303
            fcon_r = open_facts(s, readonly=True)
            ev_row = fcon_r.execute("SELECT status, verdict FROM events WHERE id = ?", (ev_id,)).fetchone()
            fcon_r.close()
            assert ev_row["status"] == "resolved" and ev_row["verdict"] == "以官方发布为准"

            # Web 轻纠偏：锁边 -> 删除边（并同步重算事件 contradiction_count）
            r_lk = await client.post("/edges/action", data={"edge_ids": str(edge_id), "action": "lock", "from": "/edges"}, follow_redirects=False)
            assert r_lk.status_code == 303
            fcon_r = open_facts(s, readonly=True)
            assert fcon_r.execute("SELECT locked FROM claim_relations WHERE id = ?", (edge_id,)).fetchone()["locked"] == 1
            fcon_r.close()

            r_dl = await client.post("/edges/action", data={"edge_ids": str(edge_id), "action": "delete", "from": "/edges"}, follow_redirects=False)
            assert r_dl.status_code == 303
            fcon_r = open_facts(s, readonly=True)
            assert fcon_r.execute("SELECT COUNT(*) FROM claim_relations WHERE id = ?", (edge_id,)).fetchone()[0] == 0
            assert fcon_r.execute("SELECT contradiction_count FROM events WHERE id = ?", (ev_id,)).fetchone()["contradiction_count"] == 0
            fcon_r.close()

    asyncio.run(_run_authed())

    # 公开只读模式必须拦截全部新增写路由
    monkeypatch.setenv("ILLA_WEB_PUBLIC", "1")
    pub_app = create_app(s)

    async def _run_public():
        transport = httpx.ASGITransport(app=pub_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as pub_client:
            r_get = await pub_client.get("/speculations")
            assert r_get.status_code == 200
            assert "/speculations/verdict" not in r_get.text
            assert (await pub_client.post("/speculations/verdict", data={"spec_ids": str(spec_id), "status": "refuted"})).status_code == 403
            assert (await pub_client.post("/speculations/delete", data={"spec_ids": str(spec_id)})).status_code == 403
            assert (await pub_client.post("/edges/action", data={"edge_ids": "1", "action": "lock"})).status_code == 403
            assert (await pub_client.post(f"/events/{ev_id}/verdict", data={"verdict": "x"})).status_code == 403

    asyncio.run(_run_public())


def test_cost_and_perf_optimizations(tmp_path: Path, monkeypatch) -> None:
    from illa.intel.cleanup import run_entity_cleanup
    from illa.intel.correlate import _prune_context_trees_for_verify
    from illa.intel.entities import get_or_create_entity
    from illa.text_chunk import split_text_chunks

    # 1. cleanup 分量签名缓存：未变更分量二次运行不重复调 LLM，force=True 可强制重审
    s = load_settings(data_dir=tmp_path / "opt_data", sources_file=tmp_path / "sources.yaml")
    ts = now_utc_iso()
    fcon = open_facts(s)
    with fcon:
        e1 = get_or_create_entity(fcon, "OpenAI", "org")
        e2 = get_or_create_entity(fcon, "OpenAI Research", "org")
        assert e1 != e2
        fcon.execute(
            "INSERT INTO ingest_log(article_id, source_id, title, published_at, effective_at, content_hash, processed_at) VALUES (1, 's1', 't', ?, ?, 'h1', ?)",
            (ts, ts, ts),
        )
        cid = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p1', '1', 'leaf', 0, 'OpenAI', '发布新模型', ?)",
            (ts,),
        ).lastrowid
        fcon.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'OpenAI', 'subject')", (cid, e1, e1))
        fcon.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'OpenAI Research', 'object')", (cid, e2, e2))
    fcon.close()

    calls = {"n": 0}

    def fake_cleanup_llm(settings, messages, **kwargs):
        calls["n"] += 1
        return {"merges": [], "uncertain": []}, {}

    monkeypatch.setattr("illa.intel.cleanup.chat_json", fake_cleanup_llm)
    assert run_entity_cleanup(s, workers=1) == 0
    assert calls["n"] == 1
    assert run_entity_cleanup(s, workers=1) == 0
    assert calls["n"] == 1
    assert run_entity_cleanup(s, workers=1, force=True) == 0
    assert calls["n"] == 2

    # 2. 方案 A 亮灯过滤：has_speculation=0 的文章零 LLM 跳过并记水位，has_speculation=1 正常调 LLM
    s2 = _seed_articles_and_facts(tmp_path / "flag_test")
    fcon2 = open_facts(s2)
    with fcon2:
        fcon2.execute("UPDATE ingest_log SET has_speculation = 0 WHERE article_id = 1")
        fcon2.execute("UPDATE ingest_log SET has_speculation = 1 WHERE article_id = 2")
    fcon2.close()

    spec_calls: list[str] = []

    def fake_spec_llm(settings, messages, **kwargs):
        spec_calls.append(messages[1]["content"])
        return {"items": []}, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_spec_llm)
    st_res = run_speculations(s2, limit=10, workers=1)
    assert st_res["processed"] == 2 and st_res["failed"] == 0
    assert len(spec_calls) == 1  # article 1 因 has_speculation=0 未调 LLM，仅 article 2 调用
    assert "早报转述路透与野村" in spec_calls[0]

    # 长文按段落分段，保留中段内容不再挖空
    long_text = ("开头背景\n\n" * 400) + ("中段关键预测：明年Q2发布新芯片\n\n") + ("结尾结论预估明年发布\n\n" * 400)
    chunks = split_text_chunks(long_text, max_chars=2000, overlap_chars=200)
    assert len(chunks) >= 2
    assert any("中段关键预测" in c for c in chunks)
    assert "开头背景" in chunks[0] and "结尾结论预估明年发布" in chunks[-1]

    # 3. 二审反方辩护局部子树裁剪：>15 节点时仅保留目标分支与 root
    meta = {1: {"node_role": "root", "parent_id": None}}
    lines = ["### 文章 article_id=1", "- id=1 (role=root): 发布"]
    for i in range(2, 22):
        meta[i] = {"node_role": "leaf", "parent_id": 1}
        lines.append(f"- id={i} (role=leaf): 分支 {i}")
    pruned = _prune_context_trees_for_verify("\n".join(lines), meta, {5})
    assert "- id=1 " in pruned and "- id=5 " in pruned
    assert "- id=18 " not in pruned


def test_verify_speculations_recall_cache_guards_and_manual_override(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from dataclasses import replace
    from illa.intel.speculations import verify_speculations

    s = replace(
        load_settings(data_dir=tmp_path / "verify_data", sources_file=tmp_path / "sources.yaml"),
        embed_api_key="test-emb-key",
        embed_model="test-bge",
        llm_api_key="test-llm-key",
        llm_model="test-llm",
    )
    fcon = open_facts(s)
    v_match = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float16)
    v_other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float16)
    with fcon:
        # art 1: 预测原文 (2026-11-25)
        # art 2: 同日更早文章 (2026-11-20) -> 不应被召回
        # art 3: 后续实锤报道 (2026-12-16) -> 应被召回
        # art 4: 后续无关报道 (2026-12-17) -> 向量正交，不应被召回
        for aid, eff, title, chash in [
            (1, "2026-11-25T10:00:00Z", "双城论坛计划延后至12月", "h1"),
            (2, "2026-11-20T10:00:00Z", "早期双城论坛传闻", "h2"),
            (3, "2026-12-16T10:00:00Z", "双城论坛落幕 上海副市长出席", "h3"),
            (4, "2026-12-17T10:00:00Z", "国际油价小幅波动", "h4"),
        ]:
            fcon.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, 'zb', '联合早报', 'media_or_aggregator', ?, ?, ?, ?, 'live', ?, 'm', ?)
                """,
                (aid, title, f"https://example.com/{aid}", eff, eff, chash, eff),
            )
        c1 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p1', '1', 'leaf', 0, '台北市政府', '双城论坛计划12月举行', '2026-11-25T10:00:00Z')"
        ).lastrowid
        c2 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, NULL, 'p2', '1', 'leaf', 0, '媒体', '早先讨论双城论坛', '2026-11-20T10:00:00Z')"
        ).lastrowid
        c3 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (3, NULL, 'p3', '1', 'leaf', 0, '联合早报', '上海副市长卢山率团出席双城论坛并落幕', '2026-12-16T10:00:00Z')"
        ).lastrowid
        c4 = fcon.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (4, NULL, 'p4', '1', 'leaf', 0, '路透社', '国际油价小幅波动', '2026-12-17T10:00:00Z')"
        ).lastrowid
        for cid, aid, eff, vec in [
            (c1, 1, "2026-11-25T10:00:00Z", v_match),
            (c2, 2, "2026-11-20T10:00:00Z", v_match),
            (c3, 3, "2026-12-16T10:00:00Z", v_match),
            (c4, 4, "2026-12-17T10:00:00Z", v_other),
        ]:
            fcon.execute(
                "INSERT INTO claim_embeddings(claim_id, article_id, effective_at, model_id, vec) VALUES (?, ?, ?, 'test-bge', ?)",
                (cid, aid, eff, vec.tobytes()),
            )
        spec1 = fcon.execute(
            """
            INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, anonymous_source_desc, relayers_json, kind, prediction, target_timeframe, verification_criteria, quote, status, locked, effective_at, created_at, updated_at)
            VALUES (1, 'sk_forum', 'named', '台北市政府', '', '["联合早报"]', 'commitment', '双城论坛将延后至12月举行', '2026年12月', '12月是否实际举办', '延后至12月举行', 'open', 0, '2026-11-25T10:00:00Z', '2026-11-25T10:00:00Z', '2026-11-25T10:00:00Z')
            """
        ).lastrowid
        spec2 = fcon.execute(
            """
            INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, anonymous_source_desc, relayers_json, kind, prediction, target_timeframe, verification_criteria, quote, status, locked, effective_at, created_at, updated_at)
            VALUES (1, 'sk_locked', 'named', '人工锁定主体', '', '[]', 'forecast', '一条已被人工锁定的预测', '2026年12月', '标准', '原文', 'open', 1, '2026-11-25T10:00:00Z', '2026-11-25T10:00:00Z', '2026-11-25T10:00:00Z')
            """
        ).lastrowid
    fcon.close()

    monkeypatch.setattr(
        "illa.llm.embed_texts",
        lambda settings, texts: [v_match for _ in texts],
    )

    # 1. dry_run 只补向量与粗筛，不调 LLM、不改状态
    dry = verify_speculations(s, workers=1, dry_run=True)
    assert dry["embedded"] == 1  # spec2 已 locked=1 不进入自动池
    assert dry["candidates"] == 1
    assert len(dry["previews"]) == 1
    # 严禁自证 (art 1) 与倒灌历史 (art 2)，只召回 art 3
    assert [c["article_id"] for c in dry["previews"][0]["candidates"]] == [3]

    # 2. 低/中置信度或幻觉 ID 拦截：保持 open 并写入已评缓存，二次运行零 LLM 调用
    llm_calls = {"n": 0}

    def fake_judge_low(settings, messages, **kwargs):
        llm_calls["n"] += 1
        return {
            "verdict": "verified",
            "confidence": "medium",
            "evidence_claim_id": c3,
            "evidence_article_id": 3,
            "note": "不够确定",
        }, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_judge_low)
    st_mid = verify_speculations(s, workers=1)
    assert st_mid["checked"] == 1 and st_mid["updated"] == 0
    assert llm_calls["n"] == 1

    # 二次运行命中 speculation_evaluated 缓存，不再调 LLM
    st_cached = verify_speculations(s, workers=1)
    assert st_cached["candidates"] == 0 and st_cached["checked"] == 0
    assert llm_calls["n"] == 1

    # 3. force=True + 高置信度：自动定态 verified、verdict_source='auto'、locked=0，附带证据文章
    def fake_judge_high(settings, messages, **kwargs):
        llm_calls["n"] += 1
        return {
            "verdict": "verified",
            "confidence": "high",
            "evidence_claim_id": c3,
            "evidence_article_id": 999999,  # 故意错填，代码应以 claim_id 对应的真实 article_id=3 为准
            "note": "联合早报12月16日报道双城论坛已落幕",
        }, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_judge_high)
    st_ok = verify_speculations(s, workers=1, force=True)
    assert st_ok["checked"] == 1 and st_ok["updated"] == 1 and st_ok["verified"] == 1

    rows = list_speculations(s, status="verified")
    assert len(rows) == 1
    r = rows[0]
    assert r["id"] == spec1
    assert r["verdict_source"] == "auto"
    assert r["locked"] == 0
    assert r["evidence_article_id"] == 3
    assert r["evidence_claim_id"] == c3
    assert r["evidence_title"] == "双城论坛落幕 上海副市长出席"

    # 4. 人工覆盖并锁定后，verdict_source 变为 manual、locked=1，且旧自动 evidence 字段被清空
    assert set_speculation_verdict(s, [spec1], status="refuted", note="人工复核认为不算完全兑现") == 1
    refuted = list_speculations(s, status="refuted")[0]
    assert refuted["verdict_source"] == "manual" and refuted["locked"] == 1
    assert refuted["evidence_article_id"] is None and refuted["evidence_claim_id"] is None
    assert spec2 > 0


def test_verify_speculations_hardening_guards(tmp_path: Path, monkeypatch) -> None:
    """覆盖：primary_id 漂移防缓存穿透与重算向量、双路召回穿透预告、bool/字符串/幻觉ID拦截、并发删除防外键崩溃、快捷按钮清旧自动备注。"""
    import numpy as np
    from dataclasses import replace
    from illa.intel.speculations import _judge_speculation_card, verify_speculations

    s = replace(
        load_settings(data_dir=tmp_path / "hard_data", sources_file=tmp_path / "sources.yaml"),
        embed_api_key="test-emb-key",
        embed_model="test-bge",
        llm_api_key="test-llm-key",
        llm_model="test-llm",
    )
    fcon = open_facts(s)
    v_spec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float16)
    v_teaser = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float16)  # ~0.99 复读机预告
    v_result = np.array([0.75, 0.66, 0.0, 0.0], dtype=np.float16)  # ~0.75 最新结果报道
    with fcon:
        for aid, eff, title in [
            (1, "2026-11-25T00:00:00Z", "预测首发"),
            (2, "2026-11-28T00:00:00Z", "预测二次转述"),
            (10, "2026-12-01T00:00:00Z", "预告复读1"),
            (11, "2026-12-02T00:00:00Z", "预告复读2"),
            (12, "2026-12-03T00:00:00Z", "预告复读3"),
            (20, "2026-12-22T00:00:00Z", "最终结果落地报道"),
        ]:
            fcon.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, 'zb', '联合早报', 'media_or_aggregator', ?, ?, ?, ?, 'live', ?, 'm', ?)
                """,
                (aid, title, f"https://example.com/{aid}", eff, eff, f"h{aid}", eff),
            )
        for aid, eff, vec, txt in [
            (10, "2026-12-01T00:00:00Z", v_teaser, "预告1：将于12月下旬访京"),
            (11, "2026-12-02T00:00:00Z", v_teaser, "预告2：将于12月下旬访京"),
            (12, "2026-12-03T00:00:00Z", v_teaser, "预告3：将于12月下旬访京"),
            (20, "2026-12-22T00:00:00Z", v_result, "结果：高层正式会见代表团"),
        ]:
            cid = fcon.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, ?, '1', 'leaf', 0, '联合早报', ?, ?)",
                (aid, f"p{aid}", txt, eff),
            ).lastrowid
            fcon.execute(
                "INSERT INTO claim_embeddings(claim_id, article_id, effective_at, model_id, vec) VALUES (?, ?, ?, 'test-bge', ?)",
                (cid, aid, eff, vec.tobytes()),
            )
        spec_old = fcon.execute(
            """
            INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, anonymous_source_desc, relayers_json, kind, prediction, target_timeframe, verification_criteria, quote, status, locked, effective_at, created_at, updated_at)
            VALUES (1, 'sk_visit', 'named', '关经联', '', '["联合早报"]', 'commitment', '代表团将于12月下旬访问北京并会见高官', '2026-12', '是否会见高官', '访京', 'open', 0, '2026-11-25T00:00:00Z', '2026-11-25T00:00:00Z', '2026-11-25T00:00:00Z')
            """
        ).lastrowid
    fcon.close()

    emb_calls = {"n": 0}

    def fake_embed(settings, texts):
        emb_calls["n"] += len(texts)
        return [v_spec for _ in texts]

    monkeypatch.setattr("illa.llm.embed_texts", fake_embed)

    # 1. 双路召回（top_k=2）：1 条最新优先（必中 art#20 结果报道）+ 1 条相似度优先（预告），不被 3 篇 0.99 预告挤掉
    dry = verify_speculations(s, workers=1, sim_threshold=0.65, top_k=2, dry_run=True)
    assert emb_calls["n"] == 1
    cand_aids = [c["article_id"] for c in dry["previews"][0]["candidates"]]
    assert 20 in cand_aids

    # 2. 跑一轮判定为 open 写入缓存后，新增转述文章导致 primary_id 漂移，不得重复算向量或缓存穿透
    llm_calls = {"n": 0}
    monkeypatch.setattr(
        "illa.llm.chat_json",
        lambda settings, messages, **kwargs: (
            llm_calls.__setitem__("n", llm_calls["n"] + 1)
            or {"verdict": "open", "confidence": "low", "evidence_claim_id": None, "evidence_article_id": None, "note": ""},
            {},
        ),
    )
    st1 = verify_speculations(s, workers=1, sim_threshold=0.65, top_k=10)
    assert st1["checked"] == 1 and llm_calls["n"] == 1

    fcon = open_facts(s)
    with fcon:
        fcon.execute(
            """
            INSERT INTO claim_speculations(article_id, spec_key, accountability_type, backer, anonymous_source_desc, relayers_json, kind, prediction, target_timeframe, verification_criteria, quote, status, locked, effective_at, created_at, updated_at)
            VALUES (2, 'sk_visit', 'named', '关经联', '', '["联合早报"]', 'commitment', '代表团将于12月下旬访问北京并会见高官', '2026-12', '是否会见高官', '访京', 'open', 0, '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z', '2026-11-28T00:00:00Z')
            """
        )
    fcon.close()
    st2 = verify_speculations(s, workers=1, sim_threshold=0.65, top_k=10)
    assert st2["embedded"] == 0 and st2["candidates"] == 0 and llm_calls["n"] == 1

    # 3. ID 校验边界：bool 拒绝、字符串数字兼容、claim_id 幻觉不降级信任 article_id
    cands_mock = [
        {"claim_id": 1, "article_id": 20, "similarity": 0.8, "effective_at": "2026-12-22T00:00:00Z", "source_name": "早报", "publisher_mode": "media_or_aggregator", "is_firsthand": 0, "article_title": "T", "speaker": "S", "content": "C"}
    ]
    card_mock = {"backer": "关经联", "accountability_type": "named", "kind": "commitment", "effective_at": "2026-11-25T00:00:00Z", "target_timeframe": "2026-12", "prediction": "P", "verification_criteria": "V", "sources": []}
    # bool True 不得被当成 int 1
    monkeypatch.setattr("illa.llm.chat_json", lambda *a, **kw: ({"verdict": "verified", "confidence": "high", "evidence_claim_id": True, "evidence_article_id": 20, "note": "x"}, {}))
    assert _judge_speculation_card(s, card_mock, cands_mock)["verdict"] == "open"
    # 幻觉 claim_id 不得降级信任 article_id=20
    monkeypatch.setattr("illa.llm.chat_json", lambda *a, **kw: ({"verdict": "verified", "confidence": "high", "evidence_claim_id": 99999, "evidence_article_id": 20, "note": "x"}, {}))
    assert _judge_speculation_card(s, card_mock, cands_mock)["verdict"] == "open"
    # 字符串数字 "1" 应正常解析放行
    monkeypatch.setattr("illa.llm.chat_json", lambda *a, **kw: ({"verdict": "verified", "confidence": "high", "evidence_claim_id": "1", "evidence_article_id": "20", "note": "已会见"}, {}))
    res_str = _judge_speculation_card(s, card_mock, cands_mock)
    assert res_str["verdict"] == "verified" and res_str["evidence_claim_id"] == 1 and res_str["evidence_article_id"] == 20

    # 4. 快捷按钮改判不同状态时清空旧自动 verdict_note 与 evidence
    fcon = open_facts(s)
    with fcon:
        fcon.execute(
            "UPDATE claim_speculations SET status='verified', verdict_source='auto', verdict_note='自动应验备注', evidence_article_id=20, locked=0 WHERE id=?",
            (spec_old,),
        )
    fcon.close()
    assert set_speculation_verdict(s, [spec_old], status="refuted", note=None) == 1
    row_ref = [r for r in list_speculations(s, status="refuted") if r["id"] == spec_old][0]
    assert row_ref["verdict_note"] is None and row_ref["evidence_article_id"] is None and row_ref["locked"] == 1

    # 5. 并发删除预测不触发外键 IntegrityError
    def fake_judge_with_concurrent_delete(settings, messages, **kwargs):
        delete_speculation(s, [spec_old + 1])  # LLM 运行期间并发删除剩余 open 预测
        return {"verdict": "verified", "confidence": "high", "evidence_claim_id": 1, "evidence_article_id": 20, "note": "x"}, {}

    monkeypatch.setattr("illa.llm.chat_json", fake_judge_with_concurrent_delete)
    # 不会抛出 sqlite3.IntegrityError
    verify_speculations(s, workers=1, sim_threshold=0.65, top_k=10, force=True)
