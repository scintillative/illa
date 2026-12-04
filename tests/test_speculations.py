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
            assert "野村证券" in r_spec.text and "实名兜底" in r_spec.text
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
