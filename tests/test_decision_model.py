"""原生决策模型（System One）接入 correlate 门卫与 cleanup 认亲三区处理的单元测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from illa.config import load_settings
from illa.db import open_facts
from illa.intel.cleanup import run_entity_cleanup
from illa.intel.correlate import run_correlate
from illa.llm import decide_systemone


def _make_settings(tmp_path: Path, **overrides: Any):
    base = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    return replace(base, llm_api_key="test-key", **overrides)


def test_decision_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s0 = load_settings(data_dir=tmp_path / "d0", sources_file=tmp_path / "s.yaml")
    assert s0.has_decision is False
    assert s0.decision_model == ""
    assert s0.decision_correlate_gate_threshold == 0.15
    assert s0.decision_cleanup_merge_threshold == 0.85
    assert s0.decision_cleanup_skip_threshold == 0.15

    monkeypatch.setenv("ILLA_DECISION_MODEL", "jev-1.13-free")
    monkeypatch.setenv("ILLA_DECISION_CORRELATE_GATE_THRESHOLD", "0.20")
    monkeypatch.setenv("ILLA_DECISION_CLEANUP_MERGE_THRESHOLD", "0.90")
    monkeypatch.setenv("ILLA_DECISION_CLEANUP_SKIP_THRESHOLD", "0.10")
    s1 = load_settings(data_dir=tmp_path / "d1", sources_file=tmp_path / "s.yaml")
    assert s1.has_decision is True
    assert s1.decision_model == "jev-1.13-free"
    assert s1.decision_correlate_gate_threshold == 0.20
    assert s1.decision_cleanup_merge_threshold == 0.90
    assert s1.decision_cleanup_skip_threshold == 0.10


def test_decide_systemone_ok_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s = _make_settings(
        tmp_path,
        decision_model="jev-1.13-free",
        decision_base_url="https://opencode.ai/inference/systemone/v1/",
    )

    captured: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, resp_fn):
            self._resp_fn = resp_fn

        def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: float):
            captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return self._resp_fn()

    monkeypatch.setattr(
        "illa.llm._get_shared_client",
        lambda: _FakeClient(lambda: _FakeResp(200, {"answers": {"q1": {"type": "noul", "noul": 0.91}}})),
    )
    ans = decide_systemone(s, "ctx", {"q1": {"type": "noul", "instructions": "test"}})
    assert ans == {"q1": {"type": "noul", "noul": 0.91}}
    assert captured[0]["url"] == "https://opencode.ai/inference/systemone/v1/systemone"
    assert captured[0]["headers"]["Authorization"] == "Bearer public"

    # 故障时返回 None（不抛异常）
    def _boom():
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr("illa.llm._get_shared_client", lambda: _FakeClient(_boom))
    monkeypatch.setattr("illa.llm.time.sleep", lambda _x: None)
    assert decide_systemone(s, "ctx", {"q1": {"type": "noul", "instructions": "test"}}) is None


def _seed_two_articles(con, *, shared_cve: bool = False) -> None:
    with con:
        for aid, src, title in [
            (1, "src_a", "新闻A"),
            (2, "src_b", "新闻B"),
        ]:
            con.execute(
                """
                INSERT INTO ingest_log(
                    article_id, source_id, source_name, publisher_mode, title,
                    article_url, published_at, first_seen_at, effective_at,
                    ingest_mode, content_hash, correlated_hash, extractor_id, processed_at
                ) VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, '2026-12-01T00:00:00Z',
                          '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z', 'live', ?, NULL, 'test', '2026-12-01T00:00:00Z')
                """,
                (aid, src, src, title, f"https://example.com/{aid}", f"hash_{aid}"),
            )
            con.execute(
                """
                INSERT INTO claims(id, article_id, parent_id, node_code, node_role, is_firsthand, speaker, content, path_key, created_at)
                VALUES (?, ?, NULL, '0', 'root', 0, ?, ?, ?, '2026-12-01T00:00:00Z')
                """,
                (aid * 10, aid, src, title, f"root:{aid}"),
            )
            con.execute(
                """
                INSERT INTO claims(id, article_id, parent_id, node_code, node_role, is_firsthand, speaker, content, path_key, created_at)
                VALUES (?, ?, ?, '1', 'leaf', 0, ?, ?, ?, '2026-12-01T00:00:00Z')
                """,
                (aid * 10 + 1, aid, aid * 10, src, f"某具体机构发布了测试声明 {aid}", f"leaf:{aid}"),
            )
        # 共享低频实体触发召回
        con.execute(
            "INSERT INTO entities(id, canonical_name, entity_type) VALUES (1, '稀缺测试机构XYZ', 'org')"
        )
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, role, raw_mention) VALUES (11, 1, 1, 'subject', '稀缺测试机构XYZ')")
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, role, raw_mention) VALUES (21, 1, 1, 'subject', '稀缺测试机构XYZ')")
        if shared_cve:
            con.execute("INSERT INTO claim_refs(claim_id, article_id, ref_type, ref_value) VALUES (11, 1, 'cve', 'CVE-2026-9999')")
            con.execute("INSERT INTO claim_refs(claim_id, article_id, ref_type, ref_value) VALUES (21, 2, 'cve', 'CVE-2026-9999')")


def test_correlate_decision_gate_drops_unrelated_and_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s = _make_settings(tmp_path, decision_model="jev-1.13-free", decision_correlate_gate_threshold=0.15)
    con = open_facts(s)
    _seed_two_articles(con, shared_cve=False)
    con.close()

    llm_calls: list[Any] = []
    monkeypatch.setattr("illa.intel.correlate.chat_json", lambda *a, **kw: llm_calls.append(1) or ({"relations": []}, {}))
    monkeypatch.setattr(
        "illa.intel.correlate.decide_systemone",
        lambda *_a, **_kw: {"has_relation": {"type": "noul", "noul": 0.03}},
    )

    edges = run_correlate(s, limit=10, workers=1)
    assert edges == 0
    assert llm_calls == []  # 被门卫拦截，完全未调主 LLM

    con = open_facts(s)
    ep = con.execute("SELECT art_a, art_b FROM evaluated_pairs").fetchall()
    con.close()
    assert [(int(r["art_a"]), int(r["art_b"])) for r in ep] == [(1, 2)]


def test_correlate_decision_gate_allows_related_and_hard_anchor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1) 硬锚点应直接跳过门卫放行给主 LLM
    s = _make_settings(tmp_path / "case1", decision_model="jev-1.13-free", decision_correlate_gate_threshold=0.15)
    con = open_facts(s)
    _seed_two_articles(con, shared_cve=True)
    con.close()

    gate_calls: list[Any] = []
    llm_calls: list[Any] = []
    monkeypatch.setattr(
        "illa.intel.correlate.decide_systemone",
        lambda *_a, **_kw: gate_calls.append(1) or {"has_relation": {"type": "noul", "noul": 0.01}},
    )
    monkeypatch.setattr("illa.intel.correlate.chat_json", lambda *_a, **_kw: llm_calls.append(1) or ({"relations": []}, {}))

    run_correlate(s, limit=10, workers=1)
    assert gate_calls == []
    assert len(llm_calls) == 1

    # 2) 决策模型故障返回 None 时应优雅回退给主 LLM
    s2 = _make_settings(tmp_path / "case2", decision_model="jev-1.13-free", decision_correlate_gate_threshold=0.15)
    con2 = open_facts(s2)
    _seed_two_articles(con2, shared_cve=False)
    con2.close()

    llm_calls2: list[Any] = []
    monkeypatch.setattr("illa.intel.correlate.decide_systemone", lambda *_a, **_kw: None)
    monkeypatch.setattr("illa.intel.correlate.chat_json", lambda *_a, **_kw: llm_calls2.append(1) or ({"relations": []}, {}))

    run_correlate(s2, limit=10, workers=1)
    assert len(llm_calls2) == 1


def _seed_cleanup_entities(con) -> None:
    ts = "2026-12-01T00:00:00Z"
    with con:
        con.execute(
            """
            INSERT INTO ingest_log(
                article_id, source_id, source_name, publisher_mode, title,
                article_url, published_at, first_seen_at, effective_at,
                ingest_mode, content_hash, correlated_hash, extractor_id, processed_at
            ) VALUES (1, 'src_a', 'src_a', 'media_or_aggregator', 't',
                      'https://example.com/1', ?, ?, ?, 'live', 'h1', NULL, 'test', ?)
            """,
            (ts, ts, ts, ts),
        )
        con.execute(
            """
            INSERT INTO claims(id, article_id, parent_id, node_code, node_role, is_firsthand, speaker, content, path_key, created_at)
            VALUES (10, 1, NULL, '1', 'leaf', 0, 'src_a', 'AlphaCorp 发布了云服务', 'p1', ?)
            """,
            (ts,),
        )
        con.execute("INSERT INTO entities(id, canonical_name, entity_type) VALUES (1, 'AlphaCorp', 'org')")
        con.execute("INSERT INTO entities(id, canonical_name, entity_type) VALUES (2, 'AlphaCorp Inc', 'org')")
        con.execute("INSERT INTO entities(id, canonical_name, entity_type) VALUES (3, 'AlphaCorp Cloud', 'org')")
        for eid, name in [(1, "AlphaCorp"), (2, "AlphaCorp Inc"), (3, "AlphaCorp Cloud")]:
            con.execute(
                "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, role, raw_mention) VALUES (10, ?, ?, 'subject', ?)",
                (eid, eid, name),
            )
        # 锁定实体 2，验证合并方向尊重 locked=1（1 -> 2 而不是 2 -> 1）
        con.execute(
            "INSERT INTO entity_aliases(entity_id, alias, source, locked, created_at) VALUES (2, 'AlphaCorp官方', 'manual', 1, ?)",
            (ts,),
        )


def test_cleanup_decision_auto_merge_and_skip_llm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s = _make_settings(
        tmp_path,
        decision_model="jev-1.13-free",
        decision_cleanup_merge_threshold=0.85,
        decision_cleanup_skip_threshold=0.15,
    )
    con = open_facts(s)
    _seed_cleanup_entities(con)
    con.close()

    llm_calls: list[Any] = []
    monkeypatch.setattr("illa.intel.cleanup.chat_json", lambda *_a, **_kw: llm_calls.append(1) or ({"merges": []}, {}))
    monkeypatch.setattr(
        "illa.intel.cleanup.decide_systemone",
        lambda *_a, **_kw: {
            "p_1_2": {"type": "noul", "noul": 0.94},  # 稳合区
            "p_1_3": {"type": "noul", "noul": 0.04},  # 稳分区
            "p_2_3": {"type": "noul", "noul": 0.05},  # 稳分区
        },
    )

    merged = run_entity_cleanup(s, workers=1)
    assert merged == 1
    assert llm_calls == []  # 0 灰区，完全不调主 LLM

    con = open_facts(s)
    r1 = con.execute("SELECT merged_into_id FROM entities WHERE id = 1").fetchone()
    r2 = con.execute("SELECT merged_into_id FROM entities WHERE id = 2").fetchone()
    r3 = con.execute("SELECT merged_into_id FROM entities WHERE id = 3").fetchone()
    con.close()
    assert r1["merged_into_id"] == 2  # 尊重 locked=1，合并到 id=2
    assert r2["merged_into_id"] is None
    assert r3["merged_into_id"] is None


def test_cleanup_decision_grayzone_only_sends_uncertain_to_llm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    s = _make_settings(
        tmp_path,
        decision_model="jev-1.13-free",
        decision_cleanup_merge_threshold=0.85,
        decision_cleanup_skip_threshold=0.15,
    )
    con = open_facts(s)
    _seed_cleanup_entities(con)
    con.close()

    seen_prompts: list[str] = []

    def _fake_chat(_settings, messages, **_kw):
        seen_prompts.append(messages[1]["content"])
        return {"merges": [], "uncertain": []}, {}

    monkeypatch.setattr("illa.intel.cleanup.chat_json", _fake_chat)
    monkeypatch.setattr(
        "illa.intel.cleanup.decide_systemone",
        lambda *_a, **_kw: {
            "p_1_2": {"type": "noul", "noul": 0.92},  # 自动合并 1 -> 2
            "p_1_3": {"type": "noul", "noul": 0.45},  # 灰区（1 已合到 2，应只送 2 和 3）
            "p_2_3": {"type": "noul", "noul": 0.48},  # 灰区
        },
    )

    merged = run_entity_cleanup(s, workers=1)
    assert merged == 1
    assert len(seen_prompts) == 1
    assert "id=2" in seen_prompts[0]
    assert "id=3" in seen_prompts[0]
    assert "id=1 " not in seen_prompts[0]
