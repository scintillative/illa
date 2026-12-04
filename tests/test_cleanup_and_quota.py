"""Regression tests for bounded entity cleanup clustering, incremental focus, and quota circuit-breaking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from illa.config import load_settings
from illa.db import now_utc_iso, open_facts
from illa.intel.cleanup import _MAX_COMPONENT_SIZE, _build_candidate_batches, run_entity_cleanup
from illa.intel.entities import get_or_create_entity
from illa.llm import QuotaExhaustedError, _is_quota_exhausted


def test_cleanup_component_size_is_bounded() -> None:
    # 构造 40 个互相链式共享中文 3 字片段的实体，验证不会粘成巨型黑洞
    rows = []
    for i in range(40):
        name = f"星际联盟第{i:02d}研究机构"
        rows.append({
            "id": i + 1,
            "canonical_name": name,
            "entity_type": "org",
            "any_locked": 0,
            "aliases": "",
        })
    batches, _, _ = _build_candidate_batches(rows, batch_size=50)
    # 任何单批/单分量都不应由无上限巨型分量构成
    for b in batches:
        assert len(b) <= 50

    # 进一步检查单分量内部上限：即使有 30 个链式相连节点，单个分量不超过 _MAX_COMPONENT_SIZE
    chain = []
    for i in range(30):
        chain.append({
            "id": i + 1,
            "canonical_name": f"Alpha{i:02d} Alpha{i+1:02d}",
            "entity_type": "org",
            "any_locked": 0,
            "aliases": "",
        })
    batches2, batch_sigs2, all_sigs2 = _build_candidate_batches(chain, batch_size=50)
    assert len(all_sigs2) >= 2
    assert sum(len(b) for b in batches2) == 30
    assert _MAX_COMPONENT_SIZE == 20


def test_cleanup_incremental_focus_and_partial_persist_on_quota(tmp_path: Path, monkeypatch) -> None:
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    ts = now_utc_iso()
    con = open_facts(s)
    with con:
        e1 = get_or_create_entity(con, "OpenAI", "org")
        e2 = get_or_create_entity(con, "OpenAI Research", "org")
        e3 = get_or_create_entity(con, "Anthropic", "org")
        e4 = get_or_create_entity(con, "Anthropic Labs", "org")
        for aid in (1, 2):
            con.execute(
                "INSERT INTO ingest_log(article_id, source_id, title, published_at, effective_at, content_hash, processed_at) VALUES (?, 's1', 't', ?, ?, 'h1', ?)",
                (aid, ts, ts, ts),
            )
        c1 = con.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p1', '1', 'leaf', 0, 'OpenAI', '发布', ?)",
            (ts,),
        ).lastrowid
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'OpenAI', 'subject')", (c1, e1, e1))
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'OpenAI Research', 'object')", (c1, e2, e2))

        c2 = con.execute(
            "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, NULL, 'p2', '1', 'leaf', 0, 'Anthropic', '发布', ?)",
            (ts,),
        ).lastrowid
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'Anthropic', 'subject')", (c2, e3, e3))
        con.execute("INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'Anthropic Labs', 'object')", (c2, e4, e4))
    con.close()

    # 1. 增量聚焦只审文章 1 对应的 OpenAI 分量
    seen_prompts: list[str] = []

    def fake_llm_ok(settings, messages, **kwargs):
        seen_prompts.append(messages[1]["content"])
        return {"merges": [], "uncertain": []}, {}

    monkeypatch.setattr("illa.intel.cleanup.chat_json", fake_llm_ok)
    assert run_entity_cleanup(s, workers=1, focus_article_ids=[1]) == 0
    assert len(seen_prompts) == 1
    assert "OpenAI" in seen_prompts[0]
    assert "Anthropic" not in seen_prompts[0]

    # 2. 全库跑时 OpenAI 已被缓存跳过，只剩 Anthropic；模拟 Anthropic 撞配额耗尽，验证立刻抛 QuotaExhaustedError 且 OpenAI 缓存不丢失
    def fake_llm_quota(settings, messages, **kwargs):
        raise QuotaExhaustedError("HTTP 429: API plan usage limit reached (weekly quota, resets in 3d 20h).")

    monkeypatch.setattr("illa.intel.cleanup.chat_json", fake_llm_quota)
    with pytest.raises(QuotaExhaustedError):
        run_entity_cleanup(s, workers=1)

    con = open_facts(s)
    row = con.execute("SELECT value FROM meta WHERE key = 'cleanup_seen_sigs'").fetchone()
    con.close()
    assert row is not None
    assert len(json.loads(row["value"])) == 1


def test_quota_exhausted_detection() -> None:
    assert _is_quota_exhausted(
        429,
        "HTTP 429: API plan usage limit reached (weekly quota, resets in 3d 20h).",
    )
    assert not _is_quota_exhausted(429, "HTTP 429: Too Many Requests, slow down")
    assert not _is_quota_exhausted(500, "HTTP 500: usage limit")
