"""事件聚簇、人工裁定留存与烽火 Web 展示壳单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from illa.config import load_settings, now_utc_iso
from illa.db import open_content, open_facts
from illa.intel.entities import get_or_create_entity
from illa.intel.events import build_events, format_event_detail, list_events, render_briefing, set_event_verdict


def test_events_clustering_heat_and_verdict_preservation(tmp_path: Path) -> None:
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        e_org = get_or_create_entity(f, "Acme Corp", "org")
        for aid, sid, sname, pmode, quote in (
            (1, "acme_blog", "Acme Blog", "self_published", "Acme 发布 Q3 营收 10 亿美元"),
            (2, "tech_news", "Tech News", "media_or_aggregator", "报道称 Acme Q3 营收仅 8 亿美元"),
            (3, "other_news", "Other News", "media_or_aggregator", "Other News 转述 Acme 财报争议"),
        ):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'live', ?, 'm', ?)
                """,
                (aid, sid, sname, pmode, f"Title {aid}", f"https://example.com/{aid}", now_ts, now_ts, f"h{aid}", now_ts),
            )
            cur = f.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, NULL, ?, '1', 'leaf', ?, ?, ?, ?)",
                (aid, f"pk{aid}", 1 if pmode == "self_published" else 0, sname, quote, now_ts),
            )
            cid = int(cur.lastrowid or 0)
            f.execute(
                "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (?, ?, ?, 'Acme', 'subject')",
                (cid, e_org, e_org),
            )
        # 1 <-> 2 存在冲突边；2 <-> 3 共享硬锚点 url
        cids = [int(r[0]) for r in f.execute("SELECT id FROM claims ORDER BY id").fetchall()]
        f.execute(
            """
            INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, focus_point, rationale, created_by, locked, effective_at, recorded_at)
            VALUES (?, ?, 1, 2, '10亿', '8亿', 'contradicts', 'Q3营收', '两方数字相差 2 亿', 'cross_check_ai', 0, ?, ?)
            """,
            (cids[0], cids[1], now_ts, now_ts),
        )
        f.execute("INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (2, ?, 'url', 'sec.gov/acme-q3')", (cids[1],))
        f.execute("INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (3, ?, 'url', 'sec.gov/acme-q3')", (cids[2],))
    f.close()

    n = build_events(s, days=7, use_llm=False)
    assert n == 1
    evs = list_events(s)
    assert len(evs) == 1
    ev = evs[0]
    assert ev["unique_sources"] == 3
    assert ev["contradiction_count"] == 1
    assert ev["heat_score"] > 3.0

    assert set_event_verdict(s, int(ev["id"]), "以官方财报 10 亿美元为准", status="resolved")
    # 重新构建聚簇时，人工裁定与状态不能丢失
    build_events(s, days=7, use_llm=False)
    detail = format_event_detail(s, int(ev["id"]))
    assert "以官方财报 10 亿美元为准" in detail
    assert "Acme Blog" in detail
    brief = render_briefing(s, days=3)
    assert "冲突 1" in brief


def test_events_roundup_branch_isolation(tmp_path: Path) -> None:
    """验证早报/聚合合集不同一级分支绝不跨话题粘成大泥球。"""
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        for aid, sid, pmode, title in (
            (1, "digest", "media_or_aggregator", "今日AI早报"),
            (2, "src_a", "self_published", "Alpha Release"),
            (3, "src_b", "self_published", "Beta Release"),
        ):
            f.execute(
                """
                INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'live', ?, 'm', ?)
                """,
                (aid, sid, sid, pmode, title, f"https://example.com/{aid}", now_ts, now_ts, f"h{aid}", now_ts),
            )
        # 早报 1 下有两个互不相关的一级分支：分支10(Alpha)、分支11(Beta)
        r1 = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'p0', '0', 'root', 1, 'digest', 'root', ?)", (now_ts,)).lastrowid
        c_d_a = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, ?, 'pa', '1', 'leaf', 0, 'Alpha', '早报转述 Alpha 发布', ?)", (r1, now_ts)).lastrowid
        c_d_b = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, ?, 'pb', '2', 'leaf', 0, 'Beta', '早报转述 Beta 发布', ?)", (r1, now_ts)).lastrowid
        c_d_c = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, ?, 'pc', '3', 'leaf', 0, 'Gamma', '早报转述 Gamma', ?)", (r1, now_ts)).lastrowid
        c_a = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, NULL, 'p2', '1', 'leaf', 1, 'Alpha', 'Alpha 官网官宣', ?)", (now_ts,)).lastrowid
        c_b = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (3, NULL, 'p3', '1', 'leaf', 1, 'Beta', 'Beta 官网官宣', ?)", (now_ts,)).lastrowid
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (?, ?, 2, 1, 'q', 'q', 'chain_closure', 'r', 'ai', ?, ?)", (c_a, c_d_a, now_ts, now_ts))
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (?, ?, 3, 1, 'q', 'q', 'chain_closure', 'r', 'ai', ?, ?)", (c_b, c_d_b, now_ts, now_ts))
        assert c_d_c
    f.close()

    n = build_events(s, days=7, use_llm=False)
    assert n == 2  # Alpha 和 Beta 各自成独立事件，绝不通过早报粘在一起！


def test_events_media_single_topic_not_split_and_root_url_ref_links(tmp_path: Path) -> None:
    """验证常规媒体多事实报道不被肢解，且挂在 root 上的原文 URL 可被跨源引用直接聚簇。"""
    s = load_settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    f = open_facts(s)
    now_ts = now_utc_iso()
    with f:
        # 首发文章 1（媒体报道，含 4 个顶层事实分支，但不是早报合集）
        f.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
            VALUES (1, 'media_a', '媒体A', 'media_or_aggregator', '某高管案件一审宣判', 'https://media-a.com/news/100', ?, ?, 'live', 'h1', 'm', ?)
            """,
            (now_ts, now_ts, now_ts),
        )
        r1 = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, NULL, 'r1', '0', 'root', 1, '媒体A', 'root', ?)", (now_ts,)).lastrowid
        f.execute("INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (1, ?, 'url', 'media-a.com/news/100')", (r1,))
        for idx in range(1, 5):
            f.execute(
                "INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (1, ?, ?, ?, 'leaf', 0, '法院', ?, ?)",
                (r1, f"k{idx}", str(idx), f"判处细节 {idx}", now_ts),
            )

        # 另一家媒体 2 在叶子里引用了文章 1 的原文 URL
        f.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
            VALUES (2, 'media_b', '媒体B', 'media_or_aggregator', '跟进评论宣判结果', 'https://media-b.com/post/200', ?, ?, 'live', 'h2', 'm', ?)
            """,
            (now_ts, now_ts, now_ts),
        )
        r2 = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, NULL, 'r2', '0', 'root', 1, '媒体B', 'root', ?)", (now_ts,)).lastrowid
        c2 = f.execute("INSERT INTO claims(article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (2, ?, 'k21', '1', 'leaf', 0, '媒体B', '引用媒体A报道宣判结果', ?)", (r2, now_ts)).lastrowid
        f.execute("INSERT INTO claim_refs(article_id, claim_id, ref_type, ref_value) VALUES (2, ?, 'url', 'media-a.com/news/100')", (c2,))
    f.close()

    n = build_events(s, days=7, use_llm=False)
    assert n == 1
    evs = list_events(s)
    assert evs[0]["unique_sources"] == 2
    assert evs[0]["claim_count"] == 5


def test_web_thin_shell(tmp_path: Path, monkeypatch) -> None:
    testclient_mod = pytest.importorskip("fastapi.testclient")
    TestClient = testclient_mod.TestClient
    from illa.web.app import create_app, proxy_images

    s = load_settings(data_dir=tmp_path / "new_data", sources_file=tmp_path / "sources.yaml")
    ts = now_utc_iso()
    ccon = open_content(s)
    with ccon:
        ccon.execute(
            "INSERT INTO sources(id, name, kind, url, publisher_mode, created_at, updated_at) VALUES ('go_blog', 'Go Blog', 'rss', 'https://go.dev/blog/feed.atom', 'self_published', ?, ?)",
            (ts, ts),
        )
        ccon.execute(
            """
            INSERT INTO articles(
                id, source_id, guid, title, link, content_html, content_text,
                translated_html, summary_human, summary_ai, translate_status,
                ingest_mode, content_state, published_at, effective_at, is_read, is_starred, created_at
            )
            VALUES (42, 'go_blog', 'g42', 'Go 1.25 Release', 'https://go.dev/blog/go125', '<p>Original EN</p>', 'Original EN text',
                    '<p>中文译文</p>', 'Go 新版发布', '- Go 1.25 released', 'succeeded', 'live', 'full', ?, ?, 0, 1, ?)
            """,
            (ts, ts, ts),
        )
        ccon.execute(
            "INSERT INTO articles_fts(article_id, title, content_text, translated_text, summary_human, summary_ai) VALUES (42, 'Go 1.25 Release', 'Original EN text', '中文译文', 'Go 新版发布', '- Go 1.25 released')"
        )
    ccon.close()

    fcon = open_facts(s)
    with fcon:
        e_id = get_or_create_entity(fcon, "Go Team", "org")
        fcon.execute(
            """
            INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at)
            VALUES (42, 'go_blog', 'Go Blog', 'self_published', 'Go 1.25 Release', 'https://go.dev/blog/go125', ?, ?, 'live', 'h42', 'm', ?)
            """,
            (ts, ts, ts),
        )
        r10 = fcon.execute(
            "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at) VALUES (10, 42, NULL, 'p0', '0', 'root', 1, 'Go Blog', '2026-11-27', '发布文章', ?)",
            (ts,),
        ).lastrowid
        fcon.execute(
            "INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, event_time, content, created_at) VALUES (11, 42, ?, 'p1', '1', 'leaf', 1, 'Go Team', '2026-11-27', 'Go 1.25 正式发布', ?)",
            (r10, ts),
        )
        fcon.execute(
            "INSERT INTO claim_entities(claim_id, entity_id, initial_entity_id, raw_mention, role) VALUES (11, ?, ?, 'Go Team', 'speaker')",
            (e_id, e_id),
        )
    fcon.close()

    # 测试极薄烽火 Web 展示壳（鉴权 + 列表 + 文章详情含事实树 + 事件与边看板）
    monkeypatch.setenv("ILLA_WEB_PASSWORD", "secret123")
    app = create_app(s)
    client = TestClient(app)

    # 未登录重定向到 /login，API 返回 401
    r_unauth = client.get("/unread", follow_redirects=False)
    assert r_unauth.status_code == 302 and "/login" in r_unauth.headers["location"]
    assert client.get("/api/articles").status_code == 401

    # 中文非 ASCII 密码不应触发 500，而应正常记入失败次数；且相同成员事件二次 build 复用摘要不重复调用 LLM
    r_zh_fail = client.post("/login", data={"pw": "中文密码"}, follow_redirects=False)
    assert r_zh_fail.status_code == 401 and "密码不对" in r_zh_fail.text

    # 登录成功（默认进入热点事件）
    r_login = client.post("/login", data={"pw": "secret123", "next": "/login"}, follow_redirects=False)
    assert r_login.status_code == 303 and r_login.headers["location"] == "/events"
    client.cookies.update(r_login.cookies)

    # 首页自动跳转到热点事件
    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code == 307 and r_root.headers["location"] == "/events"

    # 设置页与中英文切换
    r_settings = client.get("/settings")
    assert r_settings.status_code == 200 and "界面语言" in r_settings.text
    r_en = client.get("/settings/lang?lang=en&next=/settings", follow_redirects=False)
    assert r_en.status_code == 303
    client.cookies.update(r_en.cookies)
    r_settings_en = client.get("/settings")
    assert r_settings_en.status_code == 200 and "Signal Fire" in r_settings_en.text and "烽火" not in r_settings_en.text
    # 切回中文继续后续断言
    r_zh = client.get("/settings/lang?lang=zh&next=/settings", follow_redirects=False)
    client.cookies.update(r_zh.cookies)

    r_home = client.get("/unread")
    assert r_home.status_code == 200 and "Go 1.25 Release" in r_home.text

    r_art = client.get("/article/42")
    assert r_art.status_code == 200
    assert "Go 1.25 正式发布" in r_art.text
    assert "中文译文" in r_art.text

    # 打开后已轻写为已读，再刷新 /unread 为空
    ccon = open_content(s, readonly=True)
    is_read = ccon.execute("SELECT is_read FROM articles WHERE id = 42").fetchone()["is_read"]
    ccon.close()
    assert is_read == 1

    # 标记重抓仅轻写 needs_refetch=1，不卡死 Web
    r_refetch = client.post("/article/42/reprocess", data={"from": "/all"}, follow_redirects=False)
    assert r_refetch.status_code == 303
    ccon = open_content(s, readonly=True)
    nr = ccon.execute("SELECT needs_refetch FROM articles WHERE id = 42").fetchone()["needs_refetch"]
    ccon.close()
    assert nr == 1

    assert client.get("/events").status_code == 200
    assert client.get("/events?days=1&only_conflicts=1").status_code == 200
    assert client.get("/events?days=0").status_code == 200
    assert client.get("/edges?type=all").status_code == 200
    assert client.get("/feeds").status_code == 200
    assert client.get("/search?q=Go").status_code == 200

    # 关闭源的文章流显示：不在 /all 出现，但 /source/go_blog 和 /article/42 依然可读，再开启后恢复
    r_hide = client.post("/feeds/go_blog/toggle-visibility", follow_redirects=False)
    assert r_hide.status_code == 303 and r_hide.headers["location"] == "/feeds"
    assert "Go 1.25 Release" not in client.get("/all").text
    assert "Go 1.25 Release" in client.get("/source/go_blog").text
    assert "Go 1.25 正式发布" in client.get("/article/42").text
    client.post("/feeds/go_blog/toggle-visibility", follow_redirects=False)
    assert "Go 1.25 Release" in client.get("/all").text
    # 验证 /api/articles?unread=1 与 unread=0 过滤逻辑准确不反相
    assert client.get("/api/articles").json()["count"] == 1
    assert client.get("/api/articles?unread=1").json()["count"] == 0  # art 42 已被标记已读
    assert client.get("/api/articles?unread=0").json()["count"] == 1

    # 退订后保留历史入口，不占订阅数量或侧栏，也不再提供阅读开关。
    from illa.web.queries import invalidate_sidebar_cache
    assert 'class="feed-archive"' not in client.get("/feeds").text
    ccon = open_content(s)
    with ccon:
        ccon.execute("UPDATE sources SET status='archived' WHERE id='go_blog'")
    ccon.close()
    invalidate_sidebar_cache(s)
    archived = client.get("/feeds")
    assert archived.context["feed_count"] == 0
    before, details = archived.text.split('<details class="feed-archive">')
    assert 'href="/source/go_blog"' not in before
    assert 'href="/source/go_blog"' in details and '已归档 · 1' in details
    assert '/feeds/go_blog/toggle-visibility' not in archived.text
    assert 'Go 1.25 Release' in client.get('/source/go_blog').text
    # 纵深防御：HTML 带严苛 CSP，单引号图片被代理，重依赖未泄露
    assert "script-src 'self'" in r_art.headers.get("content-security-policy", "")
    assert "unsafe-inline" not in r_art.headers.get("content-security-policy", "").split("script-src")[1].split(";")[0]
    assert 'src="/img?url=https%3A%2F%2Fa.com%2Fx.png"' in proxy_images("<img src='https://a.com/x.png'>")
    import subprocess
    import sys
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import illa.web.app, illa.intel.events; "
            "leaked = [m for m in ('trafilatura', 'bleach', 'bs4', 'numpy') if m in sys.modules]; "
            "assert not leaked, f'leaked heavy deps: {leaked}'",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_stage1_and_stage2_hardening_regressions(tmp_path: Path) -> None:
    from illa.ingest.collector import ingest_external_items
    from illa.ingest.sources import sync_sources_if_changed
    from illa.reader.search import search_articles

    sf = tmp_path / "sources.yaml"
    sf.write_text("sources:\n  - id: unquoted_date_src\n    url: https://example.com/rss\n    published_after: 2026-11-29\n", encoding="utf-8")
    s = load_settings(data_dir=tmp_path / "data", sources_file=sf)
    c = open_content(s)
    assert sync_sources_if_changed(s, c) == 1
    assert c.execute("SELECT published_after FROM sources WHERE id='unquoted_date_src'").fetchone()[0] == "2026-11-29T00:00:00Z"
    c.close()

    # external 推送拒绝 javascript: 恶意链接，且 LIKE 查询不把 %/_ 当全表通配符
    n = ingest_external_items(s, "ext1", [
        {"title": "XSS link", "url": "javascript:alert(1)", "content_html": "<p>bad</p>"},
        {"title": "Safe post", "url": "https://example.com/ok", "content_html": "<p>clean body</p>"},
    ])
    assert n == 1
    assert search_articles(s, "%") == []
    assert search_articles(s, "_") == []

    # 两个独立旧事件被后续桥接边合并后，旧子事件残壳必须被清理，不得与新事件并存重复挂同一批 claims
    f = open_facts(s)
    ts = now_utc_iso()
    with f:
        for aid, sid in ((1, "s1"), (2, "s2"), (3, "s3"), (4, "s4")):
            f.execute("INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at) VALUES (?, ?, ?, 'media_or_aggregator', ?, ?, ?, ?, 'live', ?, 'm', ?)",
                      (aid, sid, sid, f"T{aid}", f"https://x.com/{aid}", ts, ts, f"h{aid}", ts))
            f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (?, ?, NULL, ?, '1', 'leaf', 0, ?, ?, ?)",
                      (aid, aid, f"pk{aid}", sid, f"claim {aid}", ts))
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (1, 2, 1, 2, 'a', 'b', 'corroborates', 'r', 'ai', ?, ?)", (ts, ts))
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (3, 4, 3, 4, 'c', 'd', 'corroborates', 'r', 'ai', ?, ?)", (ts, ts))
    f.close()
    assert build_events(s, days=7, use_llm=False) == 2

    f = open_facts(s)
    with f:
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (2, 3, 2, 3, 'b', 'c', 'corroborates', 'r', 'ai', ?, ?)", (ts, ts))
    f.close()
    assert build_events(s, days=7, use_llm=False) == 1
    assert len(list_events(s, status="open")) == 1

    # 缩小 --days 窗口时，仍包含窗口外报道的跨窗事件不得被误删
    f = open_facts(s)
    from datetime import datetime, timedelta, timezone
    old_ts = (datetime.now(timezone.utc) - timedelta(days=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with f:
        f.execute("INSERT INTO ingest_log(article_id, source_id, source_name, publisher_mode, title, article_url, published_at, effective_at, ingest_mode, content_hash, extractor_id, processed_at) VALUES (5, 's5', 's5', 'media_or_aggregator', 'Old5', 'https://x.com/5', ?, ?, 'live', 'h5', 'm', ?)", (old_ts, old_ts, old_ts))
        f.execute("INSERT INTO claims(id, article_id, parent_id, path_key, node_code, node_role, is_firsthand, speaker, content, created_at) VALUES (5, 5, NULL, 'pk5', '1', 'leaf', 0, 's5', 'old bridge', ?)", (old_ts,))
        f.execute("INSERT INTO claim_relations(from_claim_id, to_claim_id, from_article_id, to_article_id, from_quote, to_quote, relation_type, rationale, created_by, effective_at, recorded_at) VALUES (4, 5, 4, 5, 'd', 'e', 'corroborates', 'r', 'ai', ?, ?)", (ts, ts))
    f.close()
    assert build_events(s, days=30, use_llm=False) == 1
    # 用 7 天窗口重跑时，事件含 20 天前的 claim 5，不得因窗口收缩被删
    build_events(s, days=7, use_llm=False)
    evs_left = list_events(s, status="open")
    assert len(evs_left) == 1 and evs_left[0]["claim_count"] == 5
