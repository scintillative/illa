"""测试 HTML 清洗内联链接、重复段落去重与 4 类适配器采集及无日期列表墓碑防死循环。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from illa.config import load_settings
from illa.db import open_content
from illa.ingest.clean import preprocess_html_inline_links
from illa.ingest.collector import ingest_external_items, run_fetch


def test_clean_inline_links_and_dedupe():
    html = '<p>详见 <a href="https://example.com/a">官方报告</a>。</p><p>第二段。</p><p>详见 <a href="https://example.com/a">官方报告</a>。</p><p>第二段。</p>'
    out = preprocess_html_inline_links(html, None)
    assert "官方报告 [https://example.com/a]" in out
    assert out.count("第二段。") == 1


def test_adapters_and_web_list_tombstone(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ILLA_ALLOW_PRIVATE_FETCH", "1")
    detail_hits = {"old": 0, "new": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/news":
                body = (
                    '<div class="list">'
                    '<div class="item"><h2><a href="/post/old">Old</a></h2></div>'
                    '<div class="item"><h2><a href="/post/new">New</a></h2></div>'
                    "</div>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/post/old":
                detail_hits["old"] += 1
                body = b'<html><body><time datetime="2026-01-01T00:00:00Z"></time><article><p>Old content long enough for verification and extraction testing.</p></article></body></html>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/post/new":
                detail_hits["new"] += 1
                body = b'<html><body><time datetime="2026-11-28T10:00:00Z"></time><article><p>New breaking announcement with concrete details and more than eighty characters in body text.</p></article></body></html>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api.json":
                payload = json.dumps({
                    "items": [{
                        "id": "j1",
                        "title": "JSON Release v1.0",
                        "url": f"http://127.0.0.1:{getattr(self.server, 'server_port', 80)}/post/new",
                        "summary": "Full release summary text stored directly inside JSON payload without secondary page scrape.",
                        "published_at": "2026-11-28T12:00:00Z",
                    }]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sfile = tmp_path / "sources.yaml"
        sfile.write_text(
            f"""sources:
  - id: web_src
    name: Web 测试
    kind: web_list
    url: http://127.0.0.1:{port}/news
    published_after: "2026-06-01T00:00:00Z"
    config:
      itemSelector: ".item"
      linkSelector: "h2 a"
      titleSelector: "h2 a"
      detail:
        publishedAtSelector: "time"
  - id: json_src
    name: JSON 测试
    kind: json_list
    url: http://127.0.0.1:{port}/api.json
    config:
      itemsPath: "items"
      summaryIsBody: true
""",
            encoding="utf-8",
        )
        settings = load_settings(data_dir=tmp_path / "data", sources_file=sfile)
        n1 = run_fetch(settings)
        assert n1 == 2  # /post/new + j1；/post/old 早于 published_after 被过滤写入墓碑
        assert detail_hits["old"] == 1

        # 第二轮抓取：/post/old 已入 ignored_items 墓碑，绝不再抓详情页
        n2 = run_fetch(settings)
        assert n2 == 0
        assert detail_hits["old"] == 1

        # external 推送（backfill 模式置 is_read=1）
        n3 = ingest_external_items(
            settings,
            "ext_src",
            [{"title": "External Item", "url": "https://example.com/ext1", "content_text": "Hello external body text."}],
            backfill=True,
        )
        assert n3 == 1
        con = open_content(settings, readonly=True)
        ext_row = con.execute("SELECT ingest_mode, is_read, first_seen_at FROM articles WHERE source_id='ext_src'").fetchone()
        assert ext_row["ingest_mode"] == "backfill" and ext_row["is_read"] == 1 and ext_row["first_seen_at"] is None
        con.close()
    finally:
        srv.shutdown()
        srv.server_close()
