"""隔离生产环境 .env，防止单元测试在已部署目录下误读线上密钥触发真实外部 API 请求。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ILLA_ENV_FILE", str(tmp_path / ".nonexistent.env"))
    for key in (
        "ILLA_LLM_API_KEY",
        "ILLA_EMBED_API_KEY",
        "ILLA_DECISION_MODEL",
        "ILLA_DECISION_API_KEY",
        "ILLA_WEB_PASSWORD",
        "ILLA_WEB_TRUSTED_PROXIES",
        "ILLA_PROMPTS_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
