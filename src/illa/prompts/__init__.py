"""外置大模型提示词加载器（支持 ILLA_PROMPTS_DIR 外部目录热覆盖与对照调试）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

BUILTIN_PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=64)
def _read_prompt_file(path_str: str) -> str:
    return Path(path_str).read_text(encoding="utf-8").strip()


def resolve_prompt_path(name: str, prompts_dir: Path | None = None) -> Path:
    stem = name[:-3] if name.endswith(".md") else name
    if prompts_dir is not None:
        override = Path(prompts_dir) / f"{stem}.md"
        if override.is_file():
            return override
    builtin = BUILTIN_PROMPTS_DIR / f"{stem}.md"
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(f"未找到提示词模板: {stem}.md")


def load_prompt(name: str, prompts_dir: Path | None = None) -> str:
    """加载指定名称的提示词模板（若配置了 prompts_dir 且存在同名 .md 则优先使用覆盖版）。"""
    path = resolve_prompt_path(name, prompts_dir=prompts_dir)
    if prompts_dir is not None and path.parent != BUILTIN_PROMPTS_DIR:
        # 外部调试目录不走缓存，改完即生效
        return path.read_text(encoding="utf-8").strip()
    return _read_prompt_file(str(path))


def list_prompts(prompts_dir: Path | None = None) -> list[tuple[str, Path, bool]]:
    """列出全部可用提示词：(名称, 生效路径, 是否为外部覆盖)。"""
    names: set[str] = {p.stem for p in BUILTIN_PROMPTS_DIR.glob("*.md")}
    if prompts_dir is not None and Path(prompts_dir).is_dir():
        names.update(p.stem for p in Path(prompts_dir).glob("*.md"))
    out: list[tuple[str, Path, bool]] = []
    for name in sorted(names):
        path = resolve_prompt_path(name, prompts_dir=prompts_dir)
        is_override = path.parent != BUILTIN_PROMPTS_DIR
        out.append((name, path, is_override))
    return out
