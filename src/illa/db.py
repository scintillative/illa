"""双库初始化（content.db / facts.db）、WAL 锁策略、双时间轴计算与只读联查辅助。"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
from datetime import timedelta
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

from illa.config import Settings, now_utc_iso, parse_iso_utc, to_utc_iso

_SCHEMA_INIT_LOCK = threading.RLock()
_INITIALIZED_DBS: set[tuple[str, str]] = set()

CADENCE_TOLERANCE_HOURS: dict[str, int] = {
    "realtime": 24,
    "daily": 72,
    "weekly": 168,
    "irregular": 336,
}

CONTENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    kind                 TEXT NOT NULL,
    url                  TEXT NOT NULL,
    config_json          TEXT NOT NULL DEFAULT '{}',
    status               TEXT NOT NULL DEFAULT 'active',
    publisher_mode       TEXT NOT NULL DEFAULT 'media_or_aggregator',
    cadence_type         TEXT NOT NULL DEFAULT 'daily',
    scope_tags           TEXT NOT NULL DEFAULT '[]',
    official_domains     TEXT NOT NULL DEFAULT '[]',
    official_entity_seed TEXT,
    published_after      TEXT,
    intel_enabled        INTEGER NOT NULL DEFAULT 1,
    show_in_feed         INTEGER NOT NULL DEFAULT 1,
    last_fetched_at      TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS articles (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id           TEXT NOT NULL REFERENCES sources(id),
    guid                TEXT NOT NULL,
    title               TEXT NOT NULL,
    link                TEXT NOT NULL,
    author              TEXT NOT NULL DEFAULT '',
    raw_content         TEXT,
    content_html        TEXT,
    content_text        TEXT,
    content_source      TEXT NOT NULL DEFAULT 'rss',
    content_hash        TEXT NOT NULL DEFAULT '',
    raw_rss_content     TEXT,
    translated_html     TEXT,
    summary_human       TEXT,
    summary_ai          TEXT,
    translate_status    TEXT NOT NULL DEFAULT 'pending',
    translate_error     TEXT,
    translate_attempts  INTEGER NOT NULL DEFAULT 0,
    ingest_mode         TEXT NOT NULL DEFAULT 'live',
    content_state       TEXT NOT NULL DEFAULT 'full',
    needs_refetch       INTEGER NOT NULL DEFAULT 0,
    published_at        TEXT NOT NULL,
    first_seen_at       TEXT,
    effective_at        TEXT NOT NULL,
    content_updated_at  TEXT,
    is_read             INTEGER NOT NULL DEFAULT 0,
    is_starred          INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    UNIQUE(source_id, guid)
);
CREATE INDEX IF NOT EXISTS idx_articles_effective ON articles(effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_articles_source_pub ON articles(source_id, published_at DESC);
CREATE INDEX IF NOT EXISTS idx_articles_source_eff ON articles(source_id, effective_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_articles_translate ON articles(content_state, translate_status);
CREATE INDEX IF NOT EXISTS idx_articles_sidebar_stats ON articles(is_read, is_starred, content_state, translate_status);
CREATE INDEX IF NOT EXISTS idx_articles_unread ON articles(effective_at DESC, id DESC) WHERE is_read = 0;
CREATE INDEX IF NOT EXISTS idx_articles_starred ON articles(effective_at DESC, id DESC) WHERE is_starred = 1;
CREATE INDEX IF NOT EXISTS idx_articles_refetch ON articles(id DESC) WHERE needs_refetch = 1;
CREATE INDEX IF NOT EXISTS idx_articles_pruned ON articles(effective_at DESC, id DESC) WHERE content_state = 'pruned';

CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
    article_id UNINDEXED,
    title,
    content_text,
    translated_text,
    summary_human,
    summary_ai,
    tokenize='trigram'
);

CREATE TABLE IF NOT EXISTS article_revisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id  INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    old_hash    TEXT NOT NULL,
    old_text    TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revisions_art ON article_revisions(article_id);

CREATE TABLE IF NOT EXISTS ignored_items (
    source_id  TEXT NOT NULL,
    item_key   TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(source_id, item_key)
);

CREATE TABLE IF NOT EXISTS source_daily_health (
    source_id    TEXT NOT NULL,
    stat_date    TEXT NOT NULL,
    ok_cnt       INTEGER NOT NULL DEFAULT 0,
    fail_cnt     INTEGER NOT NULL DEFAULT 0,
    new_articles INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(source_id, stat_date)
);
"""

FACTS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 精简 17 列完备自足台账：content_hash 非空代表库内当前树有效；correlated_hash IS DISTINCT FROM content_hash 即待撞
CREATE TABLE IF NOT EXISTS ingest_log (
    article_id      INTEGER PRIMARY KEY,
    source_id       TEXT NOT NULL,
    source_name     TEXT NOT NULL DEFAULT '',
    publisher_mode  TEXT NOT NULL DEFAULT 'media_or_aggregator',
    title           TEXT NOT NULL DEFAULT '',
    article_url     TEXT NOT NULL DEFAULT '',
    published_at    TEXT NOT NULL,
    first_seen_at   TEXT,
    effective_at    TEXT NOT NULL,
    ingest_mode     TEXT NOT NULL DEFAULT 'live',
    content_hash    TEXT,
    correlated_hash TEXT,
    fail_hash       TEXT,
    fail_count      INTEGER NOT NULL DEFAULT 0,
    error           TEXT,
    extractor_id    TEXT NOT NULL DEFAULT '',
    has_speculation INTEGER,
    processed_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ingest_effective ON ingest_log(effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingest_source ON ingest_log(source_id);
CREATE INDEX IF NOT EXISTS idx_ingest_uncorrelated
    ON ingest_log(effective_at DESC)
    WHERE content_hash IS NOT NULL AND (correlated_hash IS NULL OR correlated_hash != content_hash);

CREATE TABLE IF NOT EXISTS entities (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name        TEXT UNIQUE NOT NULL,
    entity_type           TEXT NOT NULL,
    official_domains      TEXT NOT NULL DEFAULT '[]',
    affiliation_entity_id INTEGER REFERENCES entities(id),
    merged_into_id        INTEGER REFERENCES entities(id),
    merged_effective_at   TEXT,
    merged_at             TEXT,
    note                  TEXT
);
CREATE INDEX IF NOT EXISTS idx_entities_merged ON entities(merged_into_id);
CREATE INDEX IF NOT EXISTS idx_ent_lower_name ON entities(lower(canonical_name));
CREATE INDEX IF NOT EXISTS idx_ent_affil ON entities(affiliation_entity_id);

CREATE TABLE IF NOT EXISTS entity_aliases (
    alias      TEXT PRIMARY KEY,
    entity_id  INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    source     TEXT NOT NULL,
    locked     INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_aliases_eid ON entity_aliases(entity_id);
CREATE INDEX IF NOT EXISTS idx_alias_lower ON entity_aliases(lower(alias));

CREATE TABLE IF NOT EXISTS source_entities (
    source_id TEXT NOT NULL,
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    role      TEXT NOT NULL DEFAULT 'official',
    PRIMARY KEY(source_id, entity_id, role)
);
CREATE INDEX IF NOT EXISTS idx_source_entities_eid ON source_entities(entity_id);

CREATE TABLE IF NOT EXISTS claims (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id   INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    parent_id    INTEGER REFERENCES claims(id) ON DELETE CASCADE,
    path_key     TEXT NOT NULL DEFAULT '',
    node_code    TEXT NOT NULL,
    node_role    TEXT NOT NULL,
    is_firsthand INTEGER NOT NULL DEFAULT 0,
    speaker      TEXT NOT NULL,
    event_time   TEXT,
    content      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_article ON claims(article_id);
CREATE INDEX IF NOT EXISTS idx_claims_art_role ON claims(article_id, node_role);
CREATE INDEX IF NOT EXISTS idx_claims_parent ON claims(parent_id);

CREATE TABLE IF NOT EXISTS claim_refs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    claim_id   INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    ref_type   TEXT NOT NULL,
    ref_value  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_refs_val ON claim_refs(ref_type, ref_value);
CREATE INDEX IF NOT EXISTS idx_claim_refs_article ON claim_refs(article_id);
CREATE INDEX IF NOT EXISTS idx_claim_refs_claim ON claim_refs(claim_id);

CREATE TABLE IF NOT EXISTS claim_embeddings (
    claim_id     INTEGER PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    article_id   INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    effective_at TEXT NOT NULL,
    model_id     TEXT NOT NULL,
    vec          BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emb_model_eff ON claim_embeddings(model_id, effective_at);
CREATE INDEX IF NOT EXISTS idx_emb_article ON claim_embeddings(article_id);

CREATE TABLE IF NOT EXISTS entity_embeddings (
    entity_id  INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    model_id   TEXT NOT NULL,
    text_hash  TEXT NOT NULL,
    vec        BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(entity_id, model_id)
);
CREATE INDEX IF NOT EXISTS idx_ent_emb_model ON entity_embeddings(model_id);

CREATE TABLE IF NOT EXISTS claim_entities (
    claim_id          INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    entity_id         INTEGER NOT NULL REFERENCES entities(id),
    initial_entity_id INTEGER NOT NULL REFERENCES entities(id),
    raw_mention       TEXT NOT NULL,
    role              TEXT NOT NULL DEFAULT 'subject',
    PRIMARY KEY(claim_id, raw_mention, role)
);
CREATE INDEX IF NOT EXISTS idx_claim_entities_eid ON claim_entities(entity_id);
CREATE INDEX IF NOT EXISTS idx_ce_initial ON claim_entities(initial_entity_id);

CREATE TABLE IF NOT EXISTS claim_relations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    from_claim_id   INTEGER REFERENCES claims(id) ON DELETE SET NULL,
    to_claim_id     INTEGER REFERENCES claims(id) ON DELETE SET NULL,
    from_article_id INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    to_article_id   INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    from_quote      TEXT NOT NULL DEFAULT '',
    to_quote        TEXT NOT NULL DEFAULT '',
    relation_type   TEXT NOT NULL,
    focus_point     TEXT,
    rationale       TEXT NOT NULL,
    created_by      TEXT NOT NULL,
    locked          INTEGER NOT NULL DEFAULT 0,
    effective_at    TEXT NOT NULL,
    recorded_at     TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_rel_uniq
    ON claim_relations(from_claim_id, to_claim_id, relation_type)
    WHERE from_claim_id IS NOT NULL AND to_claim_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_rel_from ON claim_relations(from_claim_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_rel_to ON claim_relations(to_claim_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_rel_articles ON claim_relations(from_article_id, to_article_id);
CREATE INDEX IF NOT EXISTS idx_rel_to_article ON claim_relations(to_article_id);
CREATE INDEX IF NOT EXISTS idx_rel_type_eff ON claim_relations(relation_type, effective_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS evaluated_pairs (
    art_a        INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    art_b        INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    hash_a       TEXT NOT NULL,
    hash_b       TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    PRIMARY KEY(art_a, art_b)
);
CREATE INDEX IF NOT EXISTS idx_eval_b ON evaluated_pairs(art_b);

CREATE TABLE IF NOT EXISTS events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_key         TEXT UNIQUE NOT NULL,
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL DEFAULT '',
    first_effective_at  TEXT NOT NULL,
    last_effective_at   TEXT NOT NULL,
    unique_sources      INTEGER NOT NULL DEFAULT 1,
    claim_count         INTEGER NOT NULL DEFAULT 0,
    contradiction_count INTEGER NOT NULL DEFAULT 0,
    heat_score          REAL NOT NULL DEFAULT 0.0,
    status              TEXT NOT NULL DEFAULT 'open',
    verdict             TEXT,
    summary_updated_at  TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_heat ON events(heat_score DESC, last_effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_status_eff ON events(status, last_effective_at DESC);

CREATE TABLE IF NOT EXISTS event_claims (
    event_id   INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    claim_id   INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    article_id INTEGER NOT NULL,
    source_id  TEXT NOT NULL,
    PRIMARY KEY(event_id, claim_id)
);
CREATE INDEX IF NOT EXISTS idx_ev_claims_art ON event_claims(article_id);
CREATE INDEX IF NOT EXISTS idx_ev_claims_claim ON event_claims(claim_id);

CREATE TABLE IF NOT EXISTS event_entities (
    event_id  INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    PRIMARY KEY(event_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_ev_entities_eid ON event_entities(entity_id);

CREATE TABLE IF NOT EXISTS plugin_runs (
    plugin_name  TEXT NOT NULL,
    article_id   INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'succeeded',
    error        TEXT,
    processed_at TEXT NOT NULL,
    PRIMARY KEY(plugin_name, article_id)
);
CREATE INDEX IF NOT EXISTS idx_plugin_runs_status ON plugin_runs(plugin_name, status);

CREATE TABLE IF NOT EXISTS claim_speculations (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id            INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    claim_id              INTEGER REFERENCES claims(id) ON DELETE SET NULL,
    spec_key              TEXT NOT NULL,
    accountability_type   TEXT NOT NULL,
    backer                TEXT NOT NULL,
    anonymous_source_desc TEXT NOT NULL DEFAULT '',
    relayers_json         TEXT NOT NULL DEFAULT '[]',
    kind                  TEXT NOT NULL,
    prediction            TEXT NOT NULL,
    target_timeframe      TEXT NOT NULL DEFAULT '',
    verification_criteria TEXT NOT NULL DEFAULT '',
    quote                 TEXT NOT NULL DEFAULT '',
    status                TEXT NOT NULL DEFAULT 'open',
    verdict_note          TEXT,
    verdict_source        TEXT NOT NULL DEFAULT '',
    evidence_article_id   INTEGER REFERENCES ingest_log(article_id) ON DELETE SET NULL,
    evidence_claim_id     INTEGER REFERENCES claims(id) ON DELETE SET NULL,
    locked                INTEGER NOT NULL DEFAULT 0,
    effective_at          TEXT NOT NULL,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spec_article ON claim_speculations(article_id);
CREATE INDEX IF NOT EXISTS idx_spec_type_eff ON claim_speculations(accountability_type, effective_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_spec_status_eff ON claim_speculations(status, effective_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_spec_backer ON claim_speculations(backer);
CREATE INDEX IF NOT EXISTS idx_spec_key ON claim_speculations(spec_key);

CREATE TABLE IF NOT EXISTS speculation_embeddings (
    spec_id    INTEGER PRIMARY KEY REFERENCES claim_speculations(id) ON DELETE CASCADE,
    model_id   TEXT NOT NULL,
    vec        BLOB NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spec_emb_model ON speculation_embeddings(model_id);

CREATE TABLE IF NOT EXISTS speculation_evaluated (
    spec_id      INTEGER NOT NULL REFERENCES claim_speculations(id) ON DELETE CASCADE,
    article_id   INTEGER NOT NULL REFERENCES ingest_log(article_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    PRIMARY KEY(spec_id, article_id)
);
CREATE INDEX IF NOT EXISTS idx_spec_eval_art ON speculation_evaluated(article_id);
"""


def _ro_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def _connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        if not path.is_file():
            raise FileNotFoundError(f"数据库不存在: {path}")
        con = sqlite3.connect(_ro_uri(path), uri=True, timeout=15.0)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(path), timeout=15.0)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout = 15000;")
        if readonly:
            con.execute("PRAGMA query_only = ON;")
            con.execute("PRAGMA temp_store = MEMORY;")
            con.execute("PRAGMA cache_size = -16000;")
        else:
            con.execute("PRAGMA foreign_keys = ON;")
            con.execute("PRAGMA journal_mode = WAL;")
            con.execute("PRAGMA synchronous = NORMAL;")
        return con
    except Exception:
        con.close()
        raise


def init_content_db(settings: Settings) -> sqlite3.Connection:
    con = _connect(settings.content_db, readonly=False)
    try:
        con.executescript(CONTENT_SCHEMA_SQL)
        # 存量库无痛迁移：补充 sources.intel_enabled / show_in_feed 列（幂等防并发竞态）
        cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(sources)").fetchall()}
        for col_name in ("intel_enabled", "show_in_feed"):
            if col_name not in cols:
                try:
                    with con:
                        con.execute(f"ALTER TABLE sources ADD COLUMN {col_name} INTEGER NOT NULL DEFAULT 1")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        with _SCHEMA_INIT_LOCK:
            _INITIALIZED_DBS.add(("content", str(settings.content_db.resolve())))
        return con
    except Exception:
        con.close()
        raise


def init_facts_db(settings: Settings) -> sqlite3.Connection:
    con = _connect(settings.facts_db, readonly=False)
    try:
        con.executescript(FACTS_SCHEMA_SQL)
        # 存量库无痛迁移：补充 ingest_log.has_speculation 亮灯列（幂等防并发竞态）
        cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(ingest_log)").fetchall()}
        if "has_speculation" not in cols:
            try:
                with con:
                    con.execute("ALTER TABLE ingest_log ADD COLUMN has_speculation INTEGER")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        ev_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(events)").fetchall()}
        if "summary_updated_at" not in ev_cols:
            try:
                with con:
                    con.execute("ALTER TABLE events ADD COLUMN summary_updated_at TEXT")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        sp_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(claim_speculations)").fetchall()}
        for col_name, col_ddl in (
            ("verdict_source", "TEXT NOT NULL DEFAULT ''"),
            ("evidence_article_id", "INTEGER REFERENCES ingest_log(article_id) ON DELETE SET NULL"),
            ("evidence_claim_id", "INTEGER REFERENCES claims(id) ON DELETE SET NULL"),
        ):
            if col_name not in sp_cols:
                try:
                    with con:
                        con.execute(f"ALTER TABLE claim_speculations ADD COLUMN {col_name} {col_ddl}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        with _SCHEMA_INIT_LOCK:
            _INITIALIZED_DBS.add(("facts", str(settings.facts_db.resolve())))
        return con
    except Exception:
        con.close()
        raise


def open_content(settings: Settings, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        return _connect(settings.content_db, readonly=True)
    key = ("content", str(settings.content_db.resolve()))
    with _SCHEMA_INIT_LOCK:
        if key in _INITIALIZED_DBS and settings.content_db.is_file() and settings.content_db.stat().st_size > 0:
            already_init = True
        else:
            return init_content_db(settings)
    if already_init:
        return _connect(settings.content_db, readonly=False)
    return init_content_db(settings)


def open_facts(settings: Settings, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        return _connect(settings.facts_db, readonly=True)
    key = ("facts", str(settings.facts_db.resolve()))
    with _SCHEMA_INIT_LOCK:
        if key in _INITIALIZED_DBS and settings.facts_db.is_file() and settings.facts_db.stat().st_size > 0:
            already_init = True
        else:
            return init_facts_db(settings)
    if already_init:
        return _connect(settings.facts_db, readonly=False)
    return init_facts_db(settings)


def has_attached_facts(con: sqlite3.Connection) -> bool:
    return any(r["name"] == "facts" for r in con.execute("PRAGMA database_list").fetchall())


def open_combined_ro(settings: Settings) -> sqlite3.Connection:
    """打开 content.db 只读连接，并按存在情况只读参数化 ATTACH facts.db。"""
    con = _connect(settings.content_db, readonly=True)
    try:
        if settings.facts_db.is_file():
            con.execute("ATTACH DATABASE ? AS facts", (_ro_uri(settings.facts_db),))
        return con
    except Exception:
        con.close()
        raise


def attach_content_ro(fcon: sqlite3.Connection, settings: Settings) -> None:
    """在只读 facts.db 连接上按需只读挂载 content.db（供对账卡查询改稿次数）。"""
    if settings.content_db.is_file():
        fcon.execute("ATTACH DATABASE ? AS content_ro", (_ro_uri(settings.content_db),))


def _win32_lock_nb(fd_no: int) -> None:
    """Windows 真正非阻塞排他文件锁（避免 msvcrt.locking 冲突时硬阻塞 ~10 秒）。"""
    import ctypes
    from ctypes import wintypes

    handle = msvcrt.get_osfhandle(fd_no)  # type: ignore[union-attr]

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    ov = OVERLAPPED()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    kernel32.LockFileEx.restype = wintypes.BOOL
    # LOCKFILE_FAIL_IMMEDIATELY (0x1) | LOCKFILE_EXCLUSIVE_LOCK (0x2)
    ok = kernel32.LockFileEx(wintypes.HANDLE(handle), 0x00000003, 0, 1, 0, ctypes.byref(ov))
    if not ok:
        err = ctypes.get_last_error()
        raise OSError(err, f"LockFileEx failed with winerror={err}")


def _win32_unlock(fd_no: int) -> None:
    import ctypes
    from ctypes import wintypes

    handle = msvcrt.get_osfhandle(fd_no)  # type: ignore[union-attr]

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    ov = OVERLAPPED()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    kernel32.UnlockFileEx.restype = wintypes.BOOL
    kernel32.UnlockFileEx(wintypes.HANDLE(handle), 0, 1, 0, ctypes.byref(ov))


@contextlib.contextmanager
def acquire_lock(settings: Settings, stage: str) -> Iterator[None]:
    """子命令级非阻塞文件锁（POSIX flock / Windows LockFileEx），防止定时任务重入撞车。"""
    settings.locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = settings.locks_dir / f"{stage}.lock"
    raw_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    fd = os.fdopen(raw_fd, "r+b", buffering=0)
    locked = False
    used_win32_ex = False
    try:
        if fcntl is not None:
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError as exc:
                raise RuntimeError(f"环节 '{stage}' 正在运行中 ({lock_path})") from exc
        elif msvcrt is not None:
            try:
                _win32_lock_nb(fd.fileno())
                locked = True
                used_win32_ex = True
            except ImportError:
                os.lseek(fd.fileno(), 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                except OSError as exc:
                    raise RuntimeError(f"环节 '{stage}' 正在运行中 ({lock_path})") from exc
            except OSError as exc:
                raise RuntimeError(f"环节 '{stage}' 正在运行中 ({lock_path})") from exc
        else:
            raise RuntimeError("当前运行环境不支持文件锁")

        fd.seek(0)
        fd.truncate()
        fd.write(f"{os.getpid()} {now_utc_iso()}\n".encode("utf-8"))
        yield
    finally:
        try:
            if locked:
                if fcntl is not None:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                elif msvcrt is not None:
                    if used_win32_ex:
                        _win32_unlock(fd.fileno())
                    else:
                        os.lseek(fd.fileno(), 0, os.SEEK_SET)
                        msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fd.close()


def compute_effective_at(
    published_at: str,
    first_seen_at: str | None,
    ingest_mode: str,
    cadence_type: str = "daily",
) -> str:
    """按双时间轴分流铁律计算客观可见时刻 effective_at（防未来脏时钟与回填时间线坍缩）。"""
    pub_dt = parse_iso_utc(published_at)
    if ingest_mode == "backfill" or not first_seen_at:
        return to_utc_iso(pub_dt)

    seen_dt = parse_iso_utc(first_seen_at)
    # 1. 未来脏时钟：发布时间晚于首次抓获时间 2 小时以上，截断取 first_seen_at
    if pub_dt > seen_dt + timedelta(hours=2):
        return to_utc_iso(seen_dt)
    # 2. 疑似静默回填伪造早发：抓获晚于发布超过信源周期容忍度，取 first_seen_at
    tol_hours = CADENCE_TOLERANCE_HOURS.get(cadence_type, 72)
    if (seen_dt - pub_dt) > timedelta(hours=tol_hours):
        return to_utc_iso(seen_dt)
    return to_utc_iso(pub_dt)
