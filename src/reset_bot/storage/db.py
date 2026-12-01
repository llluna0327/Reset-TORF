"""SQLite connection setup and the version 1 ledger schema."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect_db(db_path: Path | str) -> sqlite3.Connection:
    """Open an autocommit connection; callers explicitly start write transactions.

    The caller owns the connection and must close it. Connections are never
    shared across threads, so SQLite's default thread check stays enabled.
    """
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        conn.close()
        raise
    return conn


_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', '1');

CREATE TABLE IF NOT EXISTS tweets_seen (
    tweet_id TEXT PRIMARY KEY NOT NULL,
    author_handle TEXT NOT NULL,
    product TEXT NOT NULL,
    tweet_type TEXT NOT NULL CHECK (tweet_type IN ('post', 'reply', 'repost')),
    published_at_utc TEXT NOT NULL,
    content_raw TEXT NOT NULL,
    media_paths_json TEXT NOT NULL DEFAULT '[]',
    in_reply_to_context TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tweets_product_published
    ON tweets_seen(product, published_at_utc DESC);

CREATE TABLE IF NOT EXISTS daily_checks (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    product TEXT NOT NULL,
    slot TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'not_checked'
        CHECK (status IN ('not_checked', 'checked', 'failed')),
    reset_result TEXT CHECK (reset_result IN ('reset', 'partial', 'not_reset', 'uncertain')),
    confidence REAL CHECK (confidence BETWEEN 0 AND 1),
    evidence_json TEXT NOT NULL DEFAULT '{}',
    side_news_zh TEXT NOT NULL DEFAULT '',
    checked_at TEXT,
    error_message TEXT NOT NULL DEFAULT '',
    UNIQUE(date, product, slot),
    CHECK (status = 'checked' OR reset_result IS NULL)
);

CREATE TABLE IF NOT EXISTS publish_tasks (
    task_id TEXT PRIMARY KEY NOT NULL,
    date TEXT NOT NULL,
    product TEXT NOT NULL,
    task_type TEXT NOT NULL
        CHECK (task_type IN ('reset_alert', 'uncertain_alert', 'daily_no_reset')),
    source_event_key TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    image_paths_json TEXT NOT NULL DEFAULT '[]',
    evidence_summary TEXT NOT NULL DEFAULT '',
    sensitive_hits_json TEXT NOT NULL DEFAULT '[]',
    feishu_message_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending', 'publishing', 'regenerating', 'published', 'drafted',
        'skipped', 'expired', 'failed'
    )),
    action_requested TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    published_at TEXT,
    result_note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_tasks_date_product_type
    ON publish_tasks(date, product, task_type);
CREATE INDEX IF NOT EXISTS idx_tasks_status_expires ON publish_tasks(status, expires_at);

CREATE TABLE IF NOT EXISTS reset_history (
    id INTEGER PRIMARY KEY,
    product TEXT NOT NULL,
    reset_date TEXT NOT NULL,
    source_tweet_id TEXT NOT NULL DEFAULT '',
    reset_status TEXT NOT NULL CHECK (reset_status IN ('reset', 'partial')),
    notes TEXT NOT NULL DEFAULT '',
    recorded_at TEXT NOT NULL,
    UNIQUE(product, reset_date, source_tweet_id)
);
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the schema atomically and idempotently on an idle connection."""
    if conn.in_transaction:
        raise ValueError("init_schema requires a connection without an active transaction")
    try:
        conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\nCOMMIT;")
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
