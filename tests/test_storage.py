from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import reset_bot.storage.ledger as ledger_module
from reset_bot.storage import (
    DailyCheckRecord,
    InvalidTaskTransitionError,
    Ledger,
    LedgerError,
    PublishTaskRecord,
    ResetMilestoneRecord,
    TaskLockResult,
    TaskNotFoundError,
    TweetRecord,
)
from reset_bot.storage.db import connect_db, init_schema

BJ = ZoneInfo("Asia/Shanghai")
DAY = "2026-12-01"
NOW = datetime(2026, 12, 1, 4, 0, tzinfo=UTC)  # Noon in Beijing.
EOD = datetime(2026, 12, 1, 23, 59, 59, tzinfo=BJ)
ALL_STATUSES = (
    "pending",
    "publishing",
    "regenerating",
    "published",
    "drafted",
    "skipped",
    "expired",
    "failed",
)
ACTIVE_STATUSES = {"pending", "publishing", "regenerating", "published", "drafted"}


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "nested" / "ledger.sqlite3")


def tweet(tweet_id: str = "tweet-1", **changes: Any) -> TweetRecord:
    values = {
        "tweet_id": tweet_id,
        "author_handle": "example_author",
        "product": "alpha",
        "tweet_type": "post",
        "published_at_utc": NOW,
        "content_raw": "重置公告 🐈",
        "media_paths": ("media/announcement.png",),
    }
    values.update(changes)
    return TweetRecord(**values)


def create_task(ledger: Ledger, **changes: Any) -> PublishTaskRecord:
    values = {
        "date_bj": DAY,
        "product": "alpha",
        "task_type": "reset_alert",
        "title": "重置提醒",
        "content": "测试内容",
        "now": NOW,
    }
    values.update(changes)
    return ledger.create_publish_task(**values)


def set_status(ledger: Ledger, task_id: str, status: str) -> None:
    """Set up query/state-guard fixtures independently of lifecycle methods."""
    with closing(connect_db(ledger.db_path)) as conn:
        conn.execute("UPDATE publish_tasks SET status = ? WHERE task_id = ?", (status, task_id))


class RollbackCheckingConnection(sqlite3.Connection):
    """Detect redundant rollbacks while exercising real SQLite transactions."""

    rollback_calls: int = 0

    def rollback(self) -> None:
        self.rollback_calls += 1
        if not self.in_transaction:
            raise sqlite3.OperationalError("rollback called without an active transaction")
        super().rollback()


def test_schema_initialization_is_idempotent_and_configures_connections(ledger: Ledger) -> None:
    assert ledger.db_path.is_file()
    assert create_task(ledger, task_id="persistent").status == "pending"
    ledger.init_db()
    reopened = Ledger(str(ledger.db_path))
    assert reopened.get_publish_task("persistent") is not None
    with closing(connect_db(ledger.db_path)) as conn:
        assert conn.isolation_level is None
        assert conn.row_factory is sqlite3.Row
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        init_schema(conn)
        init_schema(conn)
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert {
            "schema_meta",
            "tweets_seen",
            "daily_checks",
            "publish_tasks",
            "reset_history",
        } <= tables
        assert [tuple(row) for row in conn.execute("SELECT * FROM schema_meta")] == [
            ("schema_version", "1")
        ]
        for index, columns in (
            ("idx_tweets_product_published", ["product", "published_at_utc"]),
            ("idx_tasks_date_product_type", ["date", "product", "task_type"]),
            ("idx_tasks_status_expires", ["status", "expires_at"]),
        ):
            assert [row[2] for row in conn.execute(f"PRAGMA index_info({index})")] == columns
        descending = conn.execute("PRAGMA index_xinfo(idx_tweets_product_published)").fetchall()
        assert descending[1][2:4] == ("published_at_utc", 1)


@pytest.mark.parametrize("status", ["failed", "not_checked"])
@pytest.mark.parametrize("reset_result", ["reset", "partial", "not_reset", "uncertain"])
def test_ac15_db_rejects_results_on_unsuccessful_checks(
    ledger: Ledger, status: str, reset_result: str
) -> None:
    with closing(connect_db(ledger.db_path)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(
                """INSERT INTO daily_checks(date, product, slot, status, reset_result)
                    VALUES (?, 'alpha', '08:00', ?, ?)""",
                (DAY, status, reset_result),
            )
        conn.execute(
            "INSERT INTO daily_checks(date, product, slot, status) VALUES (?, 'alpha', '08:00', ?)",
            (DAY, status),
        )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute("UPDATE daily_checks SET reset_result = ?", (reset_result,))
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            conn.execute(
                "INSERT INTO daily_checks(date, product, slot) VALUES (?, 'alpha', '08:00')", (DAY,)
            )


@pytest.mark.parametrize("column,value", [("status", "unknown"), ("task_type", "unknown")])
def test_publish_task_db_enum_constraints(ledger: Ledger, column: str, value: str) -> None:
    task = create_task(ledger)
    with closing(connect_db(ledger.db_path)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(
                f"UPDATE publish_tasks SET {column} = ? WHERE task_id = ?", (value, task.task_id)
            )
        with pytest.raises(sqlite3.IntegrityError, match="NOT NULL"):
            conn.execute(
                f"UPDATE publish_tasks SET {column} = NULL WHERE task_id = ?", (task.task_id,)
            )
    assert ledger.get_publish_task(task.task_id) == task


def test_tweet_deduplication_roundtrip_and_processing_times(ledger: Ledger) -> None:
    first = tweet(in_reply_to_context="上下文", tweet_type="reply", processed_at=NOW)
    second = tweet("tweet-2", tweet_type="repost", processed_at=NOW - timedelta(hours=1))
    assert not ledger.is_tweet_seen(first.tweet_id)
    assert ledger.mark_tweets_seen([first, first, second]) == 2
    assert ledger.is_tweet_seen(first.tweet_id)
    assert ledger.mark_tweets_seen([replace(first, content_raw="changed")], processed_at=EOD) == 0
    assert ledger.mark_tweets_seen([]) == 0
    records = {row.tweet_id: row for row in ledger.get_seen_tweets("alpha")}
    assert records == {first.tweet_id: first, second.tweet_id: second}
    override = NOW + timedelta(hours=1)
    assert ledger.mark_tweets_seen([tweet("tweet-3", processed_at=NOW)], processed_at=override) == 1
    assert (
        next(t for t in ledger.get_seen_tweets("alpha") if t.tweet_id == "tweet-3").processed_at
        == override
    )
    before = datetime.now(UTC)
    ledger.mark_tweets_seen([tweet("automatic", product="beta")])
    automatic = ledger.get_seen_tweets("beta")[0]
    assert before <= automatic.processed_at <= datetime.now(UTC)


def test_filter_unseen_tweet_ids_handles_duplicates_empty_and_large_batches(ledger: Ledger) -> None:
    ledger.mark_tweets_seen([tweet("id-0"), tweet("id-1000")])
    candidates = [f"id-{index}" for index in range(1200)]
    assert ledger.filter_unseen_tweet_ids([]) == set()
    assert ledger.filter_unseen_tweet_ids(candidates + ["id-0", "id-5"]) == (
        set(candidates) - {"id-0", "id-1000"}
    )


def test_tweet_rolling_window_normalizes_offsets_and_orders_microseconds(ledger: Ledger) -> None:
    ledger.mark_tweets_seen(
        [
            tweet("old", published_at_utc=NOW - timedelta(days=1)),
            tweet("boundary", published_at_utc=NOW.astimezone(BJ)),
            tweet("new", published_at_utc=NOW + timedelta(microseconds=1)),
            tweet("other-product", product="beta", published_at_utc=NOW + timedelta(days=1)),
        ]
    )
    assert [t.tweet_id for t in ledger.get_seen_tweets("alpha")] == ["new", "boundary", "old"]
    assert [t.tweet_id for t in ledger.get_seen_tweets("alpha", since_utc=NOW.astimezone(BJ))] == [
        "new",
        "boundary",
    ]
    assert len(ledger.get_seen_tweets("alpha", limit=1)) == 1
    assert ledger.get_seen_tweets("alpha", limit=0) == []
    assert ledger.get_seen_tweets("missing") == []
    with pytest.raises(ValueError, match="limit"):
        ledger.get_seen_tweets("alpha", limit=-1)


def test_successful_check_cursor_ignores_failed_unchecked_and_other_products(
    ledger: Ledger,
) -> None:
    assert ledger.get_last_successful_check_time("alpha") is None
    ledger.ensure_daily_slots(DAY, {"alpha": ["08:00", "16:00"]})
    ledger.record_check_failure(DAY, "alpha", "08:00", error_message="timeout", checked_at=NOW)
    assert ledger.get_last_successful_check_time("alpha") is None
    for slot, timestamp, product in (
        ("08:00", NOW, "alpha"),
        ("09:00", NOW + timedelta(microseconds=1), "alpha"),
        ("09:00", NOW + timedelta(hours=5), "beta"),
    ):
        ledger.record_check_success(
            DAY,
            product,
            slot,
            reset_result="not_reset",
            confidence=0.9,
            checked_at=timestamp.astimezone(BJ),
        )
    ledger.record_check_failure(
        DAY, "alpha", "16:00", error_message="network", checked_at=NOW + timedelta(hours=6)
    )
    assert ledger.get_last_successful_check_time("alpha") == NOW + timedelta(microseconds=1)


def test_daily_slot_initialization_success_failure_and_retry(ledger: Ledger) -> None:
    schedules = {"alpha": ["08:00", "16:00", "08:00"], "beta": ["09:00"]}
    ledger.ensure_daily_slots(DAY, schedules)
    ledger.ensure_daily_slots(DAY, schedules)
    initial = ledger.get_daily_checks(DAY)
    assert len(initial) == 3
    assert all(isinstance(row, DailyCheckRecord) for row in initial)
    assert all(row.status == "not_checked" and row.reset_result is None for row in initial)
    assert all(
        row.checked_at is None and row.confidence is None and row.evidence == {} for row in initial
    )
    evidence = {"tweets": ["tweet-1"], "判断": {"partial": True, "missing": None}}
    success = ledger.record_check_success(
        DAY,
        "alpha",
        "08:00",
        reset_result="partial",
        confidence=0.8,
        evidence=evidence,
        side_news_zh="其他新闻",
        checked_at=NOW.astimezone(BJ),
    )
    assert success.status == "checked" and success.reset_result == "partial"
    assert success.confidence == 0.8 and success.checked_at == NOW
    assert success.evidence == evidence and success.side_news_zh == "其他新闻"
    ledger.ensure_daily_slots(DAY, schedules)
    assert ledger.get_daily_checks(DAY, "alpha")[0] == success
    failed = ledger.record_check_failure(
        DAY, "alpha", "08:00", error_message="network timeout", checked_at=NOW + timedelta(hours=1)
    )
    assert failed.id == success.id
    assert failed.status == "failed" and failed.reset_result is None and failed.confidence is None
    assert failed.error_message == "network timeout"
    assert failed.evidence == {} and failed.side_news_zh == ""
    retry = ledger.record_check_success(
        DAY, "alpha", "08:00", reset_result="not_reset", confidence=1.0, checked_at=NOW
    )
    assert retry.id == success.id and retry.error_message == ""
    assert retry.reset_result == "not_reset" and retry.status == "checked"
    assert len(ledger.get_daily_checks(DAY, "alpha")) == 2
    assert ledger.get_daily_checks("2026-12-02") == []


@pytest.mark.parametrize("result", ["reset", "partial", "not_reset", "uncertain"])
def test_check_success_can_upsert_without_ensuring_slots(ledger: Ledger, result: str) -> None:
    record = ledger.record_check_success(
        DAY, "alpha", "08:00", reset_result=result, confidence=0.75
    )
    assert record.reset_result == result
    assert record.checked_at.tzinfo == UTC


def test_failure_can_upsert_without_ensuring_slots(ledger: Ledger) -> None:
    failed = ledger.record_check_failure(DAY, "alpha", "08:00", error_message="unavailable")
    assert failed.status == "failed"
    assert failed.reset_result is None and failed.confidence is None
    assert failed.checked_at.tzinfo == UTC


def test_missed_slots_with_failure_toggle_and_utc_clock(ledger: Ledger) -> None:
    schedules = {"alpha": ["08:00", "10:00", "12:00", "16:00"], "beta": ["09:00", "17:00"]}
    ledger.ensure_daily_slots(DAY, schedules)
    ledger.record_check_success(DAY, "alpha", "08:00", reset_result="reset", confidence=1)
    ledger.record_check_failure(DAY, "alpha", "10:00", error_message="timeout")
    assert ledger.get_missed_slots(DAY, NOW, schedules) == {"alpha": ["12:00"], "beta": ["09:00"]}
    expected = {"alpha": ["10:00", "12:00"], "beta": ["09:00"]}
    assert (
        ledger.get_missed_slots(DAY, NOW.astimezone(BJ), schedules, include_failed=True) == expected
    )
    assert (
        ledger.get_missed_slots(
            DAY, NOW.astimezone(ZoneInfo("America/New_York")), schedules, include_failed=True
        )
        == expected
    )
    assert ledger.get_missed_slots(DAY, NOW - timedelta(microseconds=1), {"alpha": ["12:00"]}) == {}


def test_missed_slots_handles_missing_rows_past_and_future_days(ledger: Ledger) -> None:
    schedules = {"alpha": ["23:59", "00:00", "00:00"], "empty": []}
    assert ledger.get_missed_slots("2026-11-30", NOW, schedules) == {"alpha": ["00:00", "23:59"]}
    assert ledger.get_missed_slots("2026-12-02", NOW, schedules) == {}
    # UTC November 30 is already December 1 in Beijing.
    midnight_bj = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    assert ledger.get_missed_slots(DAY, midnight_bj, schedules) == {"alpha": ["00:00"]}
    assert ledger.get_daily_checks(DAY) == []


def test_reset_history_counter_and_retry_deduplication(ledger: Ledger) -> None:
    assert ledger.days_since_last_reset("alpha", as_of_date_bj=DAY) is None
    assert ledger.get_last_reset_date("alpha", as_of_date_bj=DAY) is None
    assert ledger.record_reset_milestone(
        "alpha", "2026-11-28", source_tweet_id="tweet-1", recorded_at=NOW
    )
    assert not ledger.record_reset_milestone(
        "alpha", "2026-11-28", source_tweet_id="tweet-1", notes="retry", recorded_at=EOD
    )
    assert ledger.record_reset_milestone("alpha", "2026-12-05", source_tweet_id="future")
    assert ledger.get_last_reset_date("alpha", as_of_date_bj=DAY) == "2026-11-28"
    assert ledger.days_since_last_reset("alpha", as_of_date_bj=DAY) == 3
    assert ledger.days_since_last_reset("alpha", as_of_date_bj="2026-11-27") is None
    assert ledger.record_reset_milestone("alpha", DAY, reset_status="partial", notes="部分重置")
    assert not ledger.record_reset_milestone("alpha", DAY)
    assert ledger.days_since_last_reset("alpha", as_of_date_bj=DAY) == 0
    assert ledger.days_since_last_reset("beta", as_of_date_bj=DAY) is None
    assert ledger.record_reset_milestone("beta", DAY, source_tweet_id="tweet-1")
    assert ledger.record_reset_milestone("alpha", "2026-11-28", source_tweet_id="tweet-2")
    with closing(connect_db(ledger.db_path)) as conn:
        row = dict(
            conn.execute(
                "SELECT * FROM reset_history WHERE source_tweet_id = 'tweet-1' AND product = 'alpha'"
            ).fetchone()
        )
    row["recorded_at"] = datetime.fromisoformat(row["recorded_at"])
    milestone = ResetMilestoneRecord(**row)
    assert milestone.recorded_at == NOW and milestone.notes == ""


def test_reset_counter_across_year_and_leap_day(ledger: Ledger) -> None:
    ledger.record_reset_milestone("alpha", "2024-02-28")
    assert ledger.days_since_last_reset("alpha", as_of_date_bj="2024-03-01") == 2
    ledger.record_reset_milestone("alpha", "2025-12-31")
    assert ledger.days_since_last_reset("alpha", as_of_date_bj="2026-01-02") == 2


def test_publish_task_roundtrip_defaults_and_feishu_message(ledger: Ledger) -> None:
    task = create_task(
        ledger,
        task_id="task-1",
        source_event_key="tweet:event",
        tags=["重置", "alpha"],
        image_paths=["media/card.png"],
        sensitive_hits=["example term"],
        evidence_summary="证据",
        now=NOW.astimezone(BJ),
    )
    assert task.task_id == "task-1" and task.status == "pending"
    assert task.tags == ("重置", "alpha") and task.image_paths == ("media/card.png",)
    assert task.sensitive_hits == ("example term",) and task.evidence_summary == "证据"
    assert task.created_at == NOW and task.updated_at == NOW
    assert task.published_at is None and task.action_requested == "" and task.result_note == ""
    assert task.expires_at.isoformat() == "2026-12-01T23:59:59+08:00"
    assert ledger.get_publish_task(task.task_id) == task
    before = datetime.now(UTC)
    ledger.update_feishu_message_id(task.task_id, "message-1")
    updated = ledger.get_publish_task(task.task_id)
    assert (
        updated.feishu_message_id == "message-1"
        and before <= updated.updated_at <= datetime.now(UTC)
    )
    assert updated.created_at == task.created_at
    assert ledger.get_publish_task("missing") is None
    with pytest.raises(TaskNotFoundError):
        ledger.update_feishu_message_id("missing", "message-2")
    with pytest.raises(sqlite3.IntegrityError):
        create_task(ledger, task_id="task-1")
    automatic = create_task(ledger, now=None)
    assert automatic.task_id != task.task_id
    assert automatic.created_at.tzinfo == UTC


def test_configured_timezone_sets_default_expiry(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "utc.sqlite3", timezone="UTC")
    task = create_task(ledger)
    assert task.expires_at.isoformat() == "2026-12-01T23:59:59+00:00"


@pytest.mark.parametrize("status", ALL_STATUSES)
@pytest.mark.parametrize("task_type", ["reset_alert", "uncertain_alert", "daily_no_reset"])
def test_same_day_duplicate_queries(ledger: Ledger, status: str, task_type: str) -> None:
    task = create_task(ledger, task_type=task_type, source_event_key="event-1")
    set_status(ledger, task.task_id, status)
    active = status in ACTIVE_STATUSES
    assert ledger.has_active_or_published_reset(DAY, "alpha") == (
        active and task_type == "reset_alert"
    )
    assert ledger.has_source_event_task(DAY, "event-1") == active
    assert ledger.has_any_daily_task(DAY) == active
    assert ledger.has_any_daily_task(DAY, include_skipped=True) == (active or status == "skipped")
    assert ledger.count_daily_posts(DAY) == int(active)
    assert not ledger.has_active_or_published_reset(DAY, "beta")
    assert not ledger.has_source_event_task(DAY, "")
    assert not ledger.has_source_event_task(DAY, "other-event")
    assert not ledger.has_source_event_task("2026-12-02", "event-1")
    assert not ledger.has_active_or_published_reset("2026-12-02", "alpha")
    assert not ledger.has_any_daily_task("2026-12-02", include_skipped=True)
    assert ledger.count_daily_posts("2026-12-02") == 0


def test_daily_count_includes_all_products_and_types_but_not_empty_source_keys(
    ledger: Ledger,
) -> None:
    assert ledger.count_daily_posts(DAY) == 0 and not ledger.has_any_daily_task(DAY)
    for status in ALL_STATUSES:
        task = create_task(ledger, product=status, task_type="uncertain_alert")
        set_status(ledger, task.task_id, status)
    create_task(ledger, date_bj="2026-12-02")
    assert ledger.count_daily_posts(DAY) == 5
    assert not ledger.has_source_event_task(DAY, "")


@pytest.mark.parametrize("separate_instances", [False, True])
def test_ac13_eight_threads_have_exactly_one_lock_winner(
    ledger: Ledger, separate_instances: bool
) -> None:
    task = create_task(ledger)
    instances = [Ledger(ledger.db_path) for _ in range(8)] if separate_instances else [ledger] * 8
    barrier = Barrier(8)

    def contend(instance: Ledger) -> TaskLockResult:
        barrier.wait(timeout=10)
        return instance.acquire_task_lock(task.task_id, "publish", now=NOW)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(contend, instances))
    assert sum(result.acquired for result in results) == 1
    assert [result.reason for result in results].count("acquired") == 1
    assert [result.reason for result in results].count("already_publishing") == 7
    assert all(result.task.status == "publishing" for result in results)
    assert ledger.get_publish_task(task.task_id).status == "publishing"


def test_lock_uses_explicit_immediate_transaction(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = create_task(ledger)
    statements: list[str] = []

    def traced_connection(path: Path | str) -> sqlite3.Connection:
        conn = connect_db(path)
        assert conn.isolation_level is None
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(ledger_module, "connect_db", traced_connection)
    ledger.acquire_task_lock(task.task_id, "publish", now=NOW)
    assert statements[0] == "BEGIN IMMEDIATE"
    assert statements[-1] == "COMMIT"
    assert next(i for i, sql in enumerate(statements) if sql.startswith("SELECT")) > 0


def test_missing_task_lock(ledger: Ledger) -> None:
    assert ledger.acquire_task_lock("missing", "publish", now=NOW) == TaskLockResult(
        False, "not_found", None
    )


@pytest.mark.parametrize("action", ["publish", "draft", "skip", "regenerate"])
def test_ac14_expired_task_rejects_every_action_and_persists(ledger: Ledger, action: str) -> None:
    task = create_task(ledger)
    result = ledger.acquire_task_lock(task.task_id, action, now=EOD + timedelta(microseconds=1))
    assert not result.acquired and result.reason == "expired"
    assert result.task.status == "expired" and result.task.action_requested == ""
    assert result.task.updated_at == EOD + timedelta(microseconds=1)
    assert Ledger(ledger.db_path).get_publish_task(task.task_id) == result.task
    assert ledger.acquire_task_lock(task.task_id, action, now=NOW).reason == "already_expired"


def test_lock_accepts_exact_expiry_and_uses_instant_not_local_date(ledger: Ledger) -> None:
    task = create_task(ledger)
    result = ledger.acquire_task_lock(task.task_id, "publish", now=EOD.astimezone(UTC))
    assert result.acquired
    later = EOD + timedelta(seconds=1)
    assert (
        ledger.acquire_task_lock(task.task_id, "publish", now=later).reason == "already_publishing"
    )


def test_ttl_sweep_handles_offsets_precision_and_only_pending_tasks(ledger: Ledger) -> None:
    expiries = {
        "overdue-east": "2026-12-01T12:00:00+09:00",  # 03:00 UTC
        "overdue-west": "2026-11-30T23:00:00-04:00",  # 03:00 UTC
        "overdue-micro": "2026-12-01T11:59:59.999999+08:00",
        "equal": "2026-11-30T23:00:00-05:00",  # 04:00 UTC
        "future-west": "2026-11-30T23:30:00-05:00",  # 04:30 UTC
        "future-micro": "2026-12-01T04:00:00.000001+00:00",
    }
    for identifier, expiry in expiries.items():
        task = create_task(ledger, task_id=identifier, expires_at=datetime.fromisoformat(expiry))
        assert task.expires_at.utcoffset() == timedelta(hours=8)
    # Also exercise mixed ISO offsets already on disk (e.g. another writer).
    with closing(connect_db(ledger.db_path)) as conn:
        conn.executemany(
            "UPDATE publish_tasks SET expires_at = ? WHERE task_id = ?",
            [(expiry, identifier) for identifier, expiry in expiries.items()],
        )
    for status in set(ALL_STATUSES) - {"pending"}:
        task = create_task(ledger, task_id=status, expires_at=NOW - timedelta(seconds=1))
        set_status(ledger, task.task_id, status)
    assert ledger.expire_overdue_tasks(now=NOW.astimezone(BJ)) == 3
    assert ledger.expire_overdue_tasks(now=NOW) == 0
    for identifier in expiries:
        task = ledger.get_publish_task(identifier)
        assert task.status == ("expired" if identifier.startswith("overdue") else "pending")
    for status in set(ALL_STATUSES) - {"pending"}:
        assert ledger.get_publish_task(status).status == status
    assert ledger.expire_overdue_tasks(now=NOW + timedelta(microseconds=1)) == 1
    assert ledger.expire_overdue_tasks(now=NOW + timedelta(hours=1)) == 2


@pytest.mark.parametrize(
    "action,final_status",
    [("publish", "published"), ("publish", "drafted"), ("draft", "drafted")],
)
def test_publish_and_draft_lifecycle(ledger: Ledger, action: str, final_status: str) -> None:
    task = create_task(ledger)
    locked = ledger.acquire_task_lock(task.task_id, action, now=NOW)
    assert locked.acquired and locked.task.status == "publishing"
    assert locked.task.action_requested == action and locked.task.published_at is None
    finished_at = NOW + timedelta(minutes=1)
    completed = ledger.complete_task(
        task.task_id, final_status, now=finished_at.astimezone(BJ), result_note="完成"
    )
    assert completed.status == final_status and completed.result_note == "完成"
    assert completed.published_at == finished_at and completed.updated_at == finished_at
    assert completed.created_at == task.created_at and completed.action_requested == action
    assert ledger.get_publish_task(task.task_id) == completed
    assert (
        ledger.acquire_task_lock(task.task_id, action, now=NOW).reason == f"already_{final_status}"
    )
    with pytest.raises(InvalidTaskTransitionError):
        ledger.complete_task(task.task_id, final_status, now=NOW)


def test_skip_lifecycle(ledger: Ledger) -> None:
    task = create_task(ledger)
    result = ledger.acquire_task_lock(task.task_id, "skip", now=NOW)
    assert result.acquired and result.task.status == "skipped"
    assert result.task.action_requested == "skip" and result.task.published_at is None
    assert ledger.acquire_task_lock(task.task_id, "publish", now=NOW).reason == "already_skipped"
    assert not ledger.has_any_daily_task(DAY)
    assert ledger.has_any_daily_task(DAY, include_skipped=True)


@pytest.mark.parametrize("evidence_summary", [None, "", "新证据"])
def test_regenerate_then_publish_lifecycle(ledger: Ledger, evidence_summary: str | None) -> None:
    task = create_task(ledger, evidence_summary="旧证据")
    ledger.update_feishu_message_id(task.task_id, "original-card")
    result = ledger.acquire_task_lock(task.task_id, "regenerate", now=NOW)
    assert result.acquired and result.task.status == "regenerating"
    assert result.task.action_requested == "regenerate"
    assert (
        ledger.acquire_task_lock(task.task_id, "publish", now=NOW).reason == "already_regenerating"
    )
    regenerated = ledger.complete_regeneration(
        task.task_id,
        title="新标题",
        content="新内容",
        tags=["新标签"],
        image_paths=["media/new.png"],
        sensitive_hits=["review"],
        evidence_summary=evidence_summary,
        now=NOW + timedelta(minutes=1),
    )
    assert regenerated.status == "pending" and regenerated.action_requested == ""
    assert regenerated.title == "新标题" and regenerated.content == "新内容"
    assert regenerated.tags == ("新标签",) and regenerated.image_paths == ("media/new.png",)
    assert regenerated.sensitive_hits == ("review",)
    assert regenerated.evidence_summary == (
        "旧证据" if evidence_summary is None else evidence_summary
    )
    assert regenerated.expires_at == task.expires_at and regenerated.created_at == task.created_at
    assert regenerated.feishu_message_id == "original-card"
    assert ledger.acquire_task_lock(
        task.task_id, "publish", now=NOW + timedelta(minutes=2)
    ).acquired
    assert (
        ledger.complete_task(task.task_id, "published", now=NOW + timedelta(minutes=3)).status
        == "published"
    )


@pytest.mark.parametrize("action", ["publish", "regenerate"])
@pytest.mark.parametrize("final_status", ["failed", "pending"])
def test_completion_can_fail_or_release_for_retry(
    ledger: Ledger, action: str, final_status: str
) -> None:
    task = create_task(ledger)
    ledger.acquire_task_lock(task.task_id, action, now=NOW)
    result = ledger.complete_task(task.task_id, final_status, result_note="retry reason", now=NOW)
    assert result.status == final_status and result.published_at is None
    assert result.result_note == "retry reason"
    if final_status == "pending":
        assert result.action_requested == ""
        assert ledger.acquire_task_lock(task.task_id, "publish", now=NOW).acquired
    else:
        assert ledger.acquire_task_lock(task.task_id, "publish", now=NOW).reason == "already_failed"


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_state_guards_prevent_invalid_transitions(ledger: Ledger, status: str) -> None:
    task = create_task(ledger)
    set_status(ledger, task.task_id, status)
    original = ledger.get_publish_task(task.task_id)
    if status != "pending":
        result = ledger.acquire_task_lock(task.task_id, "publish", now=NOW)
        assert not result.acquired and result.reason == f"already_{status}"
    if status != "publishing":
        with pytest.raises(InvalidTaskTransitionError):
            ledger.complete_task(task.task_id, "published", now=NOW)
    if status != "regenerating":
        with pytest.raises(InvalidTaskTransitionError):
            ledger.complete_regeneration(
                task.task_id,
                title="changed",
                content="changed",
                tags=(),
                image_paths=(),
                sensitive_hits=(),
                now=NOW,
            )
    assert ledger.get_publish_task(task.task_id) == original


def test_missing_task_completions_raise_public_errors(ledger: Ledger) -> None:
    assert issubclass(TaskNotFoundError, LedgerError)
    assert issubclass(InvalidTaskTransitionError, LedgerError)
    with pytest.raises(TaskNotFoundError):
        ledger.complete_task("missing", "published", now=NOW)
    with pytest.raises(TaskNotFoundError):
        ledger.complete_regeneration(
            "missing", title="", content="", tags=(), image_paths=(), sensitive_hits=(), now=NOW
        )


def test_invalid_actions_results_and_content_do_not_mutate_state(ledger: Ledger) -> None:
    task = create_task(ledger)
    with pytest.raises(ValueError, match="action"):
        ledger.acquire_task_lock(task.task_id, "delete", now=NOW)
    with pytest.raises(ValueError, match="final_status"):
        ledger.complete_task(task.task_id, "skipped", now=NOW)
    with pytest.raises(ValueError, match="task_type"):
        create_task(ledger, task_type="unknown")
    with pytest.raises(ValueError, match="reset_status"):
        ledger.record_reset_milestone("alpha", DAY, reset_status="not_reset")
    with pytest.raises(ValueError, match="reset_result"):
        ledger.record_check_success(DAY, "alpha", "08:00", reset_result="unknown", confidence=1)
    assert ledger.get_publish_task(task.task_id) == task
    ledger.acquire_task_lock(task.task_id, "regenerate", now=NOW)
    with pytest.raises(ValueError, match="sequence"):
        ledger.complete_regeneration(
            task.task_id,
            title="changed",
            content="changed",
            tags="bad",
            image_paths=(),
            sensitive_hits=(),
            now=NOW,
        )
    assert ledger.get_publish_task(task.task_id).title == task.title
    # A failed write releases its transaction so subsequent operations work.
    assert ledger.complete_task(task.task_id, "pending", now=NOW).status == "pending"


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_confidence_rejected(ledger: Ledger, confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        ledger.record_check_success(
            DAY, "alpha", "08:00", reset_result="reset", confidence=confidence
        )
    assert ledger.get_daily_checks(DAY) == []


@pytest.mark.parametrize("bad_day", ["20261201", "2026-W49-2", "2026-02-30", "2026-1-1"])
def test_dates_must_be_canonical(ledger: Ledger, bad_day: str) -> None:
    with pytest.raises(ValueError):
        ledger.ensure_daily_slots(bad_day, {"alpha": ["08:00"]})
    with pytest.raises(ValueError):
        create_task(ledger, date_bj=bad_day)
    with pytest.raises(ValueError):
        ledger.record_reset_milestone("alpha", bad_day)
    with pytest.raises(ValueError):
        ledger.list_publish_tasks(bad_day)


@pytest.mark.parametrize("bad_slot", ["8:00", "24:00", "08:60", "08:00:00", "08:00\n"])
def test_slots_are_validated_before_any_insert(ledger: Ledger, bad_slot: str) -> None:
    with pytest.raises(ValueError, match="HH:MM"):
        ledger.ensure_daily_slots(DAY, {"alpha": ["08:00", bad_slot]})
    assert ledger.get_daily_checks(DAY) == []


def test_public_records_are_frozen_and_reject_naive_timestamps(ledger: Ledger) -> None:
    naive = NOW.replace(tzinfo=None)
    records = [
        tweet(),
        create_task(ledger),
        ledger.record_check_failure(DAY, "alpha", "08:00", error_message="timeout", checked_at=NOW),
        ResetMilestoneRecord(1, "alpha", DAY, "", "reset", "", NOW),
        TaskLockResult(False, "not_found", None),
    ]
    for record in records:
        field = next(iter(record.__dataclass_fields__))
        with pytest.raises(FrozenInstanceError):
            setattr(record, field, None)
    for record, field in (
        (records[0], "published_at_utc"),
        (records[0], "processed_at"),
        (records[1], "expires_at"),
        (records[1], "created_at"),
        (records[1], "updated_at"),
        (records[1], "published_at"),
        (records[2], "checked_at"),
        (records[3], "recorded_at"),
    ):
        with pytest.raises(ValueError, match="timezone-aware"):
            replace(record, **{field: naive})


@pytest.mark.parametrize(
    "operation",
    [
        "create",
        "expiry",
        "lock",
        "complete",
        "regenerate",
        "sweep",
        "check_success",
        "check_failure",
        "milestone",
        "mark",
        "window",
        "missed",
    ],
)
def test_all_datetime_inputs_reject_naive_values(ledger: Ledger, operation: str) -> None:
    naive = NOW.replace(tzinfo=None)
    task = create_task(ledger)
    ledger.acquire_task_lock(task.task_id, "regenerate", now=NOW)
    operations = {
        "create": lambda: create_task(ledger, now=naive),
        "expiry": lambda: create_task(ledger, expires_at=naive),
        "lock": lambda: ledger.acquire_task_lock(task.task_id, "publish", now=naive),
        "complete": lambda: ledger.complete_task(task.task_id, "pending", now=naive),
        "regenerate": lambda: ledger.complete_regeneration(
            task.task_id,
            title="",
            content="",
            tags=(),
            image_paths=(),
            sensitive_hits=(),
            now=naive,
        ),
        "sweep": lambda: ledger.expire_overdue_tasks(now=naive),
        "check_success": lambda: ledger.record_check_success(
            DAY, "alpha", "08:00", reset_result="reset", confidence=1, checked_at=naive
        ),
        "check_failure": lambda: ledger.record_check_failure(
            DAY, "alpha", "08:00", error_message="timeout", checked_at=naive
        ),
        "milestone": lambda: ledger.record_reset_milestone("alpha", DAY, recorded_at=naive),
        "mark": lambda: ledger.mark_tweets_seen([tweet()], processed_at=naive),
        "window": lambda: ledger.get_seen_tweets("alpha", since_utc=naive),
        "missed": lambda: ledger.get_missed_slots(DAY, naive, {"alpha": ["08:00"]}),
    }
    with pytest.raises(ValueError, match="timezone-aware"):
        operations[operation]()


def test_persisted_timestamps_use_utc_except_beijing_expiry(ledger: Ledger) -> None:
    local = NOW.astimezone(ZoneInfo("America/New_York"))
    ledger.mark_tweets_seen([tweet(published_at_utc=local)], processed_at=local)
    ledger.record_check_success(
        DAY, "alpha", "08:00", reset_result="reset", confidence=1, checked_at=local
    )
    ledger.record_reset_milestone("alpha", DAY, recorded_at=local)
    task = create_task(ledger, now=local, expires_at=EOD.astimezone(UTC))
    ledger.acquire_task_lock(task.task_id, "publish", now=local)
    ledger.complete_task(task.task_id, "published", now=local)
    with closing(connect_db(ledger.db_path)) as conn:
        for table, columns in (
            ("tweets_seen", "published_at_utc, processed_at"),
            ("daily_checks", "checked_at"),
            ("reset_history", "recorded_at"),
            ("publish_tasks", "created_at, updated_at, published_at"),
        ):
            for value in conn.execute(f"SELECT {columns} FROM {table}").fetchone():
                assert value.endswith("+00:00")
                assert datetime.fromisoformat(value) == NOW
        expiry = conn.execute("SELECT expires_at FROM publish_tasks").fetchone()[0]
        assert expiry == "2026-12-01T23:59:59+08:00"


def test_memory_database_is_explicitly_rejected() -> None:
    with pytest.raises(ValueError, match="file"):
        Ledger(":memory:")


@pytest.mark.parametrize("final_status", ["published", "drafted"])
def test_regenerating_cannot_complete_as_publication(ledger: Ledger, final_status: str) -> None:
    task = create_task(ledger)
    locked = ledger.acquire_task_lock(task.task_id, "regenerate", now=NOW)
    assert locked.acquired and locked.task.status == "regenerating"
    with pytest.raises(InvalidTaskTransitionError, match="pending or failed"):
        ledger.complete_task(
            task.task_id,
            final_status,
            result_note="must not be saved",
            now=NOW + timedelta(minutes=5),
        )
    assert ledger.get_publish_task(task.task_id) == locked.task


def test_init_schema_preserves_begin_lock_error_without_rollback(tmp_path: Path) -> None:
    path = tmp_path / "locked.sqlite3"
    with (
        closing(connect_db(path)) as blocker,
        closing(
            sqlite3.connect(
                path, isolation_level=None, timeout=0, factory=RollbackCheckingConnection
            )
        ) as conn,
    ):
        blocker.execute("BEGIN IMMEDIATE")
        try:
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                init_schema(conn)
            assert not conn.in_transaction
            assert conn.rollback_calls == 0
        finally:
            blocker.rollback()
        # The same connection remains usable once the lock is released.
        init_schema(conn)
        assert (
            conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
            == "1"
        )


@pytest.mark.parametrize("conflict_action", ["ABORT", "ROLLBACK"])
def test_transaction_preserves_sql_error_and_rolls_back_only_when_active(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, conflict_action: str
) -> None:
    opened: list[RollbackCheckingConnection] = []

    def checked_connection(path: Path | str) -> RollbackCheckingConnection:
        conn = sqlite3.connect(path, isolation_level=None, factory=RollbackCheckingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(ledger_module, "connect_db", checked_connection)
    with (
        pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"),
        ledger._transaction() as conn,
    ):
        conn.execute("INSERT INTO schema_meta(key, value) VALUES ('transient', '1')")
        # ROLLBACK ends the transaction itself; ABORT leaves it active.
        conn.execute(
            f"INSERT OR {conflict_action} INTO schema_meta(key, value) "
            "VALUES ('schema_version', '2')"
        )
    assert opened[0].rollback_calls == (1 if conflict_action == "ABORT" else 0)
    with closing(connect_db(ledger.db_path)) as conn:
        assert [tuple(row) for row in conn.execute("SELECT * FROM schema_meta")] == [
            ("schema_version", "1")
        ]


@pytest.mark.parametrize(
    "timezone,expected_today,expected_yesterday",
    [
        ("UTC", {"alpha": ["00:00", "04:00"]}, {"alpha": ["22:59", "23:00", "23:01"]}),
        ("America/New_York", {}, {"alpha": ["22:59", "23:00"]}),
    ],
)
def test_missed_slots_use_configured_timezone(
    tmp_path: Path,
    timezone: str,
    expected_today: dict[str, list[str]],
    expected_yesterday: dict[str, list[str]],
) -> None:
    ledger = Ledger(tmp_path / "custom_timezone.sqlite3", timezone=timezone)
    # NOW is December 1 04:00 UTC, but still November 30 23:00 in New York.
    assert (
        ledger.get_missed_slots(DAY, NOW.astimezone(BJ), {"alpha": ["00:00", "04:00", "08:00"]})
        == expected_today
    )
    assert (
        ledger.get_missed_slots("2026-11-30", NOW, {"alpha": ["22:59", "23:00", "23:01"]})
        == expected_yesterday
    )


def test_list_publish_tasks_filters_and_orders_by_creation_then_id(ledger: Ledger) -> None:
    assert ledger.list_publish_tasks(DAY) == []
    late = create_task(ledger, task_id="a-late", now=NOW + timedelta(hours=1))
    tie_z = create_task(ledger, task_id="z-tie", product="beta", task_type="daily_no_reset")
    tie_a = create_task(
        ledger,
        task_id="a-tie",
        task_type="uncertain_alert",
        now=NOW.astimezone(BJ),
        tags=("review",),
        image_paths=("media/card.png",),
        sensitive_hits=("example",),
    )
    early = create_task(ledger, task_id="z-early", now=NOW - timedelta(hours=1))
    other_day = create_task(
        ledger, task_id="other-day", date_bj="2026-12-02", now=NOW - timedelta(hours=2)
    )

    assert ledger.list_publish_tasks(DAY) == [early, tie_a, tie_z, late]
    assert ledger.list_publish_tasks(DAY, product="alpha") == [early, tie_a, late]
    assert ledger.list_publish_tasks(DAY, product="beta") == [tie_z]
    assert ledger.list_publish_tasks(DAY, task_type="reset_alert") == [early, late]
    assert ledger.list_publish_tasks(DAY, task_type="uncertain_alert") == [tie_a]
    assert ledger.list_publish_tasks(DAY, task_type="daily_no_reset") == [tie_z]
    assert ledger.list_publish_tasks(DAY, product="alpha", task_type="reset_alert") == [early, late]
    assert ledger.list_publish_tasks(DAY, product="alpha", task_type="daily_no_reset") == []
    assert ledger.list_publish_tasks(DAY, product="missing") == []
    assert ledger.list_publish_tasks(DAY, product="' OR 1=1 --") == []
    assert ledger.list_publish_tasks(DAY, product="") == []
    assert ledger.list_publish_tasks("2026-12-02") == [other_day]
    assert ledger.list_publish_tasks("2026-12-03") == []


def test_list_publish_tasks_includes_every_status(ledger: Ledger) -> None:
    expected = []
    for status in ALL_STATUSES:
        task = create_task(ledger, task_id=status)
        set_status(ledger, task.task_id, status)
        expected.append(replace(task, status=status))
    assert ledger.list_publish_tasks(DAY) == sorted(expected, key=lambda task: task.task_id)


@pytest.mark.parametrize("task_type", ["", "unknown", "RESET_ALERT", "reset_alert' OR 1=1 --"])
def test_list_publish_tasks_rejects_invalid_task_types(ledger: Ledger, task_type: str) -> None:
    with pytest.raises(ValueError, match="task_type"):
        ledger.list_publish_tasks(DAY, task_type=task_type)
