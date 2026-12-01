"""Durable state ledger with serialized task transitions and aware timestamps."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any, get_args
from uuid import uuid4
from zoneinfo import ZoneInfo

from .db import connect_db, init_schema
from .models import (
    DailyCheckRecord,
    PublishTaskRecord,
    ResetResult,
    ResetStatus,
    TaskAction,
    TaskCompletionStatus,
    TaskLockResult,
    TaskType,
    TweetRecord,
    _as_utc,
    _require_aware,
)

_ACTIVE_STATUSES = ("pending", "publishing", "regenerating", "published", "drafted")
_ACTIVE_SQL = "('pending', 'publishing', 'regenerating', 'published', 'drafted')"


class LedgerError(RuntimeError):
    """Base class for ledger lifecycle errors."""


class TaskNotFoundError(LedgerError):
    """The requested publish task does not exist."""


class InvalidTaskTransitionError(LedgerError):
    """The task's current state does not permit this operation."""


def _date(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("date must use YYYY-MM-DD")
    return parsed


def _slot(value: str) -> time:
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise ValueError("slot must use HH:MM between 00:00 and 23:59")
    return time.fromisoformat(value)


def _choice(value: str, choices: tuple[str, ...], name: str) -> None:
    if value not in choices:
        raise ValueError(f"invalid {name}")


def _now(value: datetime | None) -> datetime:
    return datetime.now(UTC) if value is None else _as_utc(value)


def _utc_text(value: datetime) -> str:
    # Fixed precision makes UTC TEXT ordering identical to instant ordering.
    return _as_utc(value).isoformat(timespec="microseconds")


def _parse_optional(value: str | None) -> datetime | None:
    return None if value is None else _as_utc(datetime.fromisoformat(value))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _strings_json(values: Sequence[str]) -> str:
    if isinstance(values, str) or any(not isinstance(value, str) for value in values):
        raise ValueError("expected a sequence of strings")
    return _json(tuple(values))


def _tweet_record(row: sqlite3.Row) -> TweetRecord:
    values = dict(row)
    values["published_at_utc"] = datetime.fromisoformat(values["published_at_utc"])
    values["processed_at"] = _parse_optional(values["processed_at"])
    values["media_paths"] = tuple(json.loads(values.pop("media_paths_json")))
    return TweetRecord(**values)


def _check_record(row: sqlite3.Row) -> DailyCheckRecord:
    values = dict(row)
    values["checked_at"] = _parse_optional(values["checked_at"])
    values["evidence"] = json.loads(values.pop("evidence_json"))
    return DailyCheckRecord(**values)


def _task_record(row: sqlite3.Row) -> PublishTaskRecord:
    values = dict(row)
    for name in ("created_at", "updated_at", "published_at"):
        values[name] = _parse_optional(values[name])
    values["expires_at"] = _require_aware(datetime.fromisoformat(values["expires_at"]))
    for name in ("tags", "image_paths", "sensitive_hits"):
        values[name] = tuple(json.loads(values.pop(name + "_json")))
    return PublishTaskRecord(**values)


def _require_task(conn: sqlite3.Connection, task_id: str) -> PublishTaskRecord:
    row = conn.execute("SELECT * FROM publish_tasks WHERE task_id = ?", (task_id,)).fetchone()
    if row is None:
        raise TaskNotFoundError("publish task not found")
    return _task_record(row)


class Ledger:
    """A file-backed ledger safe to use from multiple threads or instances.

    Every operation opens and closes its own connection. UTC fields use a fixed
    ISO-8601 representation; task expiry uses the configured timezone (Beijing
    by default). All supplied datetimes must be aware. Date/slot APIs use the
    configured timezone, including when the caller supplies a UTC clock.
    """

    def __init__(self, db_path: Path | str, timezone: str = "Asia/Shanghai") -> None:
        if str(db_path) == ":memory:":
            raise ValueError("Ledger requires a SQLite file for independent connections")
        self.db_path = Path(db_path)
        self.timezone = ZoneInfo(timezone)
        self.init_db()

    def init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect_db(self.db_path)) as conn:
            init_schema(conn)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(connect_db(self.db_path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.rollback()
                raise
            else:
                conn.commit()

    def is_tweet_seen(self, tweet_id: str) -> bool:
        with closing(connect_db(self.db_path)) as conn:
            return (
                conn.execute("SELECT 1 FROM tweets_seen WHERE tweet_id = ?", (tweet_id,)).fetchone()
                is not None
            )

    def filter_unseen_tweet_ids(self, tweet_ids: Sequence[str]) -> set[str]:
        unseen = set(tweet_ids)
        candidates = list(unseen)
        with closing(connect_db(self.db_path)) as conn:
            # Stay below even older SQLite builds' 999 bound-variable limit.
            for start in range(0, len(candidates), 900):
                batch = candidates[start : start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT tweet_id FROM tweets_seen WHERE tweet_id IN ({placeholders})", batch
                )
                unseen.difference_update(row["tweet_id"] for row in rows)
        return unseen

    def mark_tweets_seen(
        self, tweets: Sequence[TweetRecord], *, processed_at: datetime | None = None
    ) -> int:
        fallback = _now(processed_at)
        rows = [
            (
                tweet.tweet_id,
                tweet.author_handle,
                tweet.product,
                tweet.tweet_type,
                _utc_text(tweet.published_at_utc),
                tweet.content_raw,
                _strings_json(tweet.media_paths),
                tweet.in_reply_to_context,
                _utc_text(fallback if processed_at is not None else tweet.processed_at or fallback),
            )
            for tweet in tweets
        ]
        with self._transaction() as conn:
            cursor = conn.executemany(
                """INSERT OR IGNORE INTO tweets_seen (
                    tweet_id, author_handle, product, tweet_type, published_at_utc,
                    content_raw, media_paths_json, in_reply_to_context, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            return cursor.rowcount

    def get_seen_tweets(
        self, product: str, *, since_utc: datetime | None = None, limit: int = 50
    ) -> list[TweetRecord]:
        """Return newest first, including the cursor instant for safe overlap."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        query = "SELECT * FROM tweets_seen WHERE product = ?"
        params: list[Any] = [product]
        if since_utc is not None:
            query += " AND published_at_utc >= ?"
            params.append(_utc_text(since_utc))
        query += " ORDER BY published_at_utc DESC, tweet_id LIMIT ?"
        params.append(limit)
        with closing(connect_db(self.db_path)) as conn:
            return [_tweet_record(row) for row in conn.execute(query, params)]

    def get_last_successful_check_time(self, product: str) -> datetime | None:
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute(
                "SELECT MAX(checked_at) FROM daily_checks WHERE product = ? AND status = 'checked'",
                (product,),
            ).fetchone()
            return _parse_optional(row[0])

    def ensure_daily_slots(self, date_bj: str, products_slots: Mapping[str, Sequence[str]]) -> None:
        _date(date_bj)
        rows = []
        for product, slots in products_slots.items():
            for slot in slots:
                _slot(slot)
                rows.append((date_bj, product, slot))
        with self._transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO daily_checks(date, product, slot) VALUES (?, ?, ?)", rows
            )

    def _record_check(
        self,
        date_bj: str,
        product: str,
        slot: str,
        *,
        status: str,
        reset_result: str | None,
        confidence: float | None,
        evidence: Mapping[str, Any] | None,
        side_news_zh: str,
        checked_at: datetime | None,
        error_message: str,
    ) -> DailyCheckRecord:
        _date(date_bj)
        _slot(slot)
        timestamp = _utc_text(_now(checked_at))
        evidence_json = _json(dict(evidence) if evidence is not None else {})
        with self._transaction() as conn:
            conn.execute(
                """INSERT INTO daily_checks (
                    date, product, slot, status, reset_result, confidence,
                    evidence_json, side_news_zh, checked_at, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, product, slot) DO UPDATE SET
                    status = excluded.status, reset_result = excluded.reset_result,
                    confidence = excluded.confidence, evidence_json = excluded.evidence_json,
                    side_news_zh = excluded.side_news_zh, checked_at = excluded.checked_at,
                    error_message = excluded.error_message""",
                (
                    date_bj,
                    product,
                    slot,
                    status,
                    reset_result,
                    confidence,
                    evidence_json,
                    side_news_zh,
                    timestamp,
                    error_message,
                ),
            )
            row = conn.execute(
                "SELECT * FROM daily_checks WHERE date = ? AND product = ? AND slot = ?",
                (date_bj, product, slot),
            ).fetchone()
            return _check_record(row)

    def record_check_success(
        self,
        date_bj: str,
        product: str,
        slot: str,
        *,
        reset_result: str,
        confidence: float,
        evidence: Mapping[str, Any] | None = None,
        side_news_zh: str = "",
        checked_at: datetime | None = None,
    ) -> DailyCheckRecord:
        _choice(reset_result, get_args(ResetResult), "reset_result")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and between 0 and 1")
        return self._record_check(
            date_bj,
            product,
            slot,
            status="checked",
            reset_result=reset_result,
            confidence=confidence,
            evidence=evidence,
            side_news_zh=side_news_zh,
            checked_at=checked_at,
            error_message="",
        )

    def record_check_failure(
        self,
        date_bj: str,
        product: str,
        slot: str,
        *,
        error_message: str,
        checked_at: datetime | None = None,
    ) -> DailyCheckRecord:
        return self._record_check(
            date_bj,
            product,
            slot,
            status="failed",
            reset_result=None,
            confidence=None,
            evidence=None,
            side_news_zh="",
            checked_at=checked_at,
            error_message=error_message,
        )

    def get_daily_checks(self, date_bj: str, product: str | None = None) -> list[DailyCheckRecord]:
        _date(date_bj)
        query = "SELECT * FROM daily_checks WHERE date = ?"
        params = [date_bj]
        if product is not None:
            query += " AND product = ?"
            params.append(product)
        query += " ORDER BY slot, product"
        with closing(connect_db(self.db_path)) as conn:
            return [_check_record(row) for row in conn.execute(query, params)]

    def get_missed_slots(
        self,
        date_bj: str,
        now_bj: datetime,
        products_slots: Mapping[str, Sequence[str]],
        *,
        include_failed: bool = False,
    ) -> dict[str, list[str]]:
        """Return only products with due slots; absent rows count as not checked.

        Compare full datetimes in the configured timezone so past days are
        catchable and future days are never due. Slot records are not modified.
        """
        day = _date(date_bj)
        current = _require_aware(now_bj).astimezone(self.timezone)
        checks = {(row.product, row.slot): row.status for row in self.get_daily_checks(date_bj)}
        statuses = {"not_checked", "failed"} if include_failed else {"not_checked"}
        missed = {}
        for product, slots in products_slots.items():
            due = [
                slot
                for slot in sorted(set(slots))
                if datetime.combine(day, _slot(slot), self.timezone) <= current
                and checks.get((product, slot), "not_checked") in statuses
            ]
            if due:
                missed[product] = due
        return missed

    def record_reset_milestone(
        self,
        product: str,
        reset_date_bj: str,
        *,
        source_tweet_id: str = "",
        reset_status: str = "reset",
        notes: str = "",
        recorded_at: datetime | None = None,
    ) -> bool:
        _date(reset_date_bj)
        _choice(reset_status, get_args(ResetStatus), "reset_status")
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT OR IGNORE INTO reset_history (
                    product, reset_date, source_tweet_id, reset_status, notes, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    product,
                    reset_date_bj,
                    source_tweet_id,
                    reset_status,
                    notes,
                    _utc_text(_now(recorded_at)),
                ),
            )
            return cursor.rowcount == 1

    def get_last_reset_date(self, product: str, *, as_of_date_bj: str) -> str | None:
        _date(as_of_date_bj)
        with closing(connect_db(self.db_path)) as conn:
            return conn.execute(
                "SELECT MAX(reset_date) FROM reset_history WHERE product = ? AND reset_date <= ?",
                (product, as_of_date_bj),
            ).fetchone()[0]

    def days_since_last_reset(self, product: str, *, as_of_date_bj: str) -> int | None:
        last = self.get_last_reset_date(product, as_of_date_bj=as_of_date_bj)
        return None if last is None else (_date(as_of_date_bj) - _date(last)).days

    def create_publish_task(
        self,
        *,
        date_bj: str,
        product: str,
        task_type: str,
        title: str,
        content: str,
        tags: Sequence[str] = (),
        image_paths: Sequence[str] = (),
        evidence_summary: str = "",
        sensitive_hits: Sequence[str] = (),
        source_event_key: str = "",
        expires_at: datetime | None = None,
        task_id: str | None = None,
        now: datetime | None = None,
    ) -> PublishTaskRecord:
        day = _date(date_bj)
        _choice(task_type, get_args(TaskType), "task_type")
        timestamp = _utc_text(_now(now))
        expiry = (
            datetime.combine(day, time(23, 59, 59), self.timezone)
            if expires_at is None
            else _require_aware(expires_at).astimezone(self.timezone)
        )
        identifier = str(uuid4()) if task_id is None else task_id
        with self._transaction() as conn:
            conn.execute(
                """INSERT INTO publish_tasks (
                    task_id, date, product, task_type, source_event_key, title, content,
                    tags_json, image_paths_json, evidence_summary, sensitive_hits_json,
                    expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    identifier,
                    date_bj,
                    product,
                    task_type,
                    source_event_key,
                    title,
                    content,
                    _strings_json(tags),
                    _strings_json(image_paths),
                    evidence_summary,
                    _strings_json(sensitive_hits),
                    expiry.isoformat(),
                    timestamp,
                    timestamp,
                ),
            )
            return _require_task(conn, identifier)

    def get_publish_task(self, task_id: str) -> PublishTaskRecord | None:
        with closing(connect_db(self.db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM publish_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return None if row is None else _task_record(row)

    def list_publish_tasks(
        self,
        date_bj: str,
        *,
        product: str | None = None,
        task_type: TaskType | None = None,
    ) -> list[PublishTaskRecord]:
        """Return all matching tasks, including terminal states, oldest first."""
        _date(date_bj)
        if task_type is not None:
            _choice(task_type, get_args(TaskType), "task_type")
        query = "SELECT * FROM publish_tasks WHERE date = ?"
        params = [date_bj]
        if product is not None:
            query += " AND product = ?"
            params.append(product)
        if task_type is not None:
            query += " AND task_type = ?"
            params.append(task_type)
        query += " ORDER BY created_at ASC, task_id ASC"
        with closing(connect_db(self.db_path)) as conn:
            return [_task_record(row) for row in conn.execute(query, params)]

    def update_feishu_message_id(self, task_id: str, feishu_message_id: str) -> None:
        with self._transaction() as conn:
            cursor = conn.execute(
                "UPDATE publish_tasks SET feishu_message_id = ?, updated_at = ? WHERE task_id = ?",
                (feishu_message_id, _utc_text(_now(None)), task_id),
            )
            if cursor.rowcount == 0:
                raise TaskNotFoundError("publish task not found")

    def has_active_or_published_reset(self, date_bj: str, product: str) -> bool:
        _date(date_bj)
        with closing(connect_db(self.db_path)) as conn:
            return (
                conn.execute(
                    f"""SELECT 1 FROM publish_tasks WHERE date = ? AND product = ?
                    AND task_type = 'reset_alert' AND status IN {_ACTIVE_SQL} LIMIT 1""",
                    (date_bj, product),
                ).fetchone()
                is not None
            )

    def has_source_event_task(self, date_bj: str, source_event_key: str) -> bool:
        _date(date_bj)
        if not source_event_key:
            return False
        with closing(connect_db(self.db_path)) as conn:
            return (
                conn.execute(
                    f"""SELECT 1 FROM publish_tasks WHERE date = ? AND source_event_key = ?
                    AND status IN {_ACTIVE_SQL} LIMIT 1""",
                    (date_bj, source_event_key),
                ).fetchone()
                is not None
            )

    def has_any_daily_task(self, date_bj: str, *, include_skipped: bool = False) -> bool:
        """Whether the day has any active/completed task, optionally counting skips."""
        return self._count_daily_tasks(date_bj, include_skipped=include_skipped) > 0

    def _count_daily_tasks(self, date_bj: str, *, include_skipped: bool = False) -> int:
        _date(date_bj)
        statuses = _ACTIVE_STATUSES + (("skipped",) if include_skipped else ())
        placeholders = ",".join("?" for _ in statuses)
        with closing(connect_db(self.db_path)) as conn:
            return conn.execute(
                f"SELECT COUNT(*) FROM publish_tasks WHERE date = ? AND status IN ({placeholders})",
                (date_bj, *statuses),
            ).fetchone()[0]

    def count_daily_posts(self, date_bj: str) -> int:
        """Count reservations and successful publications/drafts for the day."""
        return self._count_daily_tasks(date_bj)

    def acquire_task_lock(
        self, task_id: str, action: TaskAction, *, now: datetime | None = None
    ) -> TaskLockResult:
        _choice(action, get_args(TaskAction), "action")
        with self._transaction() as conn:
            # Read the real clock after acquiring the write lock, not before a wait.
            current = _now(now)
            row = conn.execute(
                "SELECT * FROM publish_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return TaskLockResult(False, "not_found", None)
            task = _task_record(row)
            if task.status == "pending" and current > _as_utc(task.expires_at):
                conn.execute(
                    "UPDATE publish_tasks SET status = 'expired', updated_at = ? WHERE task_id = ?",
                    (_utc_text(current), task_id),
                )
                return TaskLockResult(False, "expired", _require_task(conn, task_id))
            if task.status != "pending":
                return TaskLockResult(False, f"already_{task.status}", task)
            status = {
                "publish": "publishing",
                "draft": "publishing",
                "skip": "skipped",
                "regenerate": "regenerating",
            }[action]
            conn.execute(
                """UPDATE publish_tasks SET status = ?, action_requested = ?, updated_at = ?
                    WHERE task_id = ?""",
                (status, action, _utc_text(current), task_id),
            )
            return TaskLockResult(True, "acquired", _require_task(conn, task_id))

    def complete_task(
        self,
        task_id: str,
        final_status: TaskCompletionStatus,
        *,
        result_note: str = "",
        now: datetime | None = None,
    ) -> PublishTaskRecord:
        _choice(final_status, get_args(TaskCompletionStatus), "final_status")
        with self._transaction() as conn:
            task = _require_task(conn, task_id)
            if task.status not in ("publishing", "regenerating"):
                raise InvalidTaskTransitionError("completion requires publishing or regenerating")
            if task.status == "regenerating" and final_status not in ("pending", "failed"):
                raise InvalidTaskTransitionError(
                    "regeneration can only complete as pending or failed"
                )
            timestamp = _utc_text(_now(now))
            published_at = timestamp if final_status in ("published", "drafted") else None
            conn.execute(
                """UPDATE publish_tasks SET status = ?, result_note = ?, updated_at = ?,
                    published_at = ?, action_requested = ? WHERE task_id = ?""",
                (
                    final_status,
                    result_note,
                    timestamp,
                    published_at,
                    "" if final_status == "pending" else task.action_requested,
                    task_id,
                ),
            )
            return _require_task(conn, task_id)

    def complete_regeneration(
        self,
        task_id: str,
        *,
        title: str,
        content: str,
        tags: Sequence[str],
        image_paths: Sequence[str],
        sensitive_hits: Sequence[str],
        evidence_summary: str | None = None,
        now: datetime | None = None,
    ) -> PublishTaskRecord:
        with self._transaction() as conn:
            task = _require_task(conn, task_id)
            if task.status != "regenerating":
                raise InvalidTaskTransitionError("content regeneration requires regenerating")
            conn.execute(
                """UPDATE publish_tasks SET title = ?, content = ?, tags_json = ?,
                    image_paths_json = ?, sensitive_hits_json = ?, evidence_summary = ?,
                    status = 'pending', action_requested = '', updated_at = ? WHERE task_id = ?""",
                (
                    title,
                    content,
                    _strings_json(tags),
                    _strings_json(image_paths),
                    _strings_json(sensitive_hits),
                    task.evidence_summary if evidence_summary is None else evidence_summary,
                    _utc_text(_now(now)),
                    task_id,
                ),
            )
            return _require_task(conn, task_id)

    def expire_overdue_tasks(self, *, now: datetime | None = None) -> int:
        with self._transaction() as conn:
            current = _now(now)
            # ISO strings with different offsets cannot be ordered lexically.
            # Parsing also preserves microseconds, unlike SQLite julianday().
            overdue = [
                (_utc_text(current), row["task_id"])
                for row in conn.execute(
                    "SELECT task_id, expires_at FROM publish_tasks WHERE status = 'pending'"
                )
                if _as_utc(datetime.fromisoformat(row["expires_at"])) < current
            ]
            return conn.executemany(
                "UPDATE publish_tasks SET status = 'expired', updated_at = ? WHERE task_id = ?",
                overdue,
            ).rowcount
