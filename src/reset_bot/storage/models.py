"""Typed snapshots returned by the state ledger."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, get_args

TweetType = Literal["post", "reply", "repost"]
CheckStatus = Literal["not_checked", "checked", "failed"]
ResetResult = Literal["reset", "partial", "not_reset", "uncertain"]
ResetStatus = Literal["reset", "partial"]
TaskType = Literal["reset_alert", "uncertain_alert", "daily_no_reset"]
TaskStatus = Literal[
    "pending", "publishing", "regenerating", "published", "drafted", "skipped", "expired", "failed"
]
TaskAction = Literal["publish", "draft", "skip", "regenerate"]
TaskCompletionStatus = Literal["published", "drafted", "failed", "pending"]


def _require_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value


def _as_utc(value: datetime) -> datetime:
    return _require_aware(value).astimezone(UTC)


@dataclass(frozen=True, slots=True)
class TweetRecord:
    tweet_id: str
    author_handle: str
    product: str
    tweet_type: TweetType
    published_at_utc: datetime
    content_raw: str
    media_paths: tuple[str, ...]
    in_reply_to_context: str = ""
    processed_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.tweet_type not in get_args(TweetType):
            raise ValueError("invalid tweet_type")
        object.__setattr__(self, "published_at_utc", _as_utc(self.published_at_utc))
        object.__setattr__(self, "media_paths", tuple(self.media_paths))
        if self.processed_at is not None:
            object.__setattr__(self, "processed_at", _as_utc(self.processed_at))


@dataclass(frozen=True, slots=True)
class DailyCheckRecord:
    id: int
    date: str
    product: str
    slot: str
    status: CheckStatus
    reset_result: ResetResult | None
    confidence: float | None
    evidence: dict[str, Any]
    side_news_zh: str
    checked_at: datetime | None
    error_message: str

    def __post_init__(self) -> None:
        if self.checked_at is not None:
            object.__setattr__(self, "checked_at", _as_utc(self.checked_at))


@dataclass(frozen=True, slots=True)
class PublishTaskRecord:
    task_id: str
    date: str
    product: str
    task_type: TaskType
    source_event_key: str
    title: str
    content: str
    tags: tuple[str, ...]
    image_paths: tuple[str, ...]
    evidence_summary: str
    sensitive_hits: tuple[str, ...]
    feishu_message_id: str
    status: TaskStatus
    action_requested: str
    expires_at: datetime
    created_at: datetime
    updated_at: datetime
    published_at: datetime | None
    result_note: str

    def __post_init__(self) -> None:
        _require_aware(self.expires_at)
        for field in ("created_at", "updated_at", "published_at"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _as_utc(value))
        for field in ("tags", "image_paths", "sensitive_hits"):
            object.__setattr__(self, field, tuple(getattr(self, field)))


@dataclass(frozen=True, slots=True)
class ResetMilestoneRecord:
    id: int
    product: str
    reset_date: str
    source_tweet_id: str
    reset_status: ResetStatus
    notes: str
    recorded_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "recorded_at", _as_utc(self.recorded_at))


@dataclass(frozen=True, slots=True)
class TaskLockResult:
    acquired: bool
    reason: str
    task: PublishTaskRecord | None
