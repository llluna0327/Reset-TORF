"""Evidence-first wire contracts and validated public pipeline outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from reset_bot.storage.models import ResetResult


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, strict=True, hide_input_in_errors=True
    )


class EvidenceItem(StrictModel):
    tweet_id: str
    author_handle: str
    quote: str
    screenshot_text: str = ""
    published_at_bj: str
    relevance: Literal["direct_reset", "partial_reset", "ambiguous", "side_news", "unrelated"]


class RawLLMAnalysis(StrictModel):
    # Keep evidence before the conclusion, both in the prompt schema and serialization.
    evidence: list[EvidenceItem]
    result: ResetResult
    confidence: float = Field(ge=0.0, le=1.0)
    event_time_bj: str
    source_tweet_ids: list[str]
    summary_zh: str
    translation_zh: str
    side_news_zh: str
    reasoning_zh: str


class AnalysisOutput(RawLLMAnalysis):
    raw_result: ResetResult
    downgraded_to_uncertain: bool
    event_time_label_bj: str


class RawLLMCopy(StrictModel):
    title: str
    body: str
    tags: list[str]


class CopyDraft(StrictModel):
    title: str = Field(min_length=1, max_length=20)
    body: str = Field(min_length=1, max_length=600)
    tags: tuple[str, ...] = Field(min_length=5, max_length=8)
    evidence_summary: str
    sensitive_hits: tuple[str, ...]
    blocked_for_publish: bool
    tone_style: str
    used_fallback: bool

    @field_validator("tags")
    @classmethod
    def normalized_tags(cls, tags: tuple[str, ...]) -> tuple[str, ...]:
        if any(not tag or tag.startswith("#") or any(c.isspace() for c in tag) for tag in tags):
            raise ValueError("tags must be nonempty and normalized")
        if len({tag.casefold() for tag in tags}) != len(tags):
            raise ValueError("tags must be unique")
        return tags
