"""Golden pipeline evaluation; offline scores validate fixtures, not model accuracy."""

from __future__ import annotations

import base64
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, field_validator

from reset_bot.config import AppConfig
from reset_bot.storage.models import ResetResult, TweetRecord, TweetType

from .analyzer import TweetAnalyzer
from .client import LLMClient
from .errors import LLMConfigError
from .schemas import RawLLMAnalysis, StrictModel

Category = Literal["reset_or_partial", "unrelated", "trap", "ambiguous"]


class ImageSpec(StrictModel):
    text: str = Field(min_length=1, max_length=60)
    format: Literal["PNG"] = "PNG"


class GoldenTweet(StrictModel):
    tweet_id: str
    author_handle: str
    product: str
    tweet_type: TweetType
    published_at_utc: datetime
    content_raw: str
    media_paths: list[str]
    in_reply_to_context: str = ""
    processed_at: datetime | None = None
    image_spec: ImageSpec | None = None

    @field_validator("published_at_utc", "processed_at")
    @classmethod
    def aware_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("timestamps must be timezone-aware")
        return value


class GoldenSample(StrictModel):
    id: str = Field(min_length=1)
    category: Category
    product: str
    expected_results: list[ResetResult] = Field(min_length=1)
    now_utc: datetime
    tweets: list[GoldenTweet] = Field(min_length=1)
    mock_llm_response: RawLLMAnalysis

    @field_validator("now_utc")
    @classmethod
    def aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("reference timestamp must be timezone-aware")
        return value


@dataclass(frozen=True)
class GoldenSampleResult:
    id: str
    category: Category
    expected_results: tuple[ResetResult, ...]
    actual_result: ResetResult | None
    passed: bool
    error: str = ""


@dataclass(frozen=True)
class GoldenEvalReport:
    total_samples: int
    passed_samples: int
    category_counts: dict[str, int]
    ac06_accuracy: float
    ac07_false_positives: int
    ac08_false_positives: int
    ac09_accuracy: float
    passed: bool
    samples: tuple[GoldenSampleResult, ...]
    live: bool
    multimodal_samples: int


def _load_dataset(path: Path) -> list[GoldenSample]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise TypeError("expected a sample list")
        samples = [GoldenSample.model_validate_json(json.dumps(item)) for item in data]
        if len({sample.id for sample in samples}) != len(samples):
            raise ValueError("duplicate sample identifiers")
        return samples
    except Exception:  # noqa: BLE001 -- dataset validation errors can echo paths or private data
        raise LLMConfigError("Cannot read a valid golden dataset") from None


def _render_screenshot(spec: ImageSpec, root: Path) -> Path:
    # Generated names cannot escape the media root or overwrite existing user files.
    path = root / ("m4-golden-" + uuid4().hex + ".png")
    with Image.new("RGB", (1000, 180), "#f7f7f7") as picture:
        draw = ImageDraw.Draw(picture)
        draw.text((24, 24), "Quota dashboard", fill="#444444", font=ImageFont.load_default(size=22))
        draw.text((24, 80), spec.text, fill="#172c44", font=ImageFont.load_default(size=26))
        with path.open("xb") as stream:
            picture.save(stream, format="PNG")
    return path


def _offline_transport(sample: GoldenSample, image_data: list[bytes]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        images = [
            part["image_url"]["url"]
            for message in payload["messages"]
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]
        # Verify the complete screenshot actually passed through SDK serialization.
        expected = [
            "data:image/png;base64," + base64.b64encode(data).decode("ascii") for data in image_data
        ]
        if not all(image in images for image in expected):
            return httpx.Response(400, json={"error": {"message": "Missing fixture image"}})
        return httpx.Response(
            200,
            json={
                "id": "golden-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": sample.mock_llm_response.model_dump_json(),
                        },
                    }
                ],
            },
        )

    return httpx.MockTransport(respond)


def evaluate_golden_dataset(
    dataset_path: str | Path,
    config: AppConfig,
    *,
    live: bool = False,
    analyzer: TweetAnalyzer | None = None,
    media_root: str | Path | None = None,
) -> GoldenEvalReport:
    """Run all cases through TweetAnalyzer, creating and cleaning only fixture images.

    Default fixture storage uses the OS temporary directory. An injected analyzer
    owns its client behavior and must use the same media root; it is never closed
    or mutated here. Live mode is opt-in and consumes the configured provider API.
    """
    samples = _load_dataset(Path(dataset_path))
    temporary: TemporaryDirectory | None = None
    try:
        if media_root is not None:
            root = Path(media_root).resolve()
        elif analyzer is not None:
            root = analyzer.config.resolve_path(analyzer.config.storage.media_dir)
        else:
            temporary = TemporaryDirectory(prefix="reset-m4-")
            root = Path(temporary.name).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if analyzer is not None and root != analyzer.config.resolve_path(
            analyzer.config.storage.media_dir
        ):
            raise LLMConfigError("Golden evaluator and analyzer must share a media directory")
        evaluation_config = config.model_copy(deep=True)
        evaluation_config.storage.media_dir = str(root)
        results: list[GoldenSampleResult] = []
        multimodal_samples = 0
        for sample in samples:
            created: list[Path] = []
            owned_client: LLMClient | None = None
            try:
                tweets: list[TweetRecord] = []
                for item in sample.tweets:
                    values = item.model_dump(exclude={"image_spec"})
                    if item.image_spec is not None:
                        screenshot = _render_screenshot(item.image_spec, root)
                        created.append(screenshot)
                        values["media_paths"] = [*values["media_paths"], screenshot.name]
                    tweets.append(TweetRecord(**values))
                if created:
                    multimodal_samples += 1
                current = analyzer
                if current is None:
                    transport = (
                        None
                        if live
                        else _offline_transport(sample, [path.read_bytes() for path in created])
                    )
                    owned_client = (
                        LLMClient(evaluation_config)
                        if live
                        else LLMClient(
                            evaluation_config, transport=transport, sleep_fn=lambda _: None
                        )
                    )
                    current = TweetAnalyzer(evaluation_config, owned_client)
                output = current.analyze_tweets(sample.product, tweets, now_utc=sample.now_utc)
                results.append(
                    GoldenSampleResult(
                        id=sample.id,
                        category=sample.category,
                        expected_results=tuple(sample.expected_results),
                        actual_result=output.result,
                        passed=output.result in sample.expected_results,
                    )
                )
            except Exception:  # noqa: BLE001 -- report each failed case without provider details
                results.append(
                    GoldenSampleResult(
                        id=sample.id,
                        category=sample.category,
                        expected_results=tuple(sample.expected_results),
                        actual_result=None,
                        passed=False,
                        error="Sample analysis failed",
                    )
                )
            finally:
                try:
                    if owned_client is not None:
                        owned_client.close()
                finally:
                    for path in created:
                        path.unlink(missing_ok=True)
        counts = Counter(item.category for item in results)

        def accuracy(category: str) -> float:
            matches = [item.passed for item in results if item.category == category]
            return sum(matches) / len(matches) if matches else 0.0

        def false_positives(category: str) -> int:
            return sum(
                item.actual_result in ("reset", "partial")
                for item in results
                if item.category == category
            )

        coverage = all(
            counts[category] >= minimum
            for category, minimum in (
                ("reset_or_partial", 5),
                ("unrelated", 5),
                ("trap", 4),
                ("ambiguous", 2),
            )
        )
        return GoldenEvalReport(
            total_samples=len(results),
            passed_samples=sum(item.passed for item in results),
            category_counts=dict(counts),
            ac06_accuracy=accuracy("reset_or_partial"),
            ac07_false_positives=false_positives("unrelated"),
            ac08_false_positives=false_positives("trap"),
            ac09_accuracy=accuracy("ambiguous"),
            passed=coverage and all(item.passed for item in results),
            samples=tuple(results),
            live=live,
            multimodal_samples=multimodal_samples,
        )
    except Exception:  # noqa: BLE001 -- sanitize all evaluator filesystem and provider errors
        raise LLMConfigError("Cannot run the golden evaluation") from None
    finally:
        if temporary is not None:
            try:
                temporary.cleanup()
            except Exception:  # noqa: BLE001 -- temporary directory errors contain local paths
                raise LLMConfigError("Cannot clean up golden evaluation media") from None
