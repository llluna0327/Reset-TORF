from __future__ import annotations

import base64
import io
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError

from reset_bot.analyzers import (
    TONE_STYLES,
    AnalysisOutput,
    CopyContext,
    CopyDraft,
    Copywriter,
    LLMCallError,
    LLMClient,
    LLMConfigError,
    LLMOutputParseError,
    RawLLMAnalysis,
    RawLLMCopy,
    SensitiveWordsError,
    TweetAnalyzer,
    find_sensitive_words,
    format_beijing_time,
    has_forbidden_links,
    load_sensitive_words,
    strip_urls_and_platform_terms,
)
from reset_bot.analyzers.client import MAX_IMAGE_BYTES, extract_json_object, strict_json_schema
from reset_bot.analyzers.golden_eval import GoldenSample, evaluate_golden_dataset
from reset_bot.config import AppConfig
from reset_bot.storage.models import TweetRecord

DATASET = Path(__file__).with_name("golden_dataset.json")
NOW = datetime(2026, 12, 1, 2, tzinfo=UTC)


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def reject(*args, **kwargs):
        raise RuntimeError("Network access is forbidden in M4 tests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject)


@pytest.fixture
def config(tmp_path):
    config = AppConfig()
    config._base_dir = tmp_path
    config.storage.media_dir = "media"
    config.content.sensitive_words_file = "sensitive.txt"
    (tmp_path / "sensitive.txt").write_text(
        "# review vocabulary\n加微信\nVX\n", encoding="utf-8-sig"
    )
    (tmp_path / "media").mkdir()
    return config


def tweet(**changes):
    values = {
        "tweet_id": "101",
        "author_handle": "fixture_author",
        "product": "codex",
        "tweet_type": "post",
        "published_at_utc": datetime(2026, 12, 1, 0, 15, tzinfo=UTC),
        "content_raw": "Codex weekly limits have been reset for all users.",
        "media_paths": (),
    }
    values.update(changes)
    return TweetRecord(**values)


def analysis_payload(**changes):
    values = {
        "evidence": [
            {
                "tweet_id": "101",
                "author_handle": "fixture_author",
                "quote": "Weekly limits have been reset.",
                "screenshot_text": "",
                "published_at_bj": "2099-01-01 00:00",
                "relevance": "direct_reset",
            }
        ],
        "result": "reset",
        "confidence": 0.98,
        "event_time_bj": "2099-01-01 00:00",
        "source_tweet_ids": ["101"],
        "summary_zh": "Codex 每周额度已重置。",
        "translation_zh": "已为所有用户重置每周额度。",
        "side_news_zh": "终端重连问题已修复。",
        "reasoning_zh": "作者明确确认已完成重置。",
    }
    values.update(changes)
    return values


def completion(payload):
    return httpx.Response(
        200,
        json={
            "id": "offline-fixture",
            "object": "chat.completion",
            "created": 0,
            "model": "fixture-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": payload if isinstance(payload, str) else json.dumps(payload),
                    },
                }
            ],
        },
    )


def mock_client(config, payload, requests=None):
    def respond(request):
        if requests is not None:
            requests.append(json.loads(request.content))
        return completion(payload)

    return LLMClient(config, transport=httpx.MockTransport(respond), sleep_fn=lambda _: None)


def analyzed(config, payload=None, tweets=None):
    with mock_client(config, payload if payload is not None else analysis_payload()) as client:
        return TweetAnalyzer(config, client).analyze_tweets(
            "codex", [tweet()] if tweets is None else tweets, now_utc=NOW
        )


def context(config, **changes):
    values = {
        "task_type": "reset_alert",
        "date_bj": "2026-12-01",
        "product_key": "codex",
        "product_display_name": "Codex (GPT)",
        "analysis": analyzed(config),
        "days_since_last_reset": {"codex": 3, "antigravity": None},
        "other_product_status": "Antigravity 今日尚未发现重置。",
        "slot_summary": {"codex": {"08:00": "已确认重置"}},
        "side_news_by_product": {"antigravity": "编辑器补全体验已优化。"},
    }
    values.update(changes)
    return CopyContext(**values)


def assert_sanitized(error, *private_values):
    assert error.__cause__ is None
    assert error.__suppress_context__
    for value in private_values:
        assert value not in str(error)
        assert value not in repr(error)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/a",
        "HTTPS://example.invalid/a?q=1",
        "www.example.invalid/a",
        "x.com/user/status/1",
        "TWITTER.COM/user/status/1",
        "t.Co/short",
        "pic.twitter.com/abc",
        "pic.X.com/abc",
        "pbs.twimg.com/media/abc.png",
        "https://example.invalid/file?q=1&b=2",
    ],
)
def test_strip_every_link(url):
    result = strip_urls_and_platform_terms(f"开始 ({url})\n\n下一行（{url}）结束")
    assert result == "开始\n\n下一行结束"
    assert not has_forbidden_links(result)


def test_platform_terms_preserve_products_and_line_breaks():
    text = (
        "X (Twitter) X/Twitter Twitter 推特 on X 在X上\nCodex Antigravity 2x extra next 已过 X 天"
    )
    result = strip_urls_and_platform_terms(text)
    assert result.count("海外社交平台") == 6
    assert result.splitlines()[1] == "Codex Antigravity 2x extra next 已过 X 天"
    assert strip_urls_and_platform_terms("a \t b\r\n\r\nc") == "a b\n\nc"
    assert strip_urls_and_platform_terms(result) == result


def test_parenthesized_url_path_and_multiline_empty_wrapper():
    assert (
        strip_urls_and_platform_terms("before (https://example.invalid/wiki/Item_(part)) after")
        == "before after"
    )
    assert (
        strip_urls_and_platform_terms("first\n(\nhttps://x.com/a\n)\nlast") == "first\n\n\n\nlast"
    )
    assert strip_urls_and_platform_terms("X\n(Twitter)").count("\n") == 1


@pytest.mark.parametrize("text", ["HTTPS://", "http://", "X.COM", "TWITTER.COM", "T.CO"])
def test_independent_forbidden_check(text):
    assert has_forbidden_links(text)


def test_sensitive_loader_and_matching(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("# comment\n\n加微信\n VX \nvx\n加微信\n加V\nVIP群\n", encoding="utf-8-sig")
    assert load_sensitive_words(path) == ("加微信", "VX", "加V", "VIP群")
    assert find_sensitive_words("avx extra", ("VX", "V")) == ()
    assert find_sensitive_words("加VX vx123 VIP群 加微信", load_sensitive_words(path)) == (
        "加微信",
        "VX",
        "加V",
        "VIP群",
    )
    assert find_sensitive_words("vip群 vx", ("VIP群", "VX", "vx", "")) == ("VIP群", "VX")


@pytest.mark.parametrize("kind", ["missing", "decode", "directory"])
def test_sensitive_loader_sanitizes_errors(tmp_path, kind):
    path = tmp_path / "private-word-list"
    if kind == "decode":
        path.write_bytes(b"\xff\xff")
    elif kind == "directory":
        path.mkdir()
    with pytest.raises(SensitiveWordsError) as error:
        load_sensitive_words(path)
    assert_sanitized(error.value, str(path))


@pytest.mark.parametrize(
    "change",
    [
        {"confidence": float("nan")},
        {"confidence": float("inf")},
        {"confidence": 1.1},
        {"confidence": "0.8"},
        {"extra": "forbidden"},
        {"result": "yes"},
        {"evidence": {}},
    ],
)
def test_strict_analysis_schema(change):
    with pytest.raises(ValidationError):
        RawLLMAnalysis.model_validate(analysis_payload(**change))


def test_schema_order_and_nested_strict_mode():
    schema = strict_json_schema(RawLLMAnalysis)
    assert list(schema["properties"]) == [
        "evidence",
        "result",
        "confidence",
        "event_time_bj",
        "source_tweet_ids",
        "summary_zh",
        "translation_zh",
        "side_news_zh",
        "reasoning_zh",
    ]
    for node in (schema, schema["$defs"]["EvidenceItem"]):
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])
    assert "screenshot_text" in schema["$defs"]["EvidenceItem"]["required"]
    assert "default" not in schema["$defs"]["EvidenceItem"]["properties"]["screenshot_text"]


@pytest.mark.parametrize("use_proxy,configured", [(True, True), (False, True), (True, False)])
def test_proxy_split_and_environment_isolation(config, monkeypatch, use_proxy, configured):
    proxy = "http://fixture:fixture-pass@proxy.invalid:8080" if configured else ""
    config.proxy.x_proxy = proxy
    config.llm.use_proxy = use_proxy
    monkeypatch.setenv("HTTPS_PROXY", "http://environment.invalid:8080")
    monkeypatch.setenv("ALL_PROXY", "http://environment.invalid:8080")
    original = httpx.Client
    seen = []

    class RecordingClient(original):
        def __init__(self, **kwargs):
            seen.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "Client", RecordingClient)
    with mock_client(config, analysis_payload()) as client:
        assert (
            client.request(RawLLMAnalysis, [{"role": "user", "content": "JSON"}]).result == "reset"
        )
    assert seen[0]["proxy"] == (proxy if use_proxy and proxy else None)
    assert seen[0]["trust_env"] is False
    assert seen[0]["timeout"] == config.llm.timeout_sec


def test_live_key_required_but_transport_override_allowed(config):
    with LLMClient(config) as client, pytest.raises(LLMConfigError) as error:
        client.request(RawLLMCopy, [])
    assert_sanitized(error.value, config.llm.base_url)
    with mock_client(config, {"title": "标题", "body": "正文", "tags": []}) as client:
        assert client.request(RawLLMCopy, []).title == "标题"


def test_custom_factory_and_initialization_error_are_sanitized(config, tmp_path):
    from openai import OpenAI

    captured = []

    def factory(**kwargs):
        captured.append(kwargs)
        return OpenAI(**kwargs)

    transport = httpx.MockTransport(lambda _: completion({"title": "ok", "body": "ok", "tags": []}))
    with LLMClient(config, transport=transport, client_factory=factory) as client:
        client.request(RawLLMCopy, [])
    assert captured[0]["max_retries"] == 0
    assert captured[0]["api_key"] == "offline-fixture-key"
    private = "fixture-key-value"
    config.secrets.llm_api_key = SecretStr(private)

    def bad_factory(**kwargs):
        raise RuntimeError(private + str(tmp_path))

    with (
        LLMClient(config, client_factory=bad_factory) as client,
        pytest.raises(LLMConfigError) as error,
    ):
        client.request(RawLLMCopy, [])
    assert_sanitized(error.value, private, str(tmp_path))


@pytest.mark.parametrize(
    "image_format,mime",
    [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("GIF", "image/gif"),
        ("WEBP", "image/webp"),
    ],
)
def test_image_loader_uses_magic_and_real_image(config, image_format, mime):
    path = config.resolve_path(config.storage.media_dir) / "image.untrusted-extension"
    Image.new("RGB", (16, 16), "white").save(path, format=image_format)
    with LLMClient(config) as client:
        for value in (path.name, path):
            url = client.image_part(value)["image_url"]["url"]
            assert url.startswith(f"data:{mime};base64,")
            assert base64.b64decode(url.split(",", 1)[1]) == path.read_bytes()


@pytest.mark.parametrize(
    "kind", ["traversal", "absolute", "large", "text", "forged", "missing", "directory"]
)
def test_image_loader_rejects_unsafe_files(config, kind, tmp_path):
    path = config.resolve_path(config.storage.media_dir) / "invalid.png"
    if kind in ("traversal", "absolute"):
        path = tmp_path / "outside.png"
        Image.new("RGB", (2, 2)).save(path)
        supplied = "../outside.png" if kind == "traversal" else str(path)
    else:
        supplied = str(path)
        if kind == "large":
            with path.open("wb") as stream:
                stream.truncate(MAX_IMAGE_BYTES + 1)
        elif kind == "text":
            path.write_text("not an image", encoding="utf-8")
        elif kind == "forged":
            path.write_bytes(b"\x89PNG\r\n\x1a\nnot a real image")
        elif kind == "directory":
            path.mkdir()
    with LLMClient(config) as client, pytest.raises(LLMCallError) as error:
        client.image_part(supplied)
    assert_sanitized(error.value, supplied, str(path))


def test_symlink_escape_is_rejected(config, tmp_path):
    outside = tmp_path / "outside.png"
    Image.new("RGB", (2, 2)).save(outside)
    link = config.resolve_path(config.storage.media_dir) / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is unavailable on this host")
    with LLMClient(config) as client, pytest.raises(LLMCallError):
        client.image_part(link.name)


def test_three_tier_fallback_uses_real_openai_serialization(config):
    calls, sleeps = [], []
    payload = {"title": "标题", "body": 'text with {braces} and "quotes"', "tags": []}

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) <= 2:
            return httpx.Response(
                400 if len(calls) == 1 else 422,
                json={
                    "error": {
                        "message": "response_format unsupported",
                        "type": "invalid_request_error",
                    }
                },
            )
        return completion("```json\n" + json.dumps(payload) + "\n```")

    with LLMClient(
        config, transport=httpx.MockTransport(respond), sleep_fn=sleeps.append
    ) as client:
        result = client.request(RawLLMCopy, [{"role": "user", "content": "Return JSON"}])
    assert result.body == payload["body"]
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[2]
    assert sleeps == []


def test_extract_first_balanced_object():
    payload = {"nested": {"x": 'quote " and } and \\'}, "items": [{"ok": True}]}
    encoded = json.dumps(payload)
    assert (
        json.loads(extract_json_object("preface " + encoded + ' trailing {"ignored": 1}'))
        == payload
    )
    with pytest.raises(LLMOutputParseError):
        extract_json_object('{"unfinished": {')


@pytest.mark.parametrize("first_failure", ["parse", "rate_limit", "server", "transport", "empty"])
def test_transient_and_parse_retry(config, first_failure):
    calls, sleeps = [], []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            if first_failure == "parse":
                return completion({"title": 42, "body": "x", "tags": []})
            if first_failure in ("rate_limit", "server"):
                return httpx.Response(
                    429 if first_failure == "rate_limit" else 503,
                    json={"error": {"message": "retry"}},
                )
            if first_failure == "transport":
                raise httpx.ConnectError("fixture transport failure", request=request)
            return httpx.Response(200, json={"choices": []})
        return completion({"title": "标题", "body": "正文", "tags": []})

    with LLMClient(
        config, transport=httpx.MockTransport(respond), sleep_fn=sleeps.append
    ) as client:
        assert client.request(RawLLMCopy, []).title == "标题"
    assert len(calls) == 2 and sleeps == [1]
    assert all(call["response_format"]["type"] == "json_schema" for call in calls)


@pytest.mark.parametrize(
    "failure,expected_calls,exception",
    [
        (401, 1, LLMCallError),
        (400, 3, LLMCallError),
        (500, 3, LLMCallError),
        (429, 3, LLMCallError),
        ("parse", 3, LLMOutputParseError),
        ("transport", 3, LLMCallError),
    ],
)
def test_retry_budget_and_error_sanitization(config, tmp_path, failure, expected_calls, exception):
    private = "fixture-api-secret"
    proxy_password = "fixture-proxy-password"
    config.secrets.llm_api_key = SecretStr(private)
    config.proxy.x_proxy = f"http://fixture:{proxy_password}@proxy.invalid:8080"
    content = private + proxy_password + str(tmp_path)
    calls = []

    def respond(request):
        calls.append(request)
        if failure == "parse":
            return completion({"title": content})
        if failure == "transport":
            raise httpx.ReadTimeout(content, request=request)
        return httpx.Response(failure, json={"error": {"message": content}})

    with (
        LLMClient(
            config, transport=httpx.MockTransport(respond), sleep_fn=lambda _: None
        ) as client,
        pytest.raises(exception) as error,
    ):
        client.request(RawLLMCopy, [])
    assert len(calls) == expected_calls
    assert_sanitized(error.value, private, proxy_password, str(tmp_path))


def test_zero_retry_budget_does_not_fallback(config):
    config.llm.max_retries = 0
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "unsupported"}})

    with (
        LLMClient(config, transport=httpx.MockTransport(respond)) as client,
        pytest.raises(LLMCallError),
    ):
        client.request(RawLLMCopy, [])
    assert len(calls) == 1


def test_empty_short_circuit_and_product_validation(config):
    with TweetAnalyzer(config) as analyzer:
        result = analyzer.analyze_tweets("codex", [])
        assert result.result == "not_reset" and result.confidence == 1.0
        assert result.evidence == [] and not result.downgraded_to_uncertain
        assert result.event_time_bj == result.event_time_label_bj == ""
        with pytest.raises(LLMConfigError):
            analyzer.analyze_tweets("unknown", [])


@pytest.mark.parametrize(
    "stamp,exact,label",
    [
        ("2026-12-01T00:01:00+00:00", "2026-12-01 08:01", "今日 08:01"),
        ("2026-11-30T16:00:00+00:00", "2026-12-01 00:00", "今日 00:00"),
        ("2026-11-30T10:00:00+00:00", "2026-11-30 18:00", "昨晚 18:00"),
        ("2026-11-30T09:59:00+00:00", "2026-11-30 17:59", "昨日 17:59"),
        ("2026-11-29T15:00:00+00:00", "2026-11-29 23:00", "11月29日 23:00"),
    ],
)
def test_beijing_time(stamp, exact, label):
    assert format_beijing_time(datetime.fromisoformat(stamp), NOW) == (exact, label)


def test_naive_time_and_invalid_timezone_sanitized():
    with pytest.raises(LLMConfigError):
        format_beijing_time(datetime(2026, 12, 1), NOW)
    with pytest.raises(LLMConfigError) as error:
        format_beijing_time(NOW, NOW, "invalid-zone-fixture")
    assert_sanitized(error.value, "invalid-zone-fixture")


def test_evidence_first_prompt_and_multimodal_request(config):
    path = config.resolve_path(config.storage.media_dir) / "screen.png"
    Image.new("RGB", (120, 80), "white").save(path)
    requests = []
    record = tweet(
        tweet_type="reply", in_reply_to_context="Are limits reset?", media_paths=(path.name,)
    )
    with mock_client(config, analysis_payload(), requests) as client:
        TweetAnalyzer(config, client).analyze_tweets("codex", [record], now_utc=NOW)
    request = requests[0]
    system = request["messages"][0]["content"]
    for token in (
        "Evidence-First",
        "Codex (GPT)",
        "Antigravity (Gemini)",
        "last week",
        "OCR",
        "No reset today",
        "in_reply_to_context",
    ):
        assert token in system
    parts = request["messages"][1]["content"]
    text = "\n".join(part["text"] for part in parts if part["type"] == "text")
    for token in (
        record.tweet_id,
        record.author_handle,
        '"tweet_type": "reply"',
        "2026-12-01 08:15",
        "BEGIN_TWEET",
        "in_reply_to_context",
        "content_raw",
        "END_TWEET",
    ):
        assert token in text
    assert str(path) not in text
    image = next(part for part in parts if part["type"] == "image_url")
    assert base64.b64decode(image["image_url"]["url"].split(",", 1)[1]) == path.read_bytes()


@pytest.mark.parametrize("raw_result", ["reset", "partial", "not_reset", "uncertain"])
def test_confidence_hard_downgrade(config, raw_result):
    result = analyzed(config, analysis_payload(result=raw_result, confidence=0.749))
    assert result.result == "uncertain" and result.raw_result == raw_result
    assert result.downgraded_to_uncertain == (raw_result != "uncertain")
    assert analyzed(config, analysis_payload(confidence=0.75)).result == "reset"


@pytest.mark.parametrize(
    "mode",
    ["missing_ids", "empty_ids", "no_evidence", "empty_quote", "wrong_evidence", "link_only"],
)
def test_anti_hallucination_guard(config, mode):
    raw = analysis_payload()
    if mode == "missing_ids":
        raw["source_tweet_ids"] = ["invented"]
    elif mode == "empty_ids":
        raw["source_tweet_ids"] = []
    elif mode == "no_evidence":
        raw["evidence"] = []
    elif mode == "wrong_evidence":
        raw["evidence"][0]["tweet_id"] = "invented"
    else:
        raw["evidence"][0]["quote"] = "https://x.com/fiction" if mode == "link_only" else " "
    result = analyzed(config, raw)
    assert result.result == "uncertain" and result.raw_result == "reset"
    assert result.downgraded_to_uncertain and result.confidence <= 0.7


def test_screenshot_evidence_suffices_and_threshold_zero(config):
    raw = analysis_payload()
    raw["evidence"][0].update(quote="", screenshot_text="Weekly quota reset: 100% remaining")
    assert analyzed(config, raw).result == "reset"
    config.llm.confidence_threshold = 0
    result = analyzed(config, analysis_payload(result="partial", evidence=[]))
    assert result.result == "uncertain" and result.confidence == 0


def test_ground_timestamp_from_latest_valid_source_and_clean_text(config):
    raw = analysis_payload(source_tweet_ids=["101", "invented", "102", "101"])
    for name in ("summary_zh", "translation_zh", "side_news_zh", "reasoning_zh"):
        raw[name] = "Twitter 更新 https://x.com/status/1"
    raw["evidence"][0].update(quote="on X 更新 t.co/link", screenshot_text="推特 pic.x.com/img")
    records = [
        tweet(),
        tweet(tweet_id="102", published_at_utc=datetime(2026, 12, 1, 1, tzinfo=UTC)),
        tweet(tweet_id="103", published_at_utc=NOW),
    ]
    result = analyzed(config, raw, records)
    assert result.source_tweet_ids == ["101", "102"]
    assert result.event_time_bj == "2026-12-01 09:00" and result.event_time_label_bj == "今日 09:00"
    assert result.evidence[0].published_at_bj == "2026-12-01 08:15"
    assert not has_forbidden_links(result.model_dump_json())
    assert result.summary_zh == "海外社交平台 更新"


@pytest.mark.parametrize("task_type", ["reset_alert", "uncertain_alert", "daily_no_reset"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fallback_all_tasks_and_ac11(config, task_type, seed):
    value = context(
        config,
        task_type=task_type,
        variation_seed=seed,
        other_product_status="Antigravity 今日尚未重置，在X上见 https://x.com/status/1",
    )
    with Copywriter(config) as writer:
        draft = writer.generate_copy(value, use_llm=False)
    assert draft.used_fallback and 1 <= len(draft.title) <= 20
    assert 300 <= len(draft.body) <= 600
    assert 5 <= len(draft.tags) <= 8 and len(draft.tags) == len(set(draft.tags))
    assert all(not tag.startswith("#") and not any(c.isspace() for c in tag) for tag in draft.tags)
    assert "已过 3 天" in draft.body and "暂无可靠记录" in draft.body
    assert "终端重连问题已修复" in draft.body and "编辑器补全体验已优化" in draft.body
    assert "08:00" in draft.body and "2026-12-01 08:15" in draft.body
    if task_type == "reset_alert":
        assert strip_urls_and_platform_terms(value.other_product_status) in draft.body
    assert not has_forbidden_links(draft.model_dump_json())
    assert not draft.blocked_for_publish


def test_deterministic_tone_variation_and_empty_analysis(config):
    value = context(config, analysis=None, days_since_last_reset={})
    with Copywriter(config) as writer:
        drafts = [
            writer.generate_copy(replace(value, variation_seed=seed), use_llm=False)
            for seed in range(3)
        ]
        repeat = writer.generate_copy(value, use_llm=False)
        next_day = writer.generate_copy(replace(value, date_bj="2026-12-02"), use_llm=False)
    assert {draft.tone_style for draft in drafts} == set(TONE_STYLES)
    assert len({draft.title for draft in drafts}) == len({draft.body for draft in drafts}) == 3
    assert repeat == drafts[0] and next_day.tone_style != repeat.tone_style
    assert all(300 <= len(draft.body) <= 600 for draft in drafts)


def test_llm_copy_cleanup_preserves_other_product_and_prompt_context(config):
    raw = {
        "title": "Twitter 上的 Codex 额度更新提醒这个标题确实有点长 https://x.com/a",
        "body": "结论：额度已经重置。详情在X上 https://twitter.com/a\n使用体验见 www.example.invalid",
        "tags": ["# Codex", "##AI 工具", "#Codex", "#https://x.com/link", "#推特", "#2x", "#extra"],
    }
    calls = []
    value = context(config)
    with mock_client(config, raw, calls) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert not draft.used_fallback and 1 <= len(draft.title) <= 20
    assert value.other_product_status in draft.body
    assert "Codex" in draft.tags and "2x" in draft.tags and "extra" in draft.tags
    assert not has_forbidden_links(draft.model_dump_json())
    assert len(draft.tags) == len(set(draft.tags)) and 5 <= len(draft.tags) <= 8
    prompt = calls[0]["messages"][0]["content"]
    for token in (
        "300–600",
        "1–20",
        "5–8",
        "days_since_last_reset",
        "side_news_zh",
        "other_product_status",
    ):
        assert token in prompt
    payload = json.loads(calls[0]["messages"][1]["content"])
    assert payload["days_since_last_reset"]["codex"] == 3
    assert payload["analysis"]["event_time_bj"] == "2026-12-01 08:15"


@pytest.mark.parametrize("payload", ["not json", {"title": 22}, {"body": "missing fields"}])
def test_copywriter_parse_failure_falls_back(config, payload):
    value = context(config)
    with mock_client(config, payload) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert draft.used_fallback and 300 <= len(draft.body) <= 600


def test_copywriter_call_failure_and_missing_key_fall_back(config):
    value = context(config)
    transport = httpx.MockTransport(
        lambda _: httpx.Response(503, json={"error": {"message": "down"}})
    )
    with LLMClient(config, transport=transport, sleep_fn=lambda _: None) as client:
        assert Copywriter(config, client).generate_copy(value).used_fallback
    with Copywriter(config) as writer:
        assert writer.generate_copy(value).used_fallback


@pytest.mark.parametrize("field", ["title", "body", "tags", "evidence_summary"])
@pytest.mark.parametrize("block", [True, False])
def test_sensitive_scan_covers_all_output_fields(config, field, block):
    config.content.block_publish_on_sensitive_hit = block
    raw = {"title": "额度记录", "body": "配额观察", "tags": ["AI工具"]}
    value = context(config)
    if field == "tags":
        raw["tags"] = ["#加微信"]
    elif field == "evidence_summary":
        value = replace(value, analysis=value.analysis.model_copy(update={"summary_zh": "加微信"}))
    else:
        raw[field] = "加微信 VX123"
    with mock_client(config, raw) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert "加微信" in draft.sensitive_hits
    assert draft.blocked_for_publish is block


def test_missing_sensitive_file_fails_closed_and_sanitized(config):
    config.content.sensitive_words_file = "missing-private-words.txt"
    value = context(config)
    with Copywriter(config) as writer, pytest.raises(SensitiveWordsError) as error:
        writer.generate_copy(value, use_llm=False)
    assert_sanitized(error.value, config.content.sensitive_words_file, str(config.base_dir))


def test_long_fallback_and_link_only_title_remain_valid(config):
    value = context(config)
    value = replace(
        value, analysis=value.analysis.model_copy(update={"summary_zh": "这是很长的消息。" * 200})
    )
    with Copywriter(config) as writer:
        draft = writer.generate_copy(value, use_llm=False)
    assert 300 <= len(draft.body) <= 600
    assert value.other_product_status in draft.body
    with mock_client(config, {"title": "https://x.com/a", "body": "正文", "tags": []}) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert draft.title and len(draft.tags) >= 5


def test_copydraft_rejects_non_normalized_tags(config):
    with Copywriter(config) as writer:
        draft = writer.generate_copy(context(config), use_llm=False)
    with pytest.raises(ValidationError):
        CopyDraft.model_validate({**draft.model_dump(), "tags": ("#tag",) * 5})


def test_golden_dataset_schema_and_coverage():
    raw = json.loads(DATASET.read_text(encoding="utf-8"))
    samples = [GoldenSample.model_validate_json(json.dumps(item)) for item in raw]
    assert len(samples) == len({item.id for item in samples}) == 16
    assert Counter(item.category for item in samples) == {
        "reset_or_partial": 5,
        "unrelated": 5,
        "trap": 4,
        "ambiguous": 2,
    }
    screenshot = next(item for item in samples if item.id == "screenshot_reset")
    assert screenshot.tweets[0].image_spec.text == "Weekly quota reset: 100% remaining"
    wink = next(item for item in samples if item.id == "ambiguous_wink_reply")
    assert wink.mock_llm_response.result == "reset" and wink.mock_llm_response.confidence < 0.75
    assert wink.expected_results == ["uncertain"]
    assert any(
        item.mock_llm_response.side_news_zh for item in samples if item.category == "unrelated"
    )


def test_full_offline_golden_evaluation_and_screenshot_transport(config, monkeypatch):
    original = httpx.MockTransport.handle_request
    screenshots = []

    def inspect(self, request):
        for message in json.loads(request.content)["messages"]:
            if not isinstance(message["content"], list):
                continue
            for part in message["content"]:
                if part["type"] == "image_url":
                    url = part["image_url"]["url"]
                    assert url.startswith("data:image/png;base64,")
                    data = base64.b64decode(url.split(",", 1)[1], validate=True)
                    with Image.open(io.BytesIO(data)) as picture:
                        assert picture.format == "PNG" and picture.size == (1000, 180)
                        # There is rendered dark screenshot text, not a blank PNG fixture.
                        assert picture.convert("L").getextrema()[0] < 80
                    with Image.open(io.BytesIO(data)) as picture:
                        picture.verify()
                    screenshots.append(data)
        return original(self, request)

    monkeypatch.setattr(httpx.MockTransport, "handle_request", inspect)
    root = config.resolve_path(config.storage.media_dir)
    report = evaluate_golden_dataset(DATASET, config, media_root=root)
    assert report.passed and report.total_samples == report.passed_samples == 16
    assert report.ac06_accuracy == report.ac09_accuracy == 1.0
    assert report.ac07_false_positives == report.ac08_false_positives == 0
    assert report.multimodal_samples == 1 and len(screenshots) == 1 and not report.live
    assert not list(root.iterdir())
    assert config.storage.media_dir == "media"


def test_golden_default_temp_directory(config):
    report = evaluate_golden_dataset(DATASET, config)
    assert report.passed


def test_golden_reports_failures_and_coverage(config, tmp_path):
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    data[5]["mock_llm_response"]["result"] = "reset"
    path = tmp_path / "changed-dataset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    report = evaluate_golden_dataset(path, config)
    assert not report.passed and report.ac07_false_positives == 1
    path.write_text(json.dumps(data[:1]), encoding="utf-8")
    report = evaluate_golden_dataset(path, config)
    assert report.passed_samples == 1 and not report.passed


def test_golden_invalid_file_sanitized(config, tmp_path):
    path = tmp_path / "missing-dataset.json"
    with pytest.raises(LLMConfigError) as error:
        evaluate_golden_dataset(path, config)
    assert_sanitized(error.value, str(path))


def test_golden_injected_analyzer_and_live_path(config, monkeypatch):
    calls = []

    class FixtureAnalyzer:
        def __init__(self):
            self.config = config

        def analyze_tweets(self, product_key, tweets, *, now_utc):
            calls.append((product_key, tweets, now_utc))
            return analyzed(config)

    report = evaluate_golden_dataset(DATASET, config, analyzer=FixtureAnalyzer())
    assert len(calls) == 16 and not report.passed
    assert report.ac07_false_positives == 5 and report.ac08_false_positives == 4
    seen_transports = []

    class LiveFixtureAnalyzer(FixtureAnalyzer):
        def __init__(self, evaluation_config, client):
            self.config = evaluation_config
            seen_transports.append(client._transport)

    monkeypatch.setattr("reset_bot.analyzers.golden_eval.TweetAnalyzer", LiveFixtureAnalyzer)
    report = evaluate_golden_dataset(DATASET, config, live=True)
    assert report.live and seen_transports == [None] * 16


def test_analysis_output_strict_extra_and_finite_confidence(config):
    result = analyzed(config)
    with pytest.raises(ValidationError):
        AnalysisOutput.model_validate({**result.model_dump(), "unknown": True})
    with pytest.raises(ValidationError):
        AnalysisOutput.model_validate({**result.model_dump(), "confidence": float("inf")})


def test_public_analyzer_boundary_scrubs_injected_error(config, tmp_path):
    private = "fixture-injected-secret"

    class FailingClient:
        def request(self, *args, **kwargs):
            raise LLMCallError(private + str(tmp_path)) from RuntimeError(private)

    with pytest.raises(LLMCallError) as error:
        TweetAnalyzer(config, FailingClient()).analyze_tweets("codex", [tweet()], now_utc=NOW)
    assert_sanitized(error.value, private, str(tmp_path))


def test_fallback_sensitive_hit_blocks_publish(config):
    value = context(config, other_product_status="Antigravity 动态待核实，请勿加微信。")
    with Copywriter(config) as writer:
        draft = writer.generate_copy(value, use_llm=False)
    assert draft.used_fallback and draft.blocked_for_publish
    assert "加微信" in draft.sensitive_hits


@pytest.mark.parametrize(
    "identifier",
    [
        "git.commit",
        "agent.config",
        "t.config",
        "react.component",
        "prompt.context",
        "linux.command",
        "sandbox.com",
        "x.command",
        "prefix_t.co",
        "prefix-t.co",
        "t.co.evil",
        "x.com.evil",
        "x.com_suffix",
        "x.com-extra",
        "www.",
        "www.incomplete",
    ],
)
def test_hostname_boundaries_preserve_code_identifiers(identifier):
    text = f"修复了 {identifier}，保持原有行为。"
    assert strip_urls_and_platform_terms(text) == text
    assert not has_forbidden_links(text)


def test_hostname_boundaries_preserve_changelog_identifiers_together():
    text = "修复了 git.commit、agent.config、react.component、prompt.context、t.config"
    assert strip_urls_and_platform_terms(text) == text
    assert not has_forbidden_links("git.commit sandbox.com t.config")


@pytest.mark.parametrize(
    "url",
    [
        "http://",
        "https://",
        "http://example.invalid/a",
        "HTTPS://example.invalid/a",
        "www.example.invalid/path",
        "x.com",
        "X.COM",
        "x.com:443/path",
        "x.com?view=1",
        "x.com#section",
        "pic.x.com/img",
        "mobile.twitter.com/u",
        "twitter.com",
        "vxtwitter.com/u",
        "fxtwitter.com/u",
        "mobile.fxtwitter.com/u",
        "twimg.com",
        "pbs.twimg.com/media/a.png",
        "t.co",
        "t.co/abc",
        "t.co:443/abc",
    ],
)
def test_hostname_boundaries_remove_real_links(url):
    assert has_forbidden_links(url)
    assert strip_urls_and_platform_terms(f"说明 ({url})\n后续") == "说明\n后续"
    assert not has_forbidden_links(strip_urls_and_platform_terms(url))


def test_hostname_boundaries_allow_sentence_punctuation_and_embedded_scheme():
    assert strip_urls_and_platform_terms("bare t.co.") == "bare ."
    assert has_forbidden_links("bare t.co.")
    assert strip_urls_and_platform_terms("(X.COM)") == ""
    assert strip_urls_and_platform_terms("prefixhttps://example.invalid/path") == "prefix"
    assert has_forbidden_links("prefixhttps://")


@pytest.mark.parametrize("use_llm", [False, True])
def test_combined_daily_report_accepts_both(config, use_llm):
    value = context(
        config,
        task_type="daily_no_reset",
        product_key="both",
        product_display_name="双产品额度日报",
        analysis=None,
        other_product_status="",
        side_news_by_product={"codex": "终端修复。", "antigravity": "补全优化。"},
        slot_summary={"codex": {"16:00": "未发现重置"}, "antigravity": {"17:00": "未发现重置"}},
    )
    with mock_client(
        config, {"title": "双产品日报", "body": "今天两个产品均未重置。", "tags": []}
    ) as client:
        draft = Copywriter(config, client).generate_copy(value, use_llm=use_llm)
    assert draft.used_fallback is not use_llm
    if use_llm:
        assert draft.body == "今天两个产品均未重置。"
    else:
        assert 300 <= len(draft.body) <= 600
        for product in ("Codex (GPT)", "Antigravity (Gemini)"):
            assert f"{product} 动态：" in draft.body
            assert f"{product} 时段记录：" in draft.body


@pytest.mark.parametrize(
    "task_type,product",
    [
        ("reset_alert", "both"),
        ("uncertain_alert", "both"),
        ("daily_no_reset", "unknown"),
    ],
)
def test_combined_product_is_restricted_to_daily_report(config, task_type, product):
    value = context(config, task_type=task_type, product_key=product)
    with Copywriter(config) as writer, pytest.raises(LLMConfigError):
        writer.generate_copy(value, use_llm=False)


@pytest.mark.parametrize("body", ["https://x.com/only-link", " \t\n ", "(t.co/only-link)"])
def test_empty_desensitized_llm_body_uses_full_fallback(config, body):
    value = context(config)
    raw = {"title": "模型空正文", "body": body, "tags": ["模型标签"]}
    with mock_client(config, raw) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert draft.used_fallback and 300 <= len(draft.body) <= 600
    assert draft.title != raw["title"] and "模型标签" not in draft.tags
    assert value.other_product_status in draft.body
    assert not has_forbidden_links(draft.model_dump_json())


@pytest.mark.parametrize("status_position", ["missing", "start", "end"])
def test_long_llm_body_clips_and_preserves_other_product(config, status_position):
    value = context(config)
    body = "这是一段很长的额度观察。" * 150
    if status_position == "start":
        body = value.other_product_status + "\n\n" + body
    elif status_position == "end":
        body += "\n\n" + value.other_product_status
    with mock_client(config, {"title": "额度更新", "body": body, "tags": []}) as client:
        draft = Copywriter(config, client).generate_copy(value)
    assert not draft.used_fallback and 1 <= len(draft.body) <= 600
    assert draft.body.endswith(value.other_product_status)
    assert draft.body.count(value.other_product_status) == 1


@pytest.mark.parametrize("task_type", ["uncertain_alert", "daily_no_reset"])
def test_llm_body_clips_without_required_status_and_preserves_short_copy(config, task_type):
    value = context(config, task_type=task_type)
    for body in ("简短有效的正文。", "连续的长篇记录。" * 200):
        with mock_client(config, {"title": "记录", "body": body, "tags": []}) as client:
            draft = Copywriter(config, client).generate_copy(value)
        assert not draft.used_fallback and 1 <= len(draft.body) <= 600
        if len(body) <= 600:
            assert draft.body == body


@pytest.mark.parametrize("body", ["", "字" * 601])
def test_copydraft_enforces_body_bounds(config, body):
    with Copywriter(config) as writer:
        draft = writer.generate_copy(context(config), use_llm=False)
    with pytest.raises(ValidationError):
        CopyDraft.model_validate({**draft.model_dump(), "body": body})


@pytest.mark.parametrize("max_retries", [1, 2])
@pytest.mark.parametrize("failure", [503, 429, "parse"])
def test_format_downgrades_preserve_retry_budget_and_cache_success(config, max_retries, failure):
    config.llm.max_retries = max_retries
    calls, sleeps = [], []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) <= 2:
            return httpx.Response(
                400 if len(calls) == 1 else 422, json={"error": {"message": "unsupported format"}}
            )
        if len(calls) == 3:
            if failure == "parse":
                return completion("invalid JSON")
            return httpx.Response(failure, json={"error": {"message": "temporary failure"}})
        return completion({"title": "记录", "body": "正文", "tags": []})

    with LLMClient(
        config, transport=httpx.MockTransport(respond), sleep_fn=sleeps.append
    ) as client:
        assert client.request(RawLLMCopy, []).body == "正文"
        assert len(calls) == 4
        assert client.request(RawLLMCopy, []).body == "正文"
    assert len(calls) == 5 and sleeps == [1]
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"]["type"] == "json_object"
    assert all("response_format" not in call for call in calls[2:])


@pytest.mark.parametrize("failure", [400, 503, "parse"])
def test_format_downgrades_remain_bounded_and_failed_calls_are_not_cached(config, failure):
    config.llm.max_retries = 1
    calls, sleeps = [], []
    recover = False

    def respond(request):
        calls.append(json.loads(request.content))
        if recover:
            return completion({"title": "记录", "body": "正文", "tags": []})
        status = 400 if len(calls) <= 2 else failure
        if status == "parse":
            return completion("invalid JSON")
        return httpx.Response(status, json={"error": {"message": "fixture failure"}})

    with LLMClient(
        config, transport=httpx.MockTransport(respond), sleep_fn=sleeps.append
    ) as client:
        expected = LLMOutputParseError if failure == "parse" else LLMCallError
        with pytest.raises(expected):
            client.request(RawLLMCopy, [])
        assert len(calls) == (3 if failure == 400 else 4)
        recover = True
        client.request(RawLLMCopy, [])
    assert calls[-1]["response_format"]["type"] == "json_schema"
    assert sleeps == ([] if failure == 400 else [1])


def test_successful_json_object_tier_is_cached(config):
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(422, json={"error": {"message": "unsupported schema"}})
        return completion({"title": "记录", "body": "正文", "tags": []})

    with LLMClient(config, transport=httpx.MockTransport(respond)) as client:
        client.request(RawLLMCopy, [])
        client.request(RawLLMCopy, [])
    assert [call["response_format"]["type"] for call in calls] == [
        "json_schema",
        "json_object",
        "json_object",
    ]


def test_golden_cli_types_are_public_exports():
    from reset_bot import analyzers
    from reset_bot.analyzers.golden_eval import GoldenSampleResult

    assert analyzers.GoldenSample is GoldenSample
    assert analyzers.GoldenSampleResult is GoldenSampleResult
    assert {"GoldenSample", "GoldenSampleResult"} <= set(analyzers.__all__)
