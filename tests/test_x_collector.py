"""Offline M3 acceptance tests: MockTransport and DOM-backed Playwright doubles."""

from __future__ import annotations

import ssl
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import cast
from xml.etree import ElementTree as ET

import httpx
import pytest
import yaml
from playwright.sync_api import Error, Page, Playwright, Response

from reset_bot.collectors import (
    ProxyUnavailableError,
    RawScrapedTweet,
    XAuthRequiredError,
    XCollector,
    XRateLimitError,
    XScrapeError,
    XSelectorError,
    compute_lookback_cutoff,
    extract_tweets,
    login_x,
)
from reset_bot.collectors import x_collector as module
from reset_bot.collectors.browser import build_playwright_proxy, launch_persistent_context
from reset_bot.collectors.media import DEFAULT_MEDIA_TIMEOUT_SEC, download_tweet_media
from reset_bot.collectors.proxy import probe_x_connectivity, redact_proxy_url, routed_client
from reset_bot.collectors.selectors import load_selectors
from reset_bot.config import AppConfig, ProxyConfig

ROOT = Path(__file__).resolve().parents[1]
SELECTORS_PATH = ROOT / "config/selectors.yaml"
SELECTORS = load_selectors(SELECTORS_PATH, section="x")
NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)
CUTOFF = NOW - timedelta(hours=24)
PHOTO = "https://pbs.twimg.com/media/photo_a?format=jpg&amp;name=large"


@pytest.fixture(autouse=True)
def forbid_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked_request(_self: httpx.HTTPTransport, _request: httpx.Request) -> httpx.Response:
        pytest.fail("An offline test attempted a real HTTP request")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked_request)


def raw(
    tweet_id: str,
    *,
    hours: int = 1,
    author: str = "thsottiaux",
    feed: module.Feed = "posts",
    text: str = "quotas reset now!",
) -> RawScrapedTweet:
    return RawScrapedTweet(
        permalink=f"/{author}/status/{tweet_id}",
        timestamp=(NOW - timedelta(hours=hours)).isoformat(),
        text=text,
        target_handle="thsottiaux",
        feed=feed,
    )


def article(
    tweet_id: str,
    *,
    author: str = "thsottiaux",
    hours: int = 1,
    text: str = "quotas reset now!",
    social: str = "",
    reply: str = "",
    media: str = "",
    extra: str = "",
) -> str:
    """X-like author header, time permalink, social context and photo wrappers."""
    return (
        '<article data-testid="tweet">'
        + (f'<div data-testid="socialContext">{social}</div>' if social else "")
        + f'<div data-testid="User-Name"><a href="/{author}">@{author}</a>'
        + f'<a href="/{author}/status/{tweet_id}"><time datetime="'
        + (NOW - timedelta(hours=hours)).isoformat()
        + '">1h</time></a></div>'
        + (f'<div data-testid="replyingTo">{escape(reply)}</div>' if reply else "")
        + f'<div data-testid="tweetText">{escape(text)}</div>'
        + (f'<div data-testid="tweetPhoto"><img src="{media}" /></div>' if media else "")
        + extra
        + "</article>"
    )


def document(*articles: str, banner: str = "") -> str:
    return (
        '<main><button data-testid="SideNav_AccountSwitcher_Button">Account</button>'
        '<div data-testid="UserName">Thomas</div>' + banner + "".join(articles) + "</main>"
    )


class DOMLocator:
    """Small selector adapter over real markup; behavior comes from the fixture DOM."""

    def __init__(self, page: FakePage, nodes: list[ET.Element]) -> None:
        self.page = page
        self.nodes = nodes

    @property
    def first(self) -> DOMLocator:
        return DOMLocator(self.page, self.nodes[:1])

    def all(self) -> list[DOMLocator]:
        return [DOMLocator(self.page, [node]) for node in self.nodes]

    def count(self) -> int:
        return len(self.nodes)

    def inner_text(self) -> str:
        return "".join(self.nodes[0].itertext())

    def get_attribute(self, name: str) -> str | None:
        return self.nodes[0].get(name)

    def is_visible(self) -> bool:
        return bool(self.nodes) and self.nodes[0].get("hidden") is None

    def wait_for(self, *, state: str, timeout: float) -> None:
        self.page.waits.append((state, timeout))
        if not self.is_visible():
            raise Error("fixture DOM did not become visible")

    def locator(self, selector: str) -> DOMLocator:
        if selector.startswith("xpath=ancestor::"):
            ancestors: list[ET.Element] = []
            for node in self.nodes:
                while (parent := self.page.parents.get(node)) is not None:
                    if parent.get("data-testid") == "quoteTweet" or (
                        parent.get("role") == "link" and parent.get("tabindex") == "0"
                    ):
                        ancestors.append(parent)
                    node = parent
            return DOMLocator(self.page, ancestors)
        nodes = [child for node in self.nodes for child in node.iter() if child is not node]
        return DOMLocator(self.page, [node for node in nodes if self.page.matches(node, selector)])


class FakeMouse:
    def __init__(self, page: FakePage) -> None:
        self.page = page

    def wheel(self, delta_x: int, delta_y: int) -> None:
        assert delta_x == 0 and 650 <= delta_y <= 1000
        self.page.scrolls.append(self.page.requested_url)
        self.page.round_index += 1
        self.page.load_dom()


class FakePage:
    def __init__(self, feeds: dict[str, list[str]]) -> None:
        self.feeds = feeds
        self.url = "about:blank"
        self.requested_url = ""
        self.round_index = 0
        self.root = ET.fromstring("<main />")
        self.parents: dict[ET.Element, ET.Element] = {}
        self.mouse = FakeMouse(self)
        self.navigations: list[str] = []
        self.scrolls: list[str] = []
        self.waits: list[tuple[str, float]] = []
        self.failures: list[Exception] = []
        self.redirect: str | None = None
        self.status_code = 200
        self.ajax_429 = False
        self.listeners: list[Callable[[Response], None]] = []

    def matches(self, node: ET.Element, selector: str) -> bool:
        names = {
            SELECTORS["timeline"]["post"]: "tweet",
            SELECTORS["timeline"]["author"]: "User-Name",
            SELECTORS["timeline"]["post_text"]: "tweetText",
            SELECTORS["timeline"]["social_context"]: "socialContext",
            SELECTORS["timeline"]["profile_name"]: "UserName",
            SELECTORS["timeline"]["reply_context"]: "replyingTo",
            SELECTORS["timeline"]["empty"]: "emptyState",
            SELECTORS["login"]["authenticated_marker"]: "SideNav_AccountSwitcher_Button",
        }
        if selector in names:
            return node.get("data-testid") == names[selector]
        if selector == SELECTORS["timeline"]["timestamp"]:
            return node.tag == "time" and "datetime" in node.attrib
        if selector == SELECTORS["timeline"]["permalink"]:
            return (
                node.tag == "a"
                and "/status/" in node.get("href", "")
                and node.find("time") is not None
            )
        if selector == SELECTORS["timeline"]["media"]:
            parent = self.parents.get(node)
            return (
                node.tag == "img"
                and parent is not None
                and parent.get("data-testid") == "tweetPhoto"
            )
        if selector == "a[href]":
            return node.tag == "a" and "href" in node.attrib
        if selector == SELECTORS["login"]["wall"]:
            return node.get("data-testid") == "LoginForm" or (
                node.get("role") == "dialog" and node.find(".//input") is not None
            )
        if selector == SELECTORS["status"]["challenge"]:
            return (node.tag == "iframe" and "arkoselabs" in node.get("src", "")) or (
                node.tag == "h1" and node.text in {"Verify your identity", "Are you a robot?"}
            )
        if selector in {SELECTORS["status"]["rate_limit"], SELECTORS["status"]["error"]}:
            phrases = (
                ("rate limit", "temporarily blocked")
                if selector == SELECTORS["status"]["rate_limit"]
                else ("something went wrong",)
            )
            return node.get("role") == "alert" and any(
                p in (node.text or "").lower() for p in phrases
            )
        ready_parts = (
            SELECTORS["timeline"]["post"],
            SELECTORS["timeline"]["empty"],
            SELECTORS["login"]["wall"],
            *SELECTORS["status"].values(),
        )
        if selector == ", ".join(ready_parts):
            return any(self.matches(node, part) for part in ready_parts)
        raise AssertionError("Unexpected selector in DOM double")

    def load_dom(self) -> None:
        stages = self.feeds[self.requested_url]
        self.root = ET.fromstring(stages[min(self.round_index, len(stages) - 1)])
        self.parents = {child: parent for parent in self.root.iter() for child in parent}

    def goto(self, url: str, *, wait_until: str) -> Response:
        assert wait_until == "domcontentloaded"
        self.navigations.append(url)
        if self.failures:
            raise self.failures.pop(0)
        self.requested_url = url
        self.url = self.redirect or url
        self.round_index = 0
        self.load_dom()
        if self.ajax_429:
            response = cast(Response, FakeResponse(429, "https://x.com/i/api/graphql/timeline"))
            for listener in self.listeners:
                listener(response)
        return cast(Response, FakeResponse(self.status_code, self.url))

    def locator(self, selector: str) -> DOMLocator:
        return DOMLocator(self, [node for node in self.root.iter() if self.matches(node, selector)])

    def set_default_timeout(self, timeout: float) -> None:
        assert timeout == 15_000

    def on(self, event: str, callback: Callable[[Response], None]) -> None:
        assert event == "response"
        self.listeners.append(callback)

    def remove_listener(self, event: str, callback: Callable[[Response], None]) -> None:
        assert event == "response"
        self.listeners.remove(callback)


class FakeResponse:
    def __init__(self, status: int, url: str) -> None:
        self.status = status
        self.url = url


class FakeContext:
    def __init__(self, page: FakePage) -> None:
        self.pages = [page]
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeChromium:
    def __init__(self, page: FakePage) -> None:
        self.context = FakeContext(page)
        self.calls: list[dict[str, object]] = []
        self.failures: list[Exception] = []

    def launch_persistent_context(self, profile_dir: Path, **kwargs: object) -> FakeContext:
        assert profile_dir.is_dir()
        self.calls.append(kwargs)
        if self.failures:
            raise self.failures.pop(0)
        return self.context


class FakePlaywright:
    def __init__(self, page: FakePage) -> None:
        self.chromium = FakeChromium(page)

    @contextmanager
    def factory(self) -> Iterator[Playwright]:
        yield cast(Playwright, self)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    config = AppConfig()
    config._base_dir = tmp_path
    config.publish.selectors_file = str(SELECTORS_PATH)
    config.publish.min_human_delay_sec = 0.01
    config.publish.max_human_delay_sec = 0.02
    return config


def collector(
    config: AppConfig,
    page: FakePage,
    *,
    rounds: int = 4,
) -> tuple[XCollector, FakePlaywright, list[float]]:
    playwright = FakePlaywright(page)
    delays: list[float] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pbs.twimg.com":
            return httpx.Response(
                200, content=b"fixture-photo", headers={"content-type": "image/jpeg"}
            )
        return httpx.Response(302, headers={"location": "https://x.com/login"})

    return (
        XCollector(
            config,
            sleep_fn=delays.append,
            transport=httpx.MockTransport(respond),
            playwright_factory=playwright.factory,
            max_scroll_rounds=rounds,
        ),
        playwright,
        delays,
    )


@pytest.mark.parametrize(
    ("since_hours", "expected_hours"), [(None, 24), (5, 5), (72, 24), (-1, 24), (0, 0)]
)
def test_rolling_window_clamps(since_hours: int | None, expected_hours: int) -> None:
    since = None if since_hours is None else NOW - timedelta(hours=since_hours)
    assert compute_lookback_cutoff(
        NOW,
        last_successful_check_utc=since,
        initial_lookback_hours=24,
    ) == NOW - timedelta(hours=expected_hours)


def test_window_requires_aware_datetimes_and_normalizes_utc() -> None:
    local = NOW.astimezone(timezone(timedelta(hours=8)))
    assert (
        compute_lookback_cutoff(
            local,
            last_successful_check_utc=local - timedelta(hours=5),
            initial_lookback_hours=24,
        ).tzinfo
        is UTC
    )
    for now, since in ((NOW.replace(tzinfo=None), None), (NOW, NOW.replace(tzinfo=None))):
        with pytest.raises(ValueError, match="timezone-aware"):
            compute_lookback_cutoff(now, last_successful_check_utc=since, initial_lookback_hours=24)


@pytest.mark.parametrize("pin_text", ["Pinned", "置顶"])
def test_ac02_old_pinned_does_not_stop_new_reply_below(
    config: AppConfig,
    pin_text: str,
) -> None:
    pinned = article("10", hours=7 * 24, social=pin_text, text="quotas reset last week")
    parent = article("20", hours=80, author="questioner", text="when quotas reset?")
    reply = article("30", reply="Replying to @questioner")
    page = FakePage(
        {
            "https://x.com/thsottiaux": [document(pinned), document(pinned, article("40"))],
            "https://x.com/thsottiaux/with_replies": [
                document(pinned),
                document(parent),
                document(reply),
            ],
        }
    )
    worker, playwright, delays = collector(config, page)
    result = worker.collect_product("codex", now_utc=NOW)
    assert [tweet.tweet_id for tweet in result.tweets] == ["30", "40"]
    assert result.tweets[0].tweet_type == "reply"
    assert "@questioner: when quotas reset?" in result.tweets[0].in_reply_to_context
    assert result.filtered_pinned_count == 1
    assert result.filtered_old_count == 1
    assert result.cutoff_utc == CUTOFF
    assert result.handles_checked == ("thsottiaux",)
    assert result.collected_at_utc == NOW
    assert len(page.scrolls) == 6
    assert all(0.01 <= delay <= 0.02 for delay in delays)
    assert playwright.chromium.context.closed


def test_ac02_ac08_parent_never_emitted_and_reply_gets_context() -> None:
    tweets = extract_tweets(
        [
            raw("100", author="questioner", feed="replies", text="when quotas reset?"),
            raw("101", feed="replies"),
        ],
        product="codex",
        cutoff_utc=CUTOFF,
    )
    assert len(tweets) == 1
    assert tweets[0].author_handle == "thsottiaux"
    assert tweets[0].tweet_type == "reply"
    assert tweets[0].in_reply_to_context == "@questioner: when quotas reset?"


def test_repost_requires_target_actor_and_posts_feed() -> None:
    target_repost = replace(
        raw("1", author="other"),
        social_context="Thomas reposted",
        social_context_handles=("ThSottiaux",),
    )
    wrong_actor = replace(raw("2", author="other"), social_context="Someone reposted")
    replies_repost = replace(target_repost, permalink="/other/status/3", feed="replies")
    plain = raw("4")
    tweets = extract_tweets(
        [target_repost, wrong_actor, replies_repost, plain], product="codex", cutoff_utc=CUTOFF
    )
    assert [(tweet.tweet_id, tweet.tweet_type) for tweet in tweets] == [
        ("1", "repost"),
        ("4", "post"),
    ]
    assert tweets[0].author_handle == "other"
    display_name = replace(target_repost, social_context_handles=(), target_display_name="Thomas")
    assert (
        extract_tweets([display_name], product="codex", cutoff_utc=CUTOFF)[0].tweet_type == "repost"
    )


def test_cross_tab_dedup_seen_order_backup_handles_and_media(config: AppConfig) -> None:
    config.products["codex"].backup_handles = ["@BACKUP", "THSOTTIAUX"]
    config.proxy.x_proxy = "http://fixture_user:fixture_password@proxy.invalid:8080"
    page = FakePage(
        {
            "https://x.com/thsottiaux": [
                document(article("30"), article("20"), article("10", hours=2))
            ],
            "https://x.com/thsottiaux/with_replies": [
                document(
                    article("19", author="questioner", text="when quotas reset?"),
                    article("20", reply="Replying to @questioner", media=PHOTO),
                    article("30"),
                    article("10", hours=2),
                )
            ],
            "https://x.com/backup": [document(article("40", author="backup", hours=0))],
            "https://x.com/backup/with_replies": [
                document(banner='<div data-testid="emptyState" />')
            ],
        }
    )
    worker, playwright, _ = collector(config, page, rounds=1)
    result = worker.collect_product("codex", seen_tweet_ids={"10"}, now_utc=NOW)
    assert [(t.tweet_id, t.tweet_type) for t in result.tweets] == [
        ("40", "post"),
        ("20", "reply"),
        ("30", "post"),
    ]
    assert result.tweets[1].media_paths == ("codex/20_1.jpg",)
    assert (
        config.resolve_path(config.storage.media_dir) / result.tweets[1].media_paths[0]
    ).is_file()
    assert "when quotas reset?" in result.tweets[1].in_reply_to_context
    assert result.skipped_seen_count == 1
    assert result.handles_checked == ("thsottiaux", "backup")
    assert playwright.chromium.calls[0]["proxy"] == {
        "server": "http://proxy.invalid:8080",
        "username": "fixture_user",
        "password": "fixture_password",
    }


def test_media_urls_are_merged_before_download(config: AppConfig) -> None:
    page = FakePage(
        {
            "https://x.com/thsottiaux": [document(article("20", media=PHOTO))],
            "https://x.com/thsottiaux/with_replies": [
                document(
                    article(
                        "20",
                        reply="Replying to @someone",
                        media="https://pbs.twimg.com/media/photo_b.png",
                    )
                )
            ],
        }
    )
    worker, _, _ = collector(config, page, rounds=1)
    tweet = worker.collect_product("codex", now_utc=NOW).tweets[0]
    assert tweet.media_paths == ("codex/20_1.jpg", "codex/20_2.png")


@pytest.mark.parametrize(
    "bad_timestamp", ["", "yesterday", "2026-12-01", "2026-12-01T10:00:00", "2026-02-30T01:00:00Z"]
)
def test_malformed_timestamps_are_skipped(bad_timestamp: str) -> None:
    assert (
        extract_tweets(
            [replace(raw("1"), timestamp=bad_timestamp)], product="codex", cutoff_utc=CUTOFF
        )
        == []
    )


@pytest.mark.parametrize(
    "permalink",
    [
        "/x/status/nope",
        "https://evil.invalid/x/status/1",
        "//evil.invalid/x/status/1",
        "/i/status/123/photo/1",
    ],
)
def test_malformed_permalinks_are_skipped(permalink: str) -> None:
    assert (
        extract_tweets([replace(raw("1"), permalink=permalink)], product="codex", cutoff_utc=CUTOFF)
        == []
    )


def test_inclusive_cutoff_normalization_and_context_isolation() -> None:
    at_cutoff = replace(
        raw("1", author="ThSottiaux", hours=24), timestamp="2026-11-30T20:00:00+08:00"
    )
    tweets = extract_tweets(
        [
            raw("8", author="other", feed="replies"),
            at_cutoff,
            replace(raw("9", hours=25), social_context="Pinned"),
        ],
        product="codex",
        cutoff_utc=CUTOFF,
    )
    assert len(tweets) == 1
    assert tweets[0].published_at_utc == CUTOFF
    assert tweets[0].author_handle == "thsottiaux"
    assert tweets[0].tweet_type == "post"
    assert tweets[0].in_reply_to_context == ""


def test_consecutive_non_pinned_old_posts_stop_scrolling(config: AppConfig) -> None:
    old = [article(str(i), hours=30 + i) for i in range(1, 4)]
    page = FakePage(
        {
            "https://x.com/thsottiaux": [
                document(article("100")),
                document(*old),
                document(article("999")),
            ],
            "https://x.com/thsottiaux/with_replies": [
                document(banner='<div data-testid="emptyState" />')
            ],
        }
    )
    worker, _, _ = collector(config, page, rounds=10)
    result = worker.collect_product("codex", now_utc=NOW)
    assert [tweet.tweet_id for tweet in result.tweets] == ["100"]
    assert result.filtered_old_count == 3
    assert page.scrolls == ["https://x.com/thsottiaux"]


def test_repeated_old_dom_row_does_not_accumulate_streak(config: AppConfig) -> None:
    page = FakePage(
        {
            "https://x.com/thsottiaux": [document(article("1", hours=50))] * 3
            + [document(article("2"))],
            "https://x.com/thsottiaux/with_replies": [
                document(banner='<div data-testid="emptyState" />')
            ],
        }
    )
    worker, _, _ = collector(config, page)
    assert [tweet.tweet_id for tweet in worker.collect_product("codex", now_utc=NOW).tweets] == [
        "2"
    ]


@pytest.mark.parametrize("status", [200, 301, 302, 403, 429, 503])
@pytest.mark.parametrize(
    "proxy_url",
    [
        "",
        "http://proxy.invalid:8080",
        "https://proxy.invalid:8443",
        "socks5://proxy.invalid:1080",
        "socks5h://proxy.invalid:1080",
    ],
)
def test_probe_any_http_response_proves_reachability(status: int, proxy_url: str) -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, headers={"location": "https://unreachable.invalid"})

    result = probe_x_connectivity(
        ProxyConfig(x_proxy=proxy_url), transport=httpx.MockTransport(respond)
    )
    assert result.reachable and result.status_code == status and result.attempts == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    "error_type",
    [httpx.ConnectTimeout, httpx.ConnectError, httpx.ProxyError, httpx.ReadTimeout, ssl.SSLError],
)
@pytest.mark.parametrize(
    ("retries", "attempts", "expected_delays"),
    [(0, 1, []), (1, 1, []), (3, 3, [0.5, 1.0]), (4, 4, [0.5, 1.0, 2.0])],
)
def test_ac15_probe_attempt_count_backoff_and_safe_failure(
    error_type: type[Exception],
    retries: int,
    attempts: int,
    expected_delays: list[float],
) -> None:
    calls = 0
    delays: list[float] = []
    private_diagnostic = "fixture_password " + str(Path.home() / "private_profile")

    def fail(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error_type(private_diagnostic)

    with pytest.raises(ProxyUnavailableError) as error:
        probe_x_connectivity(
            ProxyConfig(
                x_proxy="http://fixture_user:fixture_password@proxy.invalid:8080",
                probe_retries=retries,
            ),
            sleep_fn=delays.append,
            transport=httpx.MockTransport(fail),
        )
    assert calls == attempts and delays == expected_delays
    assert f"{attempts} attempts" in str(error.value)
    assert private_diagnostic not in "".join(traceback.format_exception(error.value))


def test_probe_recovers_after_timeout() -> None:
    attempts = 0
    delays: list[float] = []

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectTimeout("fixture")
        return httpx.Response(403)

    assert (
        probe_x_connectivity(
            ProxyConfig(), sleep_fn=delays.append, transport=httpx.MockTransport(respond)
        ).attempts
        == 2
    )
    assert delays == [0.5]


@pytest.mark.parametrize("timeout", [None, 12.0, httpx.Timeout(20.0, connect=5.0, read=30.0)])
def test_routed_client_timeout_override(timeout: float | httpx.Timeout | None) -> None:
    proxy = ProxyConfig(probe_timeout_sec=4.0)
    expected = httpx.Timeout(proxy.probe_timeout_sec if timeout is None else timeout)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    with routed_client(proxy, transport=httpx.MockTransport(respond), timeout=timeout) as client:
        assert client.timeout == expected
        client.get("https://x.com")
    assert requests[0].extensions["timeout"] == expected.as_dict()


@pytest.mark.parametrize("probe_timeout", [3.0, 7.0])
def test_probe_retains_its_fast_timeout(probe_timeout: float) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(403)

    result = probe_x_connectivity(
        ProxyConfig(probe_timeout_sec=probe_timeout), transport=httpx.MockTransport(respond)
    )
    assert result.reachable
    assert requests[0].extensions["timeout"] == httpx.Timeout(probe_timeout).as_dict()


def test_ac15_collect_propagates_probe_failure_before_browser(config: AppConfig) -> None:
    page = FakePage({})
    worker, playwright, delays = collector(config, page)

    def fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ProxyError("private fixture diagnostic")

    worker.transport = httpx.MockTransport(fail)
    with pytest.raises(ProxyUnavailableError):
        worker.collect_product("codex", now_utc=NOW)
    assert not playwright.chromium.calls
    assert delays == [0.5, 1.0]


def test_proxy_redaction_and_parsing() -> None:
    url = "http://fixture_user:fixture_password@proxy.invalid:8080"
    assert redact_proxy_url(url) == "http://***:***@proxy.invalid:8080"
    assert redact_proxy_url(url + "/private?token=private#private") == redact_proxy_url(url)
    assert redact_proxy_url("") == ""
    assert redact_proxy_url("http://fixture_password@[broken") == "[invalid proxy]"
    assert build_playwright_proxy("socks5h://u%40name:p%3Ass@[::1]:1080") == {
        "server": "socks5://[::1]:1080",
        "username": "u@name",
        "password": "p:ss",
    }
    assert build_playwright_proxy("") is None
    with pytest.raises(XScrapeError, match="Invalid browser proxy"):
        build_playwright_proxy("http://fixture_password@[broken")


@pytest.mark.parametrize(
    ("redirect", "banner", "error_type"),
    [
        ("https://x.com/i/flow/login", "", XAuthRequiredError),
        ("https://x.com/login?redirect=profile", "", XAuthRequiredError),
        (None, '<div role="dialog"><input autocomplete="username" /></div>', XAuthRequiredError),
        (None, '<iframe src="https://client-api.arkoselabs.com/challenge" />', XAuthRequiredError),
        (None, "<h1>Verify your identity</h1>", XAuthRequiredError),
        (None, "<h1>Are you a robot?</h1>", XAuthRequiredError),
        (None, '<div role="alert">Rate limit exceeded</div>', XRateLimitError),
        (None, '<div role="alert">You are temporarily blocked</div>', XRateLimitError),
        (None, '<div role="alert">Something went wrong</div>', XScrapeError),
    ],
)
def test_ac16_access_walls_are_typed_and_retried(
    config: AppConfig,
    redirect: str | None,
    banner: str,
    error_type: type[Exception],
) -> None:
    page = FakePage({"https://x.com/thsottiaux": [document(banner=banner)]})
    page.redirect = redirect
    worker, playwright, _ = collector(config, page)
    with pytest.raises(error_type):
        worker.collect_product("codex", now_utc=NOW)
    assert len(page.navigations) == 3
    assert playwright.chromium.context.closed
    assert not page.listeners


@pytest.mark.parametrize("ajax", [False, True])
def test_http_429_including_graphql_is_not_an_empty_result(config: AppConfig, ajax: bool) -> None:
    page = FakePage({"https://x.com/thsottiaux": [document()]})
    page.ajax_429 = ajax
    page.status_code = 200 if ajax else 429
    worker, _, _ = collector(config, page)
    with pytest.raises(XRateLimitError):
        worker.collect_product("codex", now_utc=NOW)


@pytest.mark.parametrize("failure_count", [1, 2, 3])
def test_transient_scrape_retries_recover_or_raise(config: AppConfig, failure_count: int) -> None:
    page = FakePage(
        {
            "https://x.com/thsottiaux": [document(article("1"))],
            "https://x.com/thsottiaux/with_replies": [document(article("1"))],
        }
    )
    diagnostic = "fixture_password " + str(Path.home() / "private_profile")
    page.failures = [Error(diagnostic) for _ in range(failure_count)]
    worker, playwright, _ = collector(config, page, rounds=1)
    if failure_count < 3:
        assert len(worker.collect_product("codex", now_utc=NOW).tweets) == 1
        assert len(page.navigations) == failure_count + 2
    else:
        with pytest.raises(XScrapeError) as error:
            worker.collect_product("codex", now_utc=NOW)
        assert diagnostic not in "".join(traceback.format_exception(error.value))
        assert len(page.navigations) == 3
    assert playwright.chromium.context.closed


@pytest.mark.parametrize(
    "markup",
    [document(), document('<article data-testid="tweet"><time datetime="broken" /></article>')],
)
def test_missing_or_malformed_dom_is_failure_not_empty(config: AppConfig, markup: str) -> None:
    worker, _, _ = collector(config, FakePage({"https://x.com/thsottiaux": [markup]}))
    with pytest.raises(XScrapeError):
        worker.collect_product("codex", now_utc=NOW)


def test_dom_uses_author_permalink_and_excludes_quote_media() -> None:
    quote = (
        '<div role="link" tabindex="0" data-testid="quoteTweet">'
        + article(
            "999",
            author="other",
            text="quoted content",
            media=PHOTO,
        )
        + "</div>"
    )
    # Real quote cards are not articles themselves.
    quote = quote.replace('<article data-testid="tweet">', "<div>").replace("</article>", "</div>")
    markup = document(article("1", extra=quote))
    page = FakePage({"https://x.com/thsottiaux": [markup]})
    page.goto("https://x.com/thsottiaux", wait_until="domcontentloaded")
    rows = module.scrape_visible_tweets(
        cast(Page, page), SELECTORS, target_handle="thsottiaux", feed="posts"
    )
    assert len(rows) == 1
    assert rows[0].permalink == "/thsottiaux/status/1"
    assert rows[0].text == "quotas reset now!"
    assert rows[0].media_urls == ()


def test_media_uses_proxy_safe_paths_idempotency_and_skips_other_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    clients: list[dict[str, object]] = []
    client_type = httpx.Client

    class RecordingClient(client_type):
        def __init__(
            self,
            *,
            proxy: str | None,
            trust_env: bool,
            timeout: float,
            follow_redirects: bool,
            transport: httpx.BaseTransport | None,
            mounts: dict[str, httpx.BaseTransport] | None,
        ) -> None:
            clients.append(
                {
                    "proxy": proxy,
                    "trust_env": trust_env,
                    "timeout": timeout,
                    "follow_redirects": follow_redirects,
                }
            )
            super().__init__(
                proxy=proxy,
                trust_env=trust_env,
                timeout=timeout,
                follow_redirects=follow_redirects,
                transport=transport,
                mounts=mounts,
            )

    monkeypatch.setattr(httpx, "Client", RecordingClient)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=b"photo", headers={"content-type": "image/png"})

    proxy = ProxyConfig(x_proxy="http://fixture_user:fixture_password@proxy.invalid:8080")
    urls = [
        "https://pbs.twimg.com/media/a?format=png&name=large",
        "https://pbs.twimg.com/profile_images/avatar.jpg",
        "https://abs.twimg.com/emoji/v2/svg/a.svg",
        "https://pbs.twimg.com/media/a.svg",
        "https://pbs.twimg.com.evil.invalid/media/a.jpg",
        "https://pbs.twimg.com/media/../../escape.jpg",
        "https://pbs.twimg.com/media/a?format=../../exe",
    ]
    for _ in range(2):
        paths = download_tweet_media(
            urls,
            proxy_config=proxy,
            media_dir=tmp_path / "media",
            product="../../CON",
            tweet_id="123",
            transport=httpx.MockTransport(respond),
        )
        assert len(paths) == 1
        assert paths[0].endswith("/123_1.png") and ".." not in paths[0]
        assert not Path(paths[0]).is_absolute()
        assert (tmp_path / "media" / paths[0]).read_bytes() == b"photo"
    assert len(requests) == 1
    assert all(
        client
        == {
            "proxy": proxy.x_proxy,
            "trust_env": False,
            "timeout": DEFAULT_MEDIA_TIMEOUT_SEC,
            "follow_redirects": False,
        }
        for client in clients
    )
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize(
    ("timeout_sec", "probe_timeout", "expected"),
    [(20.0, 3.0, 20.0), (35.0, 3.0, 35.0), (5.0, 30.0, 30.0)],
)
def test_media_timeout_override_and_probe_floor(
    tmp_path: Path,
    timeout_sec: float,
    probe_timeout: float,
    expected: float,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=b"photo", headers={"content-type": "image/jpeg"})

    paths = download_tweet_media(
        ["https://pbs.twimg.com/media/a.jpg"],
        proxy_config=ProxyConfig(probe_timeout_sec=probe_timeout),
        media_dir=tmp_path,
        product="codex",
        tweet_id="1",
        timeout_sec=timeout_sec,
        transport=httpx.MockTransport(respond),
    )
    assert paths == ("codex/1_1.jpg",)
    assert requests[0].extensions["timeout"] == httpx.Timeout(expected).as_dict()


@pytest.mark.parametrize("timeout_sec", [0.0, -1.0, float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("media_urls", [[], ["https://pbs.twimg.com/media/a.jpg"]])
def test_media_rejects_invalid_timeout_before_io(
    timeout_sec: float,
    media_urls: list[str],
) -> None:
    def unexpected_request(_request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid timeout must fail before requesting a photo")

    with pytest.raises(XScrapeError, match="Media timeout must be positive and finite"):
        download_tweet_media(
            media_urls,
            proxy_config=ProxyConfig(),
            media_dir=Path(".pytest_cache/tmp/invalid_timeout"),
            product="codex",
            tweet_id="1",
            timeout_sec=timeout_sec,
            transport=httpx.MockTransport(unexpected_request),
        )


@pytest.mark.parametrize(
    ("content", "headers", "status"),
    [
        (b"too-large", {"content-type": "image/jpeg", "content-length": "9"}, 200),
        (b"too-large", {"content-type": "image/jpeg"}, 200),
        (b"html", {"content-type": "text/html"}, 200),
        (b"", {"content-type": "image/jpeg"}, 200),
        (b"error", {"content-type": "image/jpeg"}, 403),
        (b"", {"location": "https://evil.invalid"}, 302),
    ],
)
def test_media_bounds_errors_and_partial_cleanup(
    tmp_path: Path,
    content: bytes,
    headers: dict[str, str],
    status: int,
) -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        # Iterator stream exercises streaming limits without an implicit Content-Length.
        return httpx.Response(status, stream=httpx.ByteStream(content), headers=headers)

    with pytest.raises(XScrapeError):
        download_tweet_media(
            ["https://pbs.twimg.com/media/a.jpg"],
            proxy_config=ProxyConfig(),
            media_dir=tmp_path,
            product="codex",
            tweet_id="1",
            max_bytes=5,
            transport=httpx.MockTransport(respond),
        )
    assert not list(tmp_path.rglob("*.jpg"))
    assert not list(tmp_path.rglob("*.part"))


def test_browser_chrome_fallback_and_system_proxy_bypass(tmp_path: Path) -> None:
    playwright = FakePlaywright(FakePage({}))
    playwright.chromium.failures = [Error("Chrome is missing in fixture profile")]
    launch_persistent_context(
        cast(Playwright, playwright),
        tmp_path / "profile",
        bypass_proxy=True,
        proxy_url="http://ignored.invalid:8080",
    )
    assert playwright.chromium.calls == [
        {"channel": "chrome", "headless": True, "proxy": None, "args": ["--no-proxy-server"]},
        {"headless": True, "proxy": None, "args": ["--no-proxy-server"]},
    ]


def test_browser_launch_failure_is_sanitized(tmp_path: Path) -> None:
    playwright = FakePlaywright(FakePage({}))
    diagnostic = "fixture_password " + str(Path.home() / "private_profile")
    playwright.chromium.failures = [Error(diagnostic), Error(diagnostic)]
    with pytest.raises(XScrapeError) as error:
        launch_persistent_context(cast(Playwright, playwright), tmp_path / "profile")
    assert diagnostic not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("authenticated", [True, False])
def test_login_x_headed_waits_and_closes(
    config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    authenticated: bool,
) -> None:
    markup = document() if authenticated else '<main><input autocomplete="username" /></main>'
    page = FakePage({"https://x.com/login": [markup]})
    playwright = FakePlaywright(page)
    monkeypatch.setattr(module, "sync_playwright", playwright.factory)
    monkeypatch.setattr(module, "probe_x_connectivity", lambda _config: None)
    if authenticated:
        login_x(config, wait_timeout_sec=0.5)
    else:
        with pytest.raises(XAuthRequiredError):
            login_x(config, wait_timeout_sec=0.5)
    assert playwright.chromium.calls[0]["headless"] is False
    assert playwright.chromium.calls[0]["args"] == ["--no-proxy-server"]
    assert page.waits == [("visible", 500.0)]
    assert playwright.chromium.context.closed


def test_selector_loader_preserves_placeholders_and_requires_ready_section(tmp_path: Path) -> None:
    document = load_selectors(SELECTORS_PATH)
    assert document["x"] == SELECTORS
    assert document["xhs"]["login"]["qr_code"] == ""
    with pytest.raises(XSelectorError):
        load_selectors(SELECTORS_PATH, section="xhs")
    for group, fields in SELECTORS.items():
        for name in fields:
            for missing in (False, True):
                changed = load_selectors(SELECTORS_PATH)
                if missing:
                    del changed["x"][group][name]
                else:
                    changed["x"][group][name] = "  "
                path = tmp_path / "selectors.yaml"
                path.write_text(yaml.safe_dump(changed), encoding="utf-8")
                with pytest.raises(XSelectorError):
                    load_selectors(path, section="x")


def test_selector_yaml_errors_do_not_expose_paths(tmp_path: Path) -> None:
    path = tmp_path / "private_selectors.yaml"
    for content in ("x: [", "[]", "x: {login: {wall: 42}}", "x: {}"):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(XSelectorError) as error:
            load_selectors(path, section="x")
        assert str(path) not in str(error.value)
    with pytest.raises(XSelectorError):
        load_selectors(tmp_path / "missing.yaml", section="x")
