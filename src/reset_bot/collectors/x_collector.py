"""X collection using a persistent logged-in browser and pure timeline filtering.

No ledger writes occur here. The scheduler supplies its last successful check
and seen IDs, and commits results only after the whole collection succeeds.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urlsplit

import httpx
from playwright.sync_api import (
    BrowserContext,
    Error,
    Locator,
    Page,
    Playwright,
    Response,
    sync_playwright,
)

from reset_bot.config import AppConfig
from reset_bot.storage.models import TweetRecord, TweetType, _as_utc

from .browser import launch_persistent_context
from .errors import CollectorError, XAuthRequiredError, XRateLimitError, XScrapeError
from .media import download_tweet_media, photo_extension
from .proxy import probe_x_connectivity
from .selectors import SelectorSection, load_selectors

Feed = Literal["posts", "replies"]
PlaywrightFactory = Callable[[], AbstractContextManager[Playwright]]
_HANDLE = re.compile(r"[A-Za-z0-9_]{1,15}")
_STATUS = re.compile(r"/([A-Za-z0-9_]{1,15})/status/([0-9]+)/?")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
_REPOST = re.compile(r"\b(reposted|retweeted)\b|转帖|转推|轉發|轉貼", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RawScrapedTweet:
    permalink: str
    timestamp: str
    text: str
    target_handle: str
    feed: Feed = "posts"
    social_context: str = ""
    social_context_handles: tuple[str, ...] = ()
    target_display_name: str = ""
    reply_context: str = ""
    media_urls: tuple[str, ...] = ()

    @property
    def pinned(self) -> bool:
        return bool(re.search(r"\bpinned\b|置顶|置頂", self.social_context, re.IGNORECASE))


@dataclass(frozen=True, slots=True)
class CollectionResult:
    product: str
    handles_checked: tuple[str, ...]
    cutoff_utc: datetime
    tweets: list[TweetRecord]
    filtered_pinned_count: int
    filtered_old_count: int
    skipped_seen_count: int
    collected_at_utc: datetime


@dataclass(frozen=True, slots=True)
class _ParsedTweet:
    raw: RawScrapedTweet
    tweet_id: str
    author_handle: str
    published_at_utc: datetime


@dataclass(frozen=True, slots=True)
class _PreparedTweets:
    tweets: list[TweetRecord]
    media_urls: dict[str, tuple[str, ...]]
    filtered_pinned_count: int
    filtered_old_count: int
    skipped_seen_count: int


def compute_lookback_cutoff(
    now_utc: datetime,
    *,
    last_successful_check_utc: datetime | None,
    initial_lookback_hours: int,
) -> datetime:
    """Clamp recovery to the configured lookback; ignore a cursor in the future."""
    now = _as_utc(now_utc)
    if initial_lookback_hours <= 0:
        raise ValueError("initial_lookback_hours must be positive")
    floor = now - timedelta(hours=initial_lookback_hours)
    if last_successful_check_utc is not None:
        last = _as_utc(last_successful_check_utc)
        if floor < last <= now:
            return last
    return floor


def _handle(value: str) -> str:
    normalized = value.removeprefix("@").lower()
    if not _HANDLE.fullmatch(normalized):
        raise ValueError("X handle must contain 1 to 15 letters, digits or underscores")
    return normalized


def _parse(raw: RawScrapedTweet) -> _ParsedTweet | None:
    try:
        url = urlsplit(raw.permalink)
        if url.netloc and (
            url.hostname not in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"}
            or url.scheme != "https"
            or url.username is not None
        ):
            return None
        match = _STATUS.fullmatch(url.path)
        if match is None or not _TIMESTAMP.fullmatch(raw.timestamp):
            return None
        published = _as_utc(datetime.fromisoformat(raw.timestamp))
        return _ParsedTweet(raw, match[2], match[1].lower(), published)
    except (ValueError, OverflowError):
        return None


def _target_repost(raw: RawScrapedTweet) -> bool:
    if raw.feed != "posts" or not _REPOST.search(raw.social_context):
        return False
    target = _handle(raw.target_handle)
    if target in {value.removeprefix("@").lower() for value in raw.social_context_handles}:
        return True
    # Some X versions render a plain display name rather than a profile link.
    actor = _REPOST.split(raw.social_context, maxsplit=1)[0].strip().removeprefix("@")
    return actor.casefold() in {target, raw.target_display_name.casefold()} - {""}


def _merge_context(left: str, right: str) -> str:
    if not left or left in right:
        return right
    if not right or right in left:
        return left
    return f"{left}\n{right}"


def _prepare_tweets(
    raw_tweets: Sequence[RawScrapedTweet],
    *,
    product: str,
    cutoff_utc: datetime,
    seen_tweet_ids: set[str] | None,
) -> _PreparedTweets:
    cutoff = _as_utc(cutoff_utc)
    records: dict[str, TweetRecord] = {}
    media: dict[str, tuple[str, ...]] = {}
    old: set[str] = set()
    pinned: set[str] = set()
    seen: set[str] = set()
    previous: _ParsedTweet | None = None
    previous_source: tuple[str, Feed] | None = None
    for raw in raw_tweets:
        target = _handle(raw.target_handle)
        source = (target, raw.feed)
        parent = previous if previous_source == source else None
        parsed = _parse(raw)
        previous, previous_source = parsed, source
        if parsed is None:
            continue
        repost = _target_repost(raw)
        if parsed.author_handle != target and not repost:
            continue
        context = raw.reply_context.strip()
        if (
            raw.feed == "replies"
            and parent is not None
            and parent.author_handle != target
            and not parent.raw.pinned
        ):
            context = _merge_context(context, f"@{parent.author_handle}: {parent.raw.text}")
        tweet_type: TweetType = "repost" if repost else "reply" if context else "post"
        if parsed.published_at_utc < cutoff:
            old.add(parsed.tweet_id)
            if raw.pinned:
                pinned.add(parsed.tweet_id)
            continue
        if seen_tweet_ids is not None and parsed.tweet_id in seen_tweet_ids:
            seen.add(parsed.tweet_id)
            continue
        record = TweetRecord(
            tweet_id=parsed.tweet_id,
            author_handle=parsed.author_handle,
            product=product,
            tweet_type=tweet_type,
            published_at_utc=parsed.published_at_utc,
            content_raw=raw.text,
            media_paths=(),
            in_reply_to_context=context,
        )
        existing = records.get(parsed.tweet_id)
        if existing is not None:
            priority: dict[TweetType, int] = {"repost": 0, "post": 1, "reply": 2}
            record = replace(
                existing,
                tweet_type=max((existing.tweet_type, record.tweet_type), key=priority.__getitem__),
                content_raw=max((existing.content_raw, record.content_raw), key=len),
                in_reply_to_context=_merge_context(existing.in_reply_to_context, context),
            )
        records[parsed.tweet_id] = record
        media[parsed.tweet_id] = tuple(
            dict.fromkeys(
                (
                    *media.get(parsed.tweet_id, ()),
                    *(url for url in raw.media_urls if photo_extension(url) is not None),
                )
            )
        )
    tweets = sorted(
        records.values(), key=lambda item: (-item.published_at_utc.timestamp(), item.tweet_id)
    )
    return _PreparedTweets(tweets, media, len(pinned), len(old), len(seen))


def extract_tweets(
    raw_tweets: Sequence[RawScrapedTweet],
    *,
    product: str,
    cutoff_utc: datetime,
    seen_tweet_ids: set[str] | None = None,
) -> list[TweetRecord]:
    """Pure extraction/filtering; media_paths remain empty until photos are downloaded.

    Input must retain timeline order within each handle/feed. Old and seen counts
    in CollectionResult count unique eligible IDs; pinned is a subset of old.
    """
    return _prepare_tweets(
        raw_tweets, product=product, cutoff_utc=cutoff_utc, seen_tweet_ids=seen_tweet_ids
    ).tweets


def _visible(page: Page, selector: str) -> bool:
    return any(item.is_visible() for item in page.locator(selector).all())


def detect_x_access(
    page: Page, selectors: SelectorSection, *, status_code: int | None = None
) -> None:
    """Check navigation and visible UI only, never arbitrary user tweet text."""
    path = urlsplit(page.url).path.lower().rstrip("/")
    if path in {"/login", "/i/flow/login", "/i/flow/signup", "/account/access"}:
        raise XAuthRequiredError("X requires interactive login or identity verification")
    if status_code == 429 or _visible(page, selectors["status"]["rate_limit"]):
        raise XRateLimitError("X is rate limiting or temporarily blocking collection")
    if (
        status_code == 401
        or _visible(page, selectors["login"]["wall"])
        or _visible(page, selectors["status"]["challenge"])
    ):
        raise XAuthRequiredError("X requires interactive login or identity verification")
    if (status_code is not None and status_code >= 400) or _visible(
        page, selectors["status"]["error"]
    ):
        raise XScrapeError("X returned an error page; collection did not complete")


def _text(locator: Locator) -> str:
    return locator.first.inner_text() if locator.count() else ""


def _outside_quote(locator: Locator) -> bool:
    return not locator.locator(
        "xpath=ancestor::*[@data-testid='quoteTweet' or (@role='link' and @tabindex='0')]"
    ).count()


def scrape_visible_tweets(
    page: Page, selectors: SelectorSection, *, target_handle: str, feed: Feed
) -> list[RawScrapedTweet]:
    """Read each article's author header, avoiding status links inside quoted tweets."""
    timeline = selectors["timeline"]
    display_name = _text(page.locator(timeline["profile_name"])).split("\n")[0]
    rows: list[RawScrapedTweet] = []
    for article in page.locator(timeline["post"]).all():
        header = article.locator(timeline["author"]).first
        if not header.count():
            continue
        permalink = header.locator(timeline["permalink"]).first
        timestamp = header.locator(timeline["timestamp"]).first
        if not permalink.count() or not timestamp.count():
            continue
        social = article.locator(timeline["social_context"])
        actors: list[str] = []
        for link in social.locator("a[href]").all():
            path = urlsplit(link.get_attribute("href") or "").path.strip("/")
            if _HANDLE.fullmatch(path):
                actors.append(path.lower())
        # Exclude quote-card descendants; their text/media belong to a different tweet.
        text = next(
            (
                node.inner_text()
                for node in article.locator(timeline["post_text"]).all()
                if _outside_quote(node)
            ),
            "",
        )
        media_urls = tuple(
            url
            for photo in article.locator(timeline["media"]).all()
            if _outside_quote(photo) and (url := photo.get_attribute("src")) is not None
        )
        rows.append(
            RawScrapedTweet(
                permalink=permalink.get_attribute("href") or "",
                timestamp=timestamp.get_attribute("datetime") or "",
                text=text,
                target_handle=target_handle,
                feed=feed,
                social_context=_text(social),
                social_context_handles=tuple(actors),
                target_display_name=display_name,
                reply_context=_text(article.locator(timeline["reply_context"])),
                media_urls=media_urls,
            )
        )
    return rows


@contextmanager
def _managed_context(context: BrowserContext) -> Iterator[BrowserContext]:
    """Always release the profile lock; preserve a primary typed collection failure."""
    failed = False
    try:
        yield context
    except BaseException:
        failed = True
        raise
    finally:
        try:
            context.close()
        except Exception:  # noqa: BLE001 - browser diagnostics can expose private profile paths.
            if not failed:
                raise XScrapeError("Cannot close the persistent browser cleanly") from None


class XCollector:
    """A synchronous collector. Injection points keep tests entirely offline."""

    def __init__(
        self,
        config: AppConfig,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
        playwright_factory: PlaywrightFactory = sync_playwright,
        max_scroll_rounds: int = 30,
        consecutive_old_limit: int = 3,
    ) -> None:
        if max_scroll_rounds < 1 or consecutive_old_limit < 2:
            raise ValueError(
                "Require positive scroll rounds and at least two consecutive old tweets"
            )
        self.config = config
        self.sleep_fn = sleep_fn
        self.transport = transport
        self.playwright_factory = playwright_factory
        self.max_scroll_rounds = max_scroll_rounds
        self.consecutive_old_limit = consecutive_old_limit

    def _delay(self) -> None:
        self.sleep_fn(
            random.uniform(
                self.config.publish.min_human_delay_sec, self.config.publish.max_human_delay_sec
            )
        )

    def _scrape_feed(
        self, page: Page, selectors: SelectorSection, handle: str, feed: Feed, cutoff: datetime
    ) -> list[RawScrapedTweet]:
        suffix = "/with_replies" if feed == "replies" else ""
        response = page.goto(f"https://x.com/{handle}{suffix}", wait_until="domcontentloaded")
        status = response.status if response is not None else None
        self._delay()
        detect_x_access(page, selectors, status_code=status)
        # X hydrates after DOMContentLoaded. Wait for content or an explicit state,
        # then classify the state again so expired sessions never look like no news.
        ready = ", ".join(
            (
                selectors["timeline"]["post"],
                selectors["timeline"]["empty"],
                selectors["login"]["wall"],
                *selectors["status"].values(),
            )
        )
        page.locator(ready).first.wait_for(state="visible", timeout=15_000)
        detect_x_access(page, selectors)
        rows: dict[str, RawScrapedTweet] = {}
        old_streak = 0
        saw_article = False
        for round_index in range(self.max_scroll_rounds):
            detect_x_access(page, selectors)
            visible = scrape_visible_tweets(page, selectors, target_handle=handle, feed=feed)
            saw_article |= bool(page.locator(selectors["timeline"]["post"]).count())
            for raw in visible:
                parsed = _parse(raw)
                if parsed is None:
                    old_streak = 0
                    continue
                if parsed.tweet_id in rows:
                    previous = rows[parsed.tweet_id]
                    rows[parsed.tweet_id] = replace(
                        raw,
                        reply_context=_merge_context(previous.reply_context, raw.reply_context),
                        media_urls=tuple(dict.fromkeys((*previous.media_urls, *raw.media_urls))),
                    )
                    continue
                rows[parsed.tweet_id] = raw
                # Parents and reposts can be arbitrarily old in a recent thread.
                # They must not advance the chronological stopping cursor.
                if raw.pinned or parsed.author_handle != handle or _target_repost(raw):
                    old_streak = 0
                elif parsed.published_at_utc < cutoff:
                    old_streak += 1
                else:
                    old_streak = 0
            if old_streak >= self.consecutive_old_limit:
                break
            if not rows and _visible(page, selectors["timeline"]["empty"]):
                return []
            if round_index + 1 < self.max_scroll_rounds:
                page.mouse.wheel(0, random.randint(650, 1000))
                self._delay()
        if not rows:
            message = (
                "X tweet entries could not be parsed"
                if saw_article
                else "X timeline is unavailable"
            )
            raise XScrapeError(message)
        return list(rows.values())

    def _scrape_with_retries(
        self, page: Page, selectors: SelectorSection, handle: str, feed: Feed, cutoff: datetime
    ) -> list[RawScrapedTweet]:
        for attempt in range(3):  # One initial attempt + at most TWO retries.
            rate_limited = False

            def on_response(response: Response) -> None:
                nonlocal rate_limited
                parsed = urlsplit(response.url)
                if response.status == 429 and parsed.hostname in {
                    "x.com",
                    "api.x.com",
                    "twitter.com",
                }:
                    rate_limited = True

            try:
                page.on("response", on_response)
                result = self._scrape_feed(page, selectors, handle, feed, cutoff)
                if rate_limited:
                    raise XRateLimitError("X is rate limiting collection")
                return result
            except (XAuthRequiredError, XRateLimitError) as exc:
                if attempt == 2:
                    raise type(exc)(str(exc)) from None
            except Exception:  # noqa: BLE001 - sanitize all third-party DOM/browser failures.
                if attempt == 2:
                    # A GraphQL 429 can leave the timeline spinner running forever.
                    if rate_limited:
                        raise XRateLimitError("X is rate limiting collection") from None
                    raise XScrapeError("X timeline collection failed after 3 attempts") from None
            finally:
                with suppress(Error):
                    page.remove_listener("response", on_response)
            self._delay()
        raise XScrapeError("X timeline collection failed")  # Unreachable, for static narrowing.

    def collect_product(
        self,
        product_key: str,
        *,
        since_utc: datetime | None = None,
        seen_tweet_ids: set[str] | None = None,
        now_utc: datetime | None = None,
    ) -> CollectionResult:
        if product_key not in self.config.products:
            raise ValueError("Unknown product")
        now = datetime.now(UTC) if now_utc is None else _as_utc(now_utc)
        cutoff = compute_lookback_cutoff(
            now,
            last_successful_check_utc=since_utc,
            initial_lookback_hours=self.config.schedule.initial_lookback_hours,
        )
        product = self.config.products[product_key]
        handles = tuple(
            dict.fromkeys(_handle(h) for h in (product.primary_handle, *product.backup_handles))
        )
        selectors = load_selectors(
            self.config.resolve_path(self.config.publish.selectors_file), section="x"
        )
        probe_x_connectivity(self.config.proxy, sleep_fn=self.sleep_fn, transport=self.transport)
        try:
            raw: list[RawScrapedTweet] = []
            with self.playwright_factory() as playwright:
                context = launch_persistent_context(
                    playwright,
                    self.config.resolve_path(self.config.browser.x_profile_dir),
                    headless=self.config.browser.headless,
                    prefer_chrome_channel=self.config.browser.prefer_chrome_channel,
                    proxy_url=self.config.proxy.x_proxy,
                    bypass_proxy=not bool(self.config.proxy.x_proxy),
                )
                with _managed_context(context):
                    page = context.pages[0] if context.pages else context.new_page()
                    page.set_default_timeout(15_000)
                    for handle in handles:
                        for feed in ("posts", "replies"):
                            self._delay()
                            raw.extend(
                                self._scrape_with_retries(page, selectors, handle, feed, cutoff)
                            )
            prepared = _prepare_tweets(
                raw,
                product=product_key,
                cutoff_utc=cutoff,
                seen_tweet_ids=seen_tweet_ids,
            )
            tweets = [
                replace(
                    tweet,
                    media_paths=download_tweet_media(
                        prepared.media_urls[tweet.tweet_id],
                        proxy_config=self.config.proxy,
                        media_dir=self.config.resolve_path(self.config.storage.media_dir),
                        product=product_key,
                        tweet_id=tweet.tweet_id,
                        transport=self.transport,
                    ),
                )
                for tweet in prepared.tweets
            ]
            return CollectionResult(
                product_key,
                handles,
                cutoff,
                tweets,
                prepared.filtered_pinned_count,
                prepared.filtered_old_count,
                prepared.skipped_seen_count,
                now,
            )
        except CollectorError:
            raise
        except Exception:  # noqa: BLE001 - the public boundary must not leak driver diagnostics.
            raise XScrapeError("X collection failed; check browser and selector setup") from None


def login_x(config: AppConfig, *, wait_timeout_sec: float = 300.0) -> None:
    """Open a headed persistent profile and let the user log in/solve challenges manually."""
    if not 0 < wait_timeout_sec < float("inf"):
        raise ValueError("wait_timeout_sec must be positive and finite")
    selectors = load_selectors(config.resolve_path(config.publish.selectors_file), section="x")
    probe_x_connectivity(config.proxy)
    try:
        with sync_playwright() as playwright:
            context = launch_persistent_context(
                playwright,
                config.resolve_path(config.browser.x_profile_dir),
                headless=False,
                prefer_chrome_channel=config.browser.prefer_chrome_channel,
                proxy_url=config.proxy.x_proxy,
                bypass_proxy=not bool(config.proxy.x_proxy),
            )
            with _managed_context(context):
                page = context.pages[0] if context.pages else context.new_page()
                page.goto("https://x.com/login", wait_until="domcontentloaded")
                page.locator(selectors["login"]["authenticated_marker"]).first.wait_for(
                    state="visible", timeout=wait_timeout_sec * 1000
                )
    except CollectorError:
        raise
    except Exception:  # noqa: BLE001 - login errors may contain profile paths and credentials.
        raise XAuthRequiredError("X login did not complete; retry interactive login") from None
