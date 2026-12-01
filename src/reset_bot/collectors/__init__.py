"""Public M3 collection API."""

from .errors import (
    CollectorError,
    ProxyUnavailableError,
    XAuthRequiredError,
    XRateLimitError,
    XScrapeError,
    XSelectorError,
)
from .x_collector import (
    CollectionResult,
    RawScrapedTweet,
    XCollector,
    compute_lookback_cutoff,
    extract_tweets,
    login_x,
)

__all__ = [
    "CollectionResult",
    "CollectorError",
    "ProxyUnavailableError",
    "RawScrapedTweet",
    "XAuthRequiredError",
    "XCollector",
    "XRateLimitError",
    "XScrapeError",
    "XSelectorError",
    "compute_lookback_cutoff",
    "extract_tweets",
    "login_x",
]
