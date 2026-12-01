"""Explicit network routing and a reachability-only X probe."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from reset_bot.config import ProxyConfig

from .errors import ProxyUnavailableError


@dataclass(frozen=True, slots=True)
class ProxyProbeResult:
    attempts: int
    status_code: int
    reachable: bool = True


def redact_proxy_url(url: str) -> str:
    """Retain only the proxy endpoint; discard userinfo, path, query and fragment."""
    if not url:
        return ""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https", "socks5", "socks5h"} or not parsed.hostname:
            return "[invalid proxy]"
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        masked = "***:***@" if parsed.username is not None or parsed.password is not None else ""
        return f"{parsed.scheme}://{masked}{host}{port}"
    except ValueError:
        return "[invalid proxy]"


def routed_client(
    proxy_config: ProxyConfig,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> httpx.Client:
    """Use the configured route and default to the probe timeout unless overridden.

    An injected transport overrides proxy mounts too.
    """
    return httpx.Client(
        proxy=proxy_config.x_proxy or None,
        trust_env=False,
        timeout=proxy_config.probe_timeout_sec if timeout is None else timeout,
        follow_redirects=False,
        transport=transport,
        mounts={"all://": transport} if transport is not None else None,
    )


def probe_x_connectivity(
    proxy_config: ProxyConfig,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    transport: httpx.BaseTransport | None = None,
) -> ProxyProbeResult:
    """Try max(1, probe_retries) TOTAL times, not one attempt plus retries.

    For probe_retries=3 the maximum is 3 requests, sleeping 0.5s and 1.0s
    between failures. Zero means one request. Any HTTP response is reachable;
    authentication and rate limits are evaluated later by the browser collector.
    """
    attempts = max(1, proxy_config.probe_retries)
    for attempt in range(1, attempts + 1):
        try:
            # Receiving headers is sufficient; do not download an unbounded body.
            with (
                routed_client(proxy_config, transport=transport) as client,
                client.stream("GET", proxy_config.probe_url) as response,
            ):
                return ProxyProbeResult(attempt, response.status_code)
        except (httpx.HTTPError, OSError, ValueError, ImportError):
            if attempt < attempts:
                sleep_fn(0.5 * 2 ** (attempt - 1))
    raise ProxyUnavailableError(f"X network probe failed after {attempts} attempts") from None
