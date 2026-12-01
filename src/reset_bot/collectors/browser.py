"""Shared synchronous persistent Chromium launcher for X and future XHS automation."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import BrowserContext, Error, Playwright, ProxySettings

from .errors import XScrapeError


def build_playwright_proxy(proxy_url: str) -> ProxySettings | None:
    """Separate credentials from the server; Chromium uses socks5 for socks5h URLs."""
    if not proxy_url:
        return None
    try:
        parsed = urlsplit(proxy_url)
        if (
            parsed.scheme not in {"http", "https", "socks5", "socks5h"}
            or not parsed.hostname
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        scheme = "socks5" if parsed.scheme == "socks5h" else parsed.scheme
        proxy: ProxySettings = {"server": f"{scheme}://{host}{port}"}
        if parsed.username is not None:
            proxy["username"] = unquote(parsed.username)
        if parsed.password is not None:
            proxy["password"] = unquote(parsed.password)
        return proxy
    except ValueError:
        raise XScrapeError("Invalid browser proxy configuration") from None


def launch_persistent_context(
    playwright: Playwright,
    profile_dir: Path,
    *,
    headless: bool = True,
    prefer_chrome_channel: bool = True,
    proxy_url: str = "",
    bypass_proxy: bool = False,
) -> BrowserContext:
    """Prefer installed Chrome, falling back once to bundled Chromium on launch failure.

    bypass_proxy takes precedence over proxy_url and disables the OS proxy as
    well. An empty proxy_url alone leaves Chromium's default routing unchanged.
    """
    proxy = None if bypass_proxy else build_playwright_proxy(proxy_url)
    args = ["--no-proxy-server"] if bypass_proxy else []
    try:
        profile_dir.mkdir(parents=True, exist_ok=True)
        if prefer_chrome_channel:
            try:
                return playwright.chromium.launch_persistent_context(
                    profile_dir, channel="chrome", headless=headless, proxy=proxy, args=args
                )
            except Error:
                pass
        return playwright.chromium.launch_persistent_context(
            profile_dir, headless=headless, proxy=proxy, args=args
        )
    except (Error, OSError):
        raise XScrapeError(
            "Cannot launch the persistent browser; check browser/profile setup"
        ) from None
