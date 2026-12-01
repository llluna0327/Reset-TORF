"""Bounded, idempotent photo downloads on the same explicit route as the X probe."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from reset_bot.config import ProxyConfig

from .errors import XScrapeError
from .proxy import routed_client

MAX_MEDIA_BYTES = 15 * 1024 * 1024
DEFAULT_MEDIA_TIMEOUT_SEC = 20.0
_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "gif"}
_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(10)),
    *(f"LPT{i}" for i in range(10)),
}


def photo_extension(url: str) -> str | None:
    """Only accept HTTPS photos on X's exact media host; never avatars or emoji."""
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "pbs.twimg.com"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in {None, 443}
            or not re.fullmatch(r"/media/[A-Za-z0-9_-]+(?:\.[A-Za-z0-9]+)?", parsed.path)
        ):
            return None
        extension = parse_qs(parsed.query).get("format", [""])[0].lower()
        extension = extension or Path(parsed.path).suffix.lstrip(".").lower() or "jpg"
        return ("jpg" if extension == "jpeg" else extension) if extension in _EXTENSIONS else None
    except ValueError:
        return None


def _safe_product(product: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", product) and product.upper() not in _RESERVED:
        return product
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", product)[:48].strip("_") or "product"
    digest = hashlib.sha256(product.encode("utf-8")).hexdigest()[:12]
    return f"product_{slug}_{digest}"


def download_tweet_media(
    media_urls: Sequence[str],
    *,
    proxy_config: ProxyConfig,
    media_dir: Path,
    product: str,
    tweet_id: str,
    transport: httpx.BaseTransport | None = None,
    max_bytes: int = MAX_MEDIA_BYTES,
    timeout_sec: float = DEFAULT_MEDIA_TIMEOUT_SEC,
) -> tuple[str, ...]:
    """Write complete photos atomically; failed/oversized downloads never become cache hits.

    Returned paths are relative to media_dir, keeping personal paths out of the
    ledger. Resolve them against config.storage.media_dir when opening a photo.
    Downloads use at least timeout_sec, preserving any longer probe timeout.
    """
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise XScrapeError("Media timeout must be positive and finite")
    if not re.fullmatch(r"[0-9]+", tweet_id) or max_bytes < 1:
        raise XScrapeError("Invalid media identifier or size limit")
    photos = [
        (url, ext) for url in dict.fromkeys(media_urls) if (ext := photo_extension(url)) is not None
    ]
    if not photos:
        return ()
    temporary: Path | None = None
    try:
        root = media_dir.resolve()
        folder = root / _safe_product(product)
        if not folder.resolve().is_relative_to(root):
            raise XScrapeError("Media destination must remain inside the media directory")
        folder.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        with routed_client(
            proxy_config,
            transport=transport,
            timeout=max(timeout_sec, proxy_config.probe_timeout_sec),
        ) as client:
            for index, (url, extension) in enumerate(photos, start=1):
                destination = folder / f"{tweet_id}_{index}.{extension}"
                if not destination.resolve().is_relative_to(root):
                    raise XScrapeError("Media destination must remain inside the media directory")
                if destination.is_file() and 0 < destination.stat().st_size <= max_bytes:
                    paths.append(destination.relative_to(root).as_posix())
                    continue
                with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").split(";")[0].lower()
                    if content_type not in _MIME_TYPES:
                        raise XScrapeError("Tweet photo response is not a supported image")
                    length = response.headers.get("content-length")
                    if length is not None and int(length) > max_bytes:
                        raise XScrapeError("Tweet photo exceeds the download size limit")
                    with tempfile.NamedTemporaryFile(
                        dir=folder, suffix=".part", delete=False
                    ) as out:
                        temporary = Path(out.name)
                        size = 0
                        for chunk in response.iter_bytes(chunk_size=64 * 1024):
                            size += len(chunk)
                            if size > max_bytes:
                                raise XScrapeError("Tweet photo exceeds the download size limit")
                            out.write(chunk)
                    if size == 0:
                        raise XScrapeError("Tweet photo response is empty")
                temporary.replace(destination)
                temporary = None
                paths.append(destination.relative_to(root).as_posix())
        return tuple(paths)
    except (httpx.HTTPError, OSError, ValueError, ImportError):
        raise XScrapeError("Cannot download or save tweet photos") from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Do not mask the original failure with a path-bearing OS error.
                pass
