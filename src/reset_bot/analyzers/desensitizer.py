"""Deterministic removal of external links and platform-specific wording."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from .errors import SensitiveWordsError

_HOST_START = r"(?<![A-Za-z0-9_.-])"
_BARE_HOST = (
    r"(?:www\.[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
    r"|(?:[A-Za-z0-9-]+\.)*(?:(?:vx|fx)?twitter\.com|x\.com|twimg\.com)|t\.co)"
)
# A sentence-ending dot is punctuation; a dot followed by a label is not.
_HOST_END = r"(?::\d+)?(?=$|[/?#]|[^A-Za-z0-9_.-]|\.(?=$|[^A-Za-z0-9_.-]))"
_URL_TAIL = r"(?:[^\s<>\[\]{}()（）【】\"'，。！？；、]+|\([^()\s]*\)|（[^（）\s]*）)*"
_URL = re.compile(
    rf"https?://{_URL_TAIL}|{_HOST_START}{_BARE_HOST}{_HOST_END}(?:[/?#]{_URL_TAIL})?",
    re.IGNORECASE,
)
# Separate detection from removal, using the same hostname boundaries without a URL tail.
_FORBIDDEN = re.compile(rf"https?://|{_HOST_START}{_BARE_HOST}{_HOST_END}", re.IGNORECASE)
_PLATFORM = re.compile(
    r"(?<![A-Za-z0-9_])X[ \t]*(?:\([ \t]*Twitter[ \t]*\)|（[ \t]*Twitter[ \t]*）|/[ \t]*Twitter)"
    r"(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])Twitter(?![A-Za-z0-9_])|推特"
    r"|(?<![A-Za-z0-9_])on[ \t]+X(?![A-Za-z0-9_])|在[ \t]*X[ \t]*上",
    re.IGNORECASE,
)
_EMPTY_PARENS = re.compile(r"\([ \t\n]*\)|（[ \t\n]*）")


def strip_urls_and_platform_terms(text: str) -> str:
    """Preserve line boundaries, product names and uses of X as a variable."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _URL.sub("", text)
    text = _PLATFORM.sub("海外社交平台", text)
    while _EMPTY_PARENS.search(text):
        text = _EMPTY_PARENS.sub(lambda match: "\n" * match.group().count("\n"), text)
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")).strip()


def has_forbidden_links(text: str) -> bool:
    return _FORBIDDEN.search(text) is not None


def load_sensitive_words(path: Path) -> tuple[str, ...]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError, ValueError):
        raise SensitiveWordsError("Cannot read the sensitive word list") from None
    words: dict[str, str] = {}
    for line in lines:
        term = line.strip()
        if term and not term.startswith("#"):
            words.setdefault(term.casefold(), term)
    return tuple(words.values())


def find_sensitive_words(text: str, words: Sequence[str]) -> tuple[str, ...]:
    """Match vocabulary order; short ASCII codes (1–4 chars) have letter boundaries."""
    matches: dict[str, str] = {}
    for word in words:
        if not word:
            continue
        pattern = re.escape(word)
        if re.fullmatch(r"[A-Za-z0-9]{1,4}", word):
            pattern = rf"(?<![A-Za-z]){pattern}(?![A-Za-z])"
        if re.search(pattern, text, re.IGNORECASE):
            matches.setdefault(word.casefold(), word)
    return tuple(matches.values())
