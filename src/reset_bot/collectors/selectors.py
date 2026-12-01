"""Load selector groups without activating unfinished automation sections."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias, overload

import yaml

from .errors import XSelectorError

SelectorSection: TypeAlias = dict[str, dict[str, str]]
SelectorDocument: TypeAlias = dict[str, SelectorSection]

# A registry keeps validation independent of the consumers and extensible for M7.
REQUIRED_SELECTORS: dict[str, dict[str, tuple[str, ...]]] = {
    "x": {
        "login": (
            "username_input",
            "password_input",
            "submit_button",
            "authenticated_marker",
            "wall",
        ),
        "timeline": (
            "post",
            "post_text",
            "timestamp",
            "permalink",
            "media",
            "social_context",
            "author",
            "profile_name",
            "reply_context",
            "empty",
        ),
        "status": ("challenge", "rate_limit", "error"),
    },
    "xhs": {
        "login": ("qr_code", "authenticated_marker"),
        "editor": (
            "image_upload_input",
            "title_input",
            "body_input",
            "save_draft_button",
            "publish_button",
        ),
        "confirmation": ("draft_saved", "publish_success"),
    },
}


@overload
def load_selectors(path: Path, *, section: str) -> SelectorSection: ...


@overload
def load_selectors(path: Path, *, section: None = None) -> SelectorDocument: ...


def load_selectors(path: Path, *, section: str | None = None) -> SelectorSection | SelectorDocument:
    """With no section, read placeholders; a named section must be automation-ready."""
    try:
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError):
        raise XSelectorError("Cannot read selectors YAML; check its path and syntax") from None
    if not isinstance(raw, dict):
        raise XSelectorError("Selectors YAML must contain a mapping")
    document: SelectorDocument = {}
    for name, groups in raw.items():
        if not isinstance(name, str) or not isinstance(groups, dict):
            raise XSelectorError("Selector sections must contain named groups")
        document[name] = {}
        for group, leaves in groups.items():
            if not isinstance(group, str) or not isinstance(leaves, dict):
                raise XSelectorError("Selector groups must contain named strings")
            document[name][group] = {}
            for key, value in leaves.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise XSelectorError("Selectors must be strings")
                document[name][group][key] = value.strip()
    if section is None:
        return document
    if section not in REQUIRED_SELECTORS or section not in document:
        raise XSelectorError("Requested selector section is missing or unsupported")
    selected = document[section]
    for group, keys in REQUIRED_SELECTORS[section].items():
        if any(not selected.get(group, {}).get(key) for key in keys):
            raise XSelectorError("Required automation selector is missing or empty")
    if any(not value for group in selected.values() for value in group.values()):
        raise XSelectorError("Automation sections cannot contain empty selectors")
    return selected
