"""Stdlib-only repository privacy checks. Output never includes matched content.

Usage: python scripts/privacy_guard.py --staged | --all-tracked | --paths FILE ...
Only content lines in tests/fixtures/** may opt out with # privacy-guard: allow.
File/path restrictions cannot be opted out of. Git modes use repository-relative
paths; --staged always reads the index, even if the working copy is different.
"""

from __future__ import annotations

import argparse
import codecs
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence

_CONTENT_RULES = (
    ("api-key.openai-anthropic", re.compile(r"sk-[A-Za-z0-9_-]{16,}")),
    ("api-key.google", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("api-key.github", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("api-key.github-pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("api-key.slack", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("feishu.app-id", re.compile(r"cli_[a-f0-9]{12,}")),
    ("feishu.open-id", re.compile(r"ou_[a-f0-9]{16,}")),
    ("feishu.chat-id", re.compile(r"oc_[a-f0-9]{16,}")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
)
_HOME_PATTERN = re.compile(
    r"(?:[A-Za-z]:[\\/]Users[\\/]|/[U]sers/|/[h]ome/)(?P<user>[^\\/\s\"']+)",
    re.IGNORECASE,
)
_APP_SECRET_PATTERN = re.compile(
    r"\bFEISHU_APP_SECRET\s*=\s*(?P<value>\"[^\"]*\"|'[^']*'|[^#\r\n]*)",
    re.IGNORECASE,
)
_ALLOW_MARKER = re.compile(r"# privacy-guard: allow\s*$")
_PLACEHOLDER_USERS = {"example", "your_user", "username", "your_username", "user"}
_PLACEHOLDER_SECRETS = {
    "example", "placeholder", "replace_me", "changeme", "your_feishu_app_secret",
    "your_app_secret", "your_secret",
}


@dataclass(frozen=True)
class Finding:
    file: str
    line: int | None
    rule: str
    preview: str = "[REDACTED]"


class GuardError(RuntimeError):
    """An operational failure with a deliberately secret-free message."""


class GuardArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's default error includes unknown arguments verbatim.
        print(json.dumps({
            "findings": [],
            "errors": ["Invalid arguments; use --help for supported privacy guard modes."],
        }))
        self.exit(2)


def _placeholder_user(value: str) -> bool:
    return value.casefold() in _PLACEHOLDER_USERS or (
        value.startswith("<") and value.endswith(">")
    )


def _secret_assignment_is_real(value: str) -> bool:
    value = value.strip().strip("\"'").strip()
    if not value or value.casefold() in _PLACEHOLDER_SECRETS:
        return False
    return not (
        (value.startswith("<") and value.endswith(">"))
        or re.fullmatch(r"\$\{[A-Z_][A-Z0-9_]*\}", value)
    )


def _safe_filename(path: str | Path) -> str:
    """A filename itself can contain a token or an absolute personal home path."""
    value = str(path)
    for _, pattern in _CONTENT_RULES:
        value = pattern.sub("[REDACTED]", value)
    value = _HOME_PATTERN.sub("[REDACTED-HOME]", value)
    value = _APP_SECRET_PATTERN.sub("[REDACTED]", value)
    return value.replace("\\", "/")


def forbidden_path_rule(path: str | Path) -> str | None:
    """Check portable path components, including Windows separators on POSIX."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    parts = tuple(part.casefold() for part in parts)
    if not parts:
        return None
    name = parts[-1]
    if name == "prd.md" or fnmatch.fnmatchcase(name, "prd_*.md"):
        return "path.prd"
    if (name == ".env" or name.startswith(".env.")) and not name.endswith(".example"):
        return "path.env"
    if len(parts) >= 2 and parts[-2:] in (
        ("config", "config.yaml"), ("config", "sensitive_words.txt")
    ):
        return "path.local-config"
    if any(part in {"data", "output", "logs", "browser_profiles"} for part in parts[:-1]):
        return "path.runtime"
    if PurePosixPath(name).suffix in {".db", ".sqlite", ".sqlite3", ".pem", ".key"}:
        return "path.private-artifact"
    if fnmatch.fnmatchcase(name, "*cookie*.json"):
        return "path.cookies"
    return None


def _is_test_fixture(path: str | Path) -> bool:
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    return len(parts) > 2 and parts[:2] == ("tests", "fixtures") and ".." not in parts


def scan_text(path: str | Path, content: str) -> list[Finding]:
    findings: list[Finding] = []
    display = _safe_filename(path)
    fixture = _is_test_fixture(path)
    for number, line in enumerate(content.splitlines(), start=1):
        if fixture and _ALLOW_MARKER.search(line):
            continue
        rules = [rule for rule, pattern in _CONTENT_RULES if pattern.search(line)]
        if any(
            not _placeholder_user(match.group("user"))
            for match in _HOME_PATTERN.finditer(line)
        ):
            rules.append("personal-home-path")
        if any(
            _secret_assignment_is_real(match.group("value"))
            for match in _APP_SECRET_PATTERN.finditer(line)
        ):
            rules.append("feishu.app-secret")
        # Never include source excerpts, even if another secret shares this line.
        findings.extend(Finding(display, number, rule) for rule in rules)
    return findings


def _decode_text(content: bytes) -> str | None:
    try:
        if content.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            decoded = content.decode("utf-32")
        elif content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            decoded = content.decode("utf-16")
        else:
            if b"\x00" in content:
                return None
            decoded = content.decode("utf-8-sig")
        return None if "\x00" in decoded else decoded
    except UnicodeError:
        return None


def scan_bytes(path: str | Path, content: bytes) -> list[Finding]:
    findings = []
    if rule := forbidden_path_rule(path):
        findings.append(Finding(_safe_filename(path), None, rule))
    decoded = _decode_text(content)
    if decoded is not None:
        findings.extend(scan_text(path, decoded))
    return findings


def find_git() -> str:
    if executable := shutil.which("git"):
        return executable
    if os.name == "nt":
        fallback = Path(r"C:\Program Files\Git\cmd\git.exe")
        if fallback.is_file():
            return str(fallback)
    raise GuardError("Git is unavailable; use --paths to check files directly.")


def _git(executable: str, root: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(
            [executable, *args], cwd=root, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False,
        )
    except OSError:
        raise GuardError("Could not execute Git.") from None
    if result.returncode:
        # Git's stderr may include a sensitive path or content: never echo it.
        raise GuardError("Git inspection failed; check the repository and index.")
    return result.stdout


def _read_file(path: Path) -> bytes:
    try:
        # Inspect symlink target text, not arbitrary files outside the repository.
        return os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
    except OSError:
        raise GuardError("A requested file could not be read.") from None


def _relative_display(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def inspect_git(mode: str, cwd: Path) -> list[Finding]:
    executable = find_git()
    root = Path(os.fsdecode(_git(executable, cwd, "rev-parse", "--show-toplevel")).strip())
    if mode == "staged":
        paths = _git(
            executable, root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"
        )
    else:
        paths = _git(executable, root, "ls-files", "-z")
    findings = []
    for raw_path in paths.split(b"\x00"):
        if not raw_path:
            continue
        path = os.fsdecode(raw_path)
        content = (
            _git(executable, root, "show", f":{path}")
            if mode == "staged" else _read_file(root / path)
        )
        findings.extend(scan_bytes(path, content))
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = GuardArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="Inspect added/changed index blobs")
    mode.add_argument("--all-tracked", action="store_true", help="Inspect tracked working files")
    mode.add_argument("--paths", nargs="+", type=Path, help="Inspect explicit files without Git")
    args = parser.parse_args(argv)
    try:
        root = Path.cwd()
        if args.paths is not None:
            findings = []
            for path in args.paths:
                # abspath normalizes '..' without following filesystem symlinks.
                absolute = Path(os.path.abspath(path))
                display = _relative_display(absolute, root)
                findings.extend(scan_bytes(display, _read_file(absolute)))
        else:
            findings = inspect_git("staged" if args.staged else "all-tracked", root)
    except GuardError as exc:
        print(json.dumps({"findings": [], "errors": [str(exc)]}))
        return 2
    print(json.dumps({"findings": [asdict(item) for item in findings], "errors": []}))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
