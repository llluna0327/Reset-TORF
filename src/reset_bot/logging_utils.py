"""Application logging that masks credentials in messages and tracebacks."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path

_TOKEN_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]+|cli_[A-Za-z0-9_-]+|ou_[A-Za-z0-9_-]+|oc_[A-Za-z0-9_-]+"
    r"|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,})\b|\bBearer\s+[^\s\"'<>]+",
    re.IGNORECASE,
)
_REDACTED = "[REDACTED]"


class SecretRedactingFilter(logging.Filter):
    def __init__(self, secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(sorted({value for value in secrets if value}, key=len, reverse=True))

    def _redact(self, value: str) -> str:
        for secret in self._secrets:
            value = value.replace(secret, _REDACTED)
        return _TOKEN_PATTERN.sub(_REDACTED, value)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = self._redact(record.getMessage())
        except Exception:
            # A failing __str__ or bad format must not expose the raw log arguments.
            record.msg = "[REDACTED: unformattable log message]"
        record.args = ()
        if record.exc_info:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        if record.stack_info:
            record.stack_info = self._redact(record.stack_info)
        return True


def setup_logging(
    log_dir: Path | None = None, level: str = "INFO", secrets: Sequence[str] = ()
) -> logging.Logger:
    """Configure the reset_bot logger; repeated calls replace only owned handlers.

    Filters live on handlers so descendant loggers are protected as well.
    Propagation is disabled to avoid duplicate, unfiltered root output.
    """
    logger = logging.getLogger("reset_bot")
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_reset_bot_owned", False):
            logger.removeHandler(handler)
            handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            log_dir / "reset_bot.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        ))
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter(secrets))
        handler._reset_bot_owned = True
        logger.addHandler(handler)
    return logger
