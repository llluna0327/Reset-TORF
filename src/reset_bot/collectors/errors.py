"""Public collector failures. Messages must never contain browser/network diagnostics."""


class CollectorError(RuntimeError):
    """Base class for collection failures."""


class ProxyUnavailableError(CollectorError):
    """The configured route to X remained unreachable (AC-15)."""


class XAuthRequiredError(CollectorError):
    """Interactive login or challenge resolution is required (AC-16)."""


class XRateLimitError(CollectorError):
    """X is rate limiting or temporarily blocking access."""


class XSelectorError(CollectorError):
    """Automation selectors are missing, empty, or invalid."""


class XScrapeError(CollectorError):
    """Collection failed because of a browser, DOM, or media error."""
