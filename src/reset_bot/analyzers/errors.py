"""Public errors deliberately contain no provider responses or filesystem details."""


class AnalyzerError(RuntimeError):
    """Base error for the analysis and copy pipeline."""


class LLMConfigError(AnalyzerError):
    """The model configuration is unavailable or invalid."""


class LLMCallError(AnalyzerError):
    """A model request or media operation failed."""


class LLMOutputParseError(AnalyzerError):
    """The model did not return the required structured output."""


class SensitiveWordsError(AnalyzerError):
    """The custom review vocabulary could not be read."""


def sanitized_error(error: AnalyzerError) -> AnalyzerError:
    """Retain an error category without trusting messages from injected clients."""
    for category, message in (
        (LLMConfigError, "Invalid analysis configuration"),
        (LLMOutputParseError, "The model output failed structured validation"),
        (LLMCallError, "The model operation failed"),
        (SensitiveWordsError, "Cannot read the sensitive word list"),
    ):
        if isinstance(error, category):
            return category(message)
    return AnalyzerError("The analysis operation failed")
