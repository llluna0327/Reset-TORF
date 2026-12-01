"""M4 public API for evidence analysis and reviewed copy drafts."""

from .analyzer import TweetAnalyzer, format_beijing_time
from .client import LLMClient
from .copywriter import TONE_STYLES, CopyContext, Copywriter
from .desensitizer import (
    find_sensitive_words,
    has_forbidden_links,
    load_sensitive_words,
    strip_urls_and_platform_terms,
)
from .errors import (
    AnalyzerError,
    LLMCallError,
    LLMConfigError,
    LLMOutputParseError,
    SensitiveWordsError,
)
from .golden_eval import GoldenEvalReport, GoldenSample, GoldenSampleResult, evaluate_golden_dataset
from .schemas import AnalysisOutput, CopyDraft, EvidenceItem, RawLLMAnalysis, RawLLMCopy

__all__ = [
    "TONE_STYLES",
    "AnalysisOutput",
    "AnalyzerError",
    "CopyContext",
    "CopyDraft",
    "Copywriter",
    "EvidenceItem",
    "GoldenEvalReport",
    "GoldenSample",
    "GoldenSampleResult",
    "LLMCallError",
    "LLMClient",
    "LLMConfigError",
    "LLMOutputParseError",
    "RawLLMAnalysis",
    "RawLLMCopy",
    "SensitiveWordsError",
    "TweetAnalyzer",
    "evaluate_golden_dataset",
    "find_sensitive_words",
    "format_beijing_time",
    "has_forbidden_links",
    "load_sensitive_words",
    "strip_urls_and_platform_terms",
]
