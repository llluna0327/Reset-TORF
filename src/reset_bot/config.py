"""Validated settings with deterministic, side-effect-free environment loading."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    StrictStr,
    field_validator,
    model_validator,
)

ReceiveIdType = Literal["open_id", "user_id", "union_id", "chat_id"]
NonNegativeInt = Annotated[int, Field(ge=0, strict=True)]
PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveFloat = Annotated[float, Field(gt=0)]
_TIME_PATTERN = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")


def _validate_time(value: str) -> str:
    if not _TIME_PATTERN.fullmatch(value):
        raise ValueError("time must be HH:MM between 00:00 and 23:59")
    return value


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", validate_default=True, hide_input_in_errors=True, allow_inf_nan=False
    )


class ProductConfig(ConfigModel):
    display_name: str = Field(min_length=1)
    primary_handle: str = Field(min_length=1)
    backup_handles: list[str] = Field(default_factory=list)
    schedule_times: list[StrictStr] = Field(min_length=1)

    @field_validator("schedule_times")
    @classmethod
    def validate_schedule_times(cls, values: list[str]) -> list[str]:
        return [_validate_time(value) for value in values]


class ProxyConfig(ConfigModel):
    x_proxy: str = ""
    probe_url: str = "https://x.com"
    probe_timeout_sec: PositiveFloat = 3.0
    probe_retries: NonNegativeInt = 3
    feishu_bypass_proxy: bool = True
    xhs_bypass_proxy: bool = True

    @field_validator("x_proxy")
    @classmethod
    def validate_proxy(cls, value: str) -> str:
        if value and not value.startswith(("http://", "https://", "socks5://", "socks5h://")):
            raise ValueError("proxy must use http, https, socks5, or socks5h")
        return value


class BrowserConfig(ConfigModel):
    prefer_chrome_channel: bool = True
    headless: bool = True
    x_profile_dir: str = "data/browser_profiles/x"
    xhs_profile_dir: str = "data/browser_profiles/xhs"


class LLMConfig(ConfigModel):
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    model: str = Field(default="gpt-4o", min_length=1)
    use_proxy: bool = True
    timeout_sec: PositiveFloat = 60.0
    max_retries: NonNegativeInt = 2
    confidence_threshold: float = Field(default=0.75, ge=0, le=1)


class ScheduleConfig(ConfigModel):
    catchup_enabled: bool = True
    catchup_cutoff_hour: int = Field(default=22, ge=0, le=23, strict=True)
    initial_lookback_hours: PositiveInt = 24


class DailySummaryConfig(ConfigModel):
    send_if_single_reset: bool = False
    max_daily_posts: PositiveInt = 2
    summary_slot: StrictStr = "17:00"

    @field_validator("summary_slot")
    @classmethod
    def validate_summary_slot(cls, value: str) -> str:
        return _validate_time(value)


class ContentConfig(ConfigModel):
    sensitive_words_file: str = "config/sensitive_words.example.txt"
    block_publish_on_sensitive_hit: bool = True
    morandi_themes: list[str] = Field(
        default_factory=lambda: ["sage_mist", "slate_linen", "warm_clay"]
    )


class FeishuConfig(ConfigModel):
    enabled: bool = True
    receive_id_type: ReceiveIdType = "open_id"
    card_ttl_eod: bool = True


class PublishConfig(ConfigModel):
    draft_only: bool = True
    selectors_file: str = "config/selectors.yaml"
    min_human_delay_sec: float = Field(default=1.0, ge=0)
    max_human_delay_sec: float = Field(default=2.5, ge=0)

    @model_validator(mode="after")
    def validate_delay_range(self) -> Self:
        if self.min_human_delay_sec > self.max_human_delay_sec:
            raise ValueError("min_human_delay_sec must not exceed max_human_delay_sec")
        return self


class StorageConfig(ConfigModel):
    db_path: str = "data/reset_bot.db"
    output_dir: str = "output"
    media_dir: str = "data/media"
    log_dir: str = "logs"


class SecretsConfig(ConfigModel):
    llm_api_key: SecretStr = SecretStr("")
    feishu_app_id: SecretStr = SecretStr("")
    feishu_app_secret: SecretStr = SecretStr("")
    feishu_receive_id: SecretStr = SecretStr("")


def _default_products() -> dict[str, ProductConfig]:
    return {
        "codex": ProductConfig(
            display_name="Codex (GPT)",
            primary_handle="thsottiaux",
            schedule_times=["08:00", "16:00"],
        ),
        "antigravity": ProductConfig(
            display_name="Antigravity (Gemini)",
            primary_handle="_mohansolo",
            schedule_times=["09:00", "17:00"],
        ),
    }


class AppConfig(ConfigModel):
    timezone: str = "Asia/Shanghai"
    products: dict[str, ProductConfig] = Field(default_factory=_default_products)
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    daily_summary: DailySummaryConfig = Field(default_factory=DailySummaryConfig)
    content: ContentConfig = Field(default_factory=ContentConfig)
    feishu: FeishuConfig = Field(default_factory=FeishuConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)
    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be a valid IANA timezone") from exc
        return value

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        path = Path(relative_or_abs)
        return (path if path.is_absolute() else self._base_dir / path).resolve()

    def redacted_dict(self) -> dict[str, object]:
        """Return JSON-compatible settings, including only masked secret values."""
        known_secrets = sorted(
            {
                value.get_secret_value()
                for name in SecretsConfig.model_fields
                if (value := getattr(self.secrets, name)).get_secret_value()
            },
            key=len,
            reverse=True,
        )

        def redact(value: object) -> object:
            if isinstance(value, str):
                for secret in known_secrets:
                    value = value.replace(secret, "**********")
            elif isinstance(value, list):
                return [redact(item) for item in value]
            elif isinstance(value, dict):
                return {redact(key): redact(item) for key, item in value.items()}
            return value

        return {key: redact(value) for key, value in self.model_dump(mode="json").items()}


class ConfigLoadError(ValueError):
    """A settings file could not be loaded safely."""


def load_config(
    config_path: Path | None = None,
    env_path: Path | None = None,
    *,
    base_dir: Path | None = None,
) -> AppConfig:
    """Load YAML, then config/.env, then process environment (highest priority).

    The working directory is the project root unless base_dir is provided.
    Relative input paths and all runtime paths use that root. With no explicit
    config path, prefer config/config.yaml and fall back to the shipped example.
    Dotenv interpolation is disabled to avoid implicit environment expansion.
    Blank non-secret overrides are ignored, except X_PROXY_URL can clear a proxy.
    No directories are created and os.environ is never mutated.
    """
    root = (base_dir if base_dir is not None else Path.cwd()).resolve()

    def rooted(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    yaml_path = rooted(config_path) if config_path is not None else root / "config/config.yaml"
    if config_path is None and not yaml_path.exists():
        yaml_path = root / "config/config.example.yaml"
    dotenv_path = rooted(env_path) if env_path is not None else root / "config/.env"
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError):
        # Parser and filesystem errors can include secrets or personal paths.
        raise ConfigLoadError("Cannot read configuration YAML; check its path and syntax") from None
    if not isinstance(data, dict):
        raise ConfigLoadError("Configuration YAML must contain a mapping")
    if "secrets" in data:
        raise ConfigLoadError("Store secrets in the environment or .env, not in YAML")

    environment: dict[str, str] = {}
    if dotenv_path.exists() or env_path is not None:
        try:
            # Reading explicitly makes missing/unreadable files fail predictably.
            with dotenv_path.open(encoding="utf-8-sig") as stream:
                environment = {
                    key: value
                    for key, value in dotenv_values(stream=stream, interpolate=False).items()
                    if value is not None
                }
        except (OSError, UnicodeError):
            raise ConfigLoadError(
                "Cannot read environment file; check its path and encoding"
            ) from None
    environment.update(os.environ)

    for variable, section, field in (
        ("LLM_BASE_URL", "llm", "base_url"),
        ("LLM_MODEL", "llm", "model"),
        ("X_PROXY_URL", "proxy", "x_proxy"),
        ("FEISHU_RECEIVE_ID_TYPE", "feishu", "receive_id_type"),
    ):
        if variable in environment:
            value = environment[variable]
            if variable != "X_PROXY_URL" and not value.strip():
                continue
            target = data.setdefault(section, {})
            if not isinstance(target, dict):
                raise ConfigLoadError("Configuration sections must contain mappings")
            target[field] = value
    data["secrets"] = {
        field: environment.get(field.upper(), "") for field in SecretsConfig.model_fields
    }
    config = AppConfig.model_validate(data)
    config._base_dir = root
    return config
