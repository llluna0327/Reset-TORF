from __future__ import annotations

import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr, ValidationError

from reset_bot import __version__
from reset_bot.cli import main
from reset_bot.config import AppConfig, ConfigLoadError, load_config
from reset_bot.logging_utils import SecretRedactingFilter, setup_logging

ROOT = Path(__file__).resolve().parents[1]
ENV_VARIABLES = (
    "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "X_PROXY_URL", "FEISHU_APP_ID",
    "FEISHU_APP_SECRET", "FEISHU_RECEIVE_ID", "FEISHU_RECEIVE_ID_TYPE",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def empty_env(tmp_path: Path) -> Path:
    path = tmp_path / "empty.env"
    path.write_text("", encoding="utf-8")
    return path


@pytest.fixture
def example() -> dict:
    return yaml.safe_load((ROOT / "config/config.example.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def isolated_logger():
    logger = logging.getLogger("reset_bot")
    original_handlers = logger.handlers[:]
    original_level = logger.level
    original_propagate = logger.propagate
    logger.handlers = []
    yield logger
    for handler in logger.handlers:
        handler.close()
    logger.handlers = original_handlers
    logger.setLevel(original_level)
    logger.propagate = original_propagate


def test_example_matches_defaults_and_version(empty_env: Path, example: dict) -> None:
    config = load_config(Path("config/config.example.yaml"), empty_env, base_dir=ROOT)
    assert __version__ == "0.1.0"
    assert config.model_dump(exclude={"secrets"}) == example
    assert AppConfig().model_dump(exclude={"secrets"}) == example
    assert config.products["codex"].schedule_times == ["08:00", "16:00"]
    assert config.products["antigravity"].primary_handle == "_mohansolo"
    assert config.publish.draft_only is True


def test_env_overrides_and_process_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = tmp_path / "settings.env"
    values = {
        "LLM_API_KEY": "fixture_llm_secret",
        "LLM_BASE_URL": "https://fixture.invalid/v1",
        "LLM_MODEL": "dotenv-model",
        "X_PROXY_URL": "socks5://127.0.0.1:7891",
        "FEISHU_APP_ID": "fixture_app_id",
        "FEISHU_APP_SECRET": "fixture_app_secret",
        "FEISHU_RECEIVE_ID": "fixture_receive_id",
        "FEISHU_RECEIVE_ID_TYPE": "chat_id",
    }
    dotenv.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()), encoding="utf-8"
    )
    monkeypatch.setenv("LLM_MODEL", "process-model")
    monkeypatch.setenv("LLM_API_KEY", "process-secret")
    monkeypatch.setenv("X_PROXY_URL", "")
    before = dict(os.environ)
    config = load_config(env_path=dotenv, base_dir=ROOT)
    assert dict(os.environ) == before
    assert config.llm.base_url == values["LLM_BASE_URL"]
    assert config.llm.model == "process-model"
    assert config.proxy.x_proxy == ""
    assert config.feishu.receive_id_type == "chat_id"
    assert config.secrets.llm_api_key.get_secret_value() == "process-secret"
    for field in ("feishu_app_id", "feishu_app_secret", "feishu_receive_id"):
        assert getattr(config.secrets, field).get_secret_value() == values[field.upper()]


@pytest.mark.parametrize("source", ["dotenv", "process"])
@pytest.mark.parametrize("blank", ["", " \t "])
def test_blank_overrides_preserve_yaml_and_empty_proxy_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, blank: str
) -> None:
    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text(
        "llm:\n  base_url: https://yaml.invalid/v1\n  model: yaml-model\n"
        "feishu:\n  receive_id_type: chat_id\n"
        "proxy:\n  x_proxy: http://127.0.0.1:7890\n",
        encoding="utf-8",
    )
    dotenv = tmp_path / "settings.env"
    variables = ("LLM_BASE_URL", "LLM_MODEL", "FEISHU_RECEIVE_ID_TYPE")
    if source == "dotenv":
        # Quoting keeps whitespace intact for dotenv parsing; empty values stay bare.
        dotenv_value = f'"{blank}"' if blank else ""
        dotenv.write_text(
            "".join(f"{name}={dotenv_value}\n" for name in variables) + 'X_PROXY_URL=""\n',
            encoding="utf-8",
        )
    else:
        dotenv.write_text("", encoding="utf-8")
        for name in variables:
            monkeypatch.setenv(name, blank)
        monkeypatch.setenv("X_PROXY_URL", "")

    config = load_config(yaml_path, dotenv, base_dir=tmp_path)
    assert config.llm.base_url == "https://yaml.invalid/v1"
    assert config.llm.model == "yaml-model"
    assert config.feishu.receive_id_type == "chat_id"
    assert config.proxy.x_proxy == ""


def test_dotenv_interpolation_is_explicitly_disabled(tmp_path: Path) -> None:
    env = tmp_path / "settings.env"
    env.write_text("LLM_API_KEY=${UNDEFINED}\nLLM_MODEL\n", encoding="utf-8")
    config = load_config(env_path=env, base_dir=ROOT)
    assert config.secrets.llm_api_key.get_secret_value() == "${UNDEFINED}"
    assert config.llm.model == "gpt-4o"


def test_default_files_and_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "config.example.yaml").write_text("llm:\n  model: example-model\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_config().llm.model == "example-model"
    (folder / "config.yaml").write_text("llm:\n  model: local-model\n", encoding="utf-8")
    (folder / ".env").write_text("LLM_MODEL=env-model\n", encoding="utf-8")
    config = load_config(Path("config/config.yaml"), Path("config/.env"))
    assert config.llm.model == "env-model"
    assert config.base_dir == tmp_path.resolve()
    assert config.resolve_path("data/reset_bot.db") == tmp_path / "data/reset_bot.db"
    assert config.resolve_path(Path("output")) == tmp_path / "output"
    absolute = tmp_path / "absolute.txt"
    assert config.resolve_path(absolute) == absolute
    assert not (tmp_path / "data").exists()


def test_relative_config_uses_explicit_root(tmp_path: Path, empty_env: Path) -> None:
    config_file = tmp_path / "settings.yaml"
    config_file.write_text("timezone: UTC\n", encoding="utf-8")
    config = load_config(Path("settings.yaml"), empty_env, base_dir=tmp_path)
    assert config.timezone == "UTC"
    assert config.resolve_path("logs") == tmp_path / "logs"


@pytest.mark.parametrize("value", ["25:00", "24:00", "08:60", "8:00", "08:0", "08:00:00",
                                      " 08:00", "08:00\n", "０８:００", "", 800, None])
@pytest.mark.parametrize("target", ["product", "summary"])
def test_strict_time_validation(example: dict, value: object, target: str) -> None:
    if target == "product":
        example["products"]["codex"]["schedule_times"] = [value]
    else:
        example["daily_summary"]["summary_slot"] = value
    with pytest.raises(ValidationError, match="schedule_times|summary_slot"):
        AppConfig.model_validate(example)


@pytest.mark.parametrize("value", ["00:00", "09:07", "23:59"])
def test_time_boundaries(example: dict, value: str) -> None:
    example["products"]["codex"]["schedule_times"] = [value]
    example["daily_summary"]["summary_slot"] = value
    assert AppConfig.model_validate(example).daily_summary.summary_slot == value


@pytest.mark.parametrize("section,field,value", [
    (None, "timezone", "Invalid/Timezone"),
    (None, "timezone", ""),
    (None, "timezone", "../UTC"),
    ("schedule", "catchup_cutoff_hour", -1),
    ("schedule", "catchup_cutoff_hour", 24),
    ("schedule", "catchup_cutoff_hour", 1.5),
    ("schedule", "catchup_cutoff_hour", True),
    ("llm", "confidence_threshold", -0.01),
    ("llm", "confidence_threshold", 1.01),
    ("llm", "confidence_threshold", float("nan")),
    ("llm", "confidence_threshold", float("inf")),
    ("publish", "min_human_delay_sec", -0.01),
    ("publish", "max_human_delay_sec", -0.01),
    ("publish", "min_human_delay_sec", 3.0),
    ("publish", "max_human_delay_sec", float("inf")),
    ("feishu", "receive_id_type", "email"),
    ("feishu", "receive_id_type", "OPEN_ID"),
    ("proxy", "x_proxy", "ftp://localhost:7890"),
    ("proxy", "x_proxy", "localhost:7890"),
    ("proxy", "x_proxy", " http://localhost:7890"),
    ("proxy", "probe_timeout_sec", 0),
    ("proxy", "probe_retries", -1),
    ("llm", "timeout_sec", 0),
    ("llm", "max_retries", -1),
    ("schedule", "initial_lookback_hours", 0),
    ("daily_summary", "max_daily_posts", 0),
])
def test_invalid_settings(example: dict, section: str | None, field: str, value: object) -> None:
    target = example if section is None else example[section]
    target[field] = value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(example)


@pytest.mark.parametrize("receive_type", ["open_id", "user_id", "union_id", "chat_id"])
def test_receive_id_types(example: dict, receive_type: str) -> None:
    example["feishu"]["receive_id_type"] = receive_type
    assert AppConfig.model_validate(example).feishu.receive_id_type == receive_type


@pytest.mark.parametrize("prefix", ["http://", "https://", "socks5://", "socks5h://", ""])
def test_proxy_schemes(example: dict, prefix: str) -> None:
    proxy = prefix + "127.0.0.1:7890" if prefix else ""
    example["proxy"]["x_proxy"] = proxy
    assert AppConfig.model_validate(example).proxy.x_proxy == proxy


@pytest.mark.parametrize("cutoff,confidence,delay", [(0, 0.0, 0.0), (23, 1.0, 2.5)])
def test_numeric_boundaries(example: dict, cutoff: int, confidence: float, delay: float) -> None:
    example["schedule"]["catchup_cutoff_hour"] = cutoff
    example["llm"]["confidence_threshold"] = confidence
    example["publish"].update(min_human_delay_sec=delay, max_human_delay_sec=delay)
    config = AppConfig.model_validate(example)
    assert config.schedule.catchup_cutoff_hour == cutoff


def test_unknown_fields_are_rejected(example: dict) -> None:
    example["llm"]["typo"] = True
    with pytest.raises(ValidationError, match="Extra inputs"):
        AppConfig.model_validate(example)


def test_defaults_are_not_shared() -> None:
    first, second = AppConfig(), AppConfig()
    first.products["codex"].backup_handles.append("fixture")
    first.content.morandi_themes.append("fixture")
    assert second.products["codex"].backup_handles == []
    assert "fixture" not in second.content.morandi_themes


def test_secrets_repr_json_and_redacted_dict(example: dict) -> None:
    values = {name.lower(): f"fixture-private-{name}" for name in (
        "LLM_API_KEY", "FEISHU_APP_ID", "FEISHU_APP_SECRET", "FEISHU_RECEIVE_ID"
    )}
    example["secrets"] = values
    config = AppConfig.model_validate(example)
    for field, value in values.items():
        assert isinstance(getattr(config.secrets, field), SecretStr)
        for output in (repr(config), str(config), config.model_dump_json(),
                       json.dumps(config.redacted_dict())):
            assert value not in output
    assert set(config.redacted_dict()["secrets"].values()) == {"**********"}


def test_validation_error_does_not_echo_inputs(example: dict) -> None:
    sentinel = "private-invalid-proxy-value"
    example["proxy"]["x_proxy"] = sentinel
    with pytest.raises(ValidationError) as error:
        AppConfig.model_validate(example)
    assert sentinel not in str(error.value)


def test_redacted_dict_masks_secrets_repeated_in_other_fields(example: dict) -> None:
    secret = "fixture-repeated-private-value"
    example["secrets"] = {"llm_api_key": secret}
    example["llm"]["base_url"] = "https://fixture.invalid/v1?token=" + secret
    example["content"]["morandi_themes"] = [secret]
    config = AppConfig.model_validate(example)
    assert secret not in json.dumps(config.redacted_dict())
    assert config.secrets.llm_api_key.get_secret_value() == secret
    assert secret in config.llm.base_url


@pytest.mark.parametrize("text", ["[invalid_yaml: [", "[]", "null", "secrets: {}"])
def test_invalid_yaml_is_safe(tmp_path: Path, empty_env: Path, text: str) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigLoadError) as error:
        load_config(path, empty_env)
    assert text not in str(error.value)
    assert str(path) not in str(error.value)


def test_missing_explicit_files_fail_safely(tmp_path: Path, empty_env: Path) -> None:
    with pytest.raises(ConfigLoadError):
        load_config(tmp_path / "missing.yaml", empty_env)
    with pytest.raises(ConfigLoadError):
        load_config(env_path=tmp_path / "missing.env", base_dir=ROOT)


def test_env_override_rejects_malformed_yaml_section(
    tmp_path: Path, empty_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text("llm: []\n", encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL", "test")
    with pytest.raises(ConfigLoadError):
        load_config(path, empty_env)


def test_filter_redacts_format_arguments_and_exception() -> None:
    secret = "private-known-value"
    token = "sk-" + "A" * 24
    record = logging.LogRecord("test", logging.INFO, "", 1, "value=%s token=%s",
                               (secret, token), None)
    record.exc_text = f"RuntimeError: {secret}"
    record.stack_info = f"Stack: {token}"
    assert SecretRedactingFilter([secret]).filter(record)
    output = logging.Formatter().format(record)
    assert secret not in output
    assert token not in output
    assert "[REDACTED]" in output


def test_logging_console_file_children_and_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isolated_logger: logging.Logger
) -> None:
    known = "known-private-value"
    tokens = ["sk-" + "A" * 24, "cli_" + "b" * 12, "ou_" + "c" * 16,
              "oc_" + "d" * 16, "opaque-bearer-value"]
    logger = setup_logging(tmp_path, secrets=[known, ""])
    file_handlers = [handler for handler in logger.handlers
                     if isinstance(handler, RotatingFileHandler)]
    assert len(file_handlers) == 1
    assert file_handlers[0].maxBytes == 5 * 1024 * 1024
    assert file_handlers[0].backupCount == 5
    child = logging.getLogger("reset_bot.worker")
    child.info("known=%(secret)s tokens=%(tokens)s", {
        "secret": known, "tokens": " ".join(tokens[:-1]) + " Bearer " + tokens[-1]
    })
    try:
        raise ValueError(known)
    except ValueError:
        logger.exception("Operation failed: %s", known)
    output = capsys.readouterr().err + (tmp_path / "reset_bot.log").read_text(encoding="utf-8")
    assert "Traceback" in output
    for value in [known, *tokens]:
        assert value not in output
    assert "[REDACTED]" in output


def test_logging_setup_is_idempotent(
    capsys: pytest.CaptureFixture[str], isolated_logger: logging.Logger
) -> None:
    setup_logging()
    logger = setup_logging()
    assert len(logger.handlers) == 1
    logger.info("One message")
    assert capsys.readouterr().err.count("One message") == 1


def test_cli_validates_without_printing_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], empty_env: Path
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "private-cli-value")
    monkeypatch.setattr("sys.argv", ["reset-bot", "--base-dir", str(ROOT), "--env", str(empty_env)])
    assert main() == 0
    assert "private-cli-value" not in capsys.readouterr().out
    monkeypatch.setenv("X_PROXY_URL", "private-cli-value")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "private-cli-value" not in capsys.readouterr().err
