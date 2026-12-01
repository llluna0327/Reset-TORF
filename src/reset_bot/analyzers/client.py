"""Bounded, offline-testable OpenAI-compatible requests and safe inline media."""

from __future__ import annotations

import base64
import copy
import io
import re
import time
import warnings
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, Self, TypeVar

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from PIL import Image
from pydantic import BaseModel, ValidationError

from reset_bot.config import AppConfig

from .errors import LLMCallError, LLMConfigError, LLMOutputParseError

MAX_IMAGE_BYTES = 15 * 1024 * 1024
_Model = TypeVar("_Model", bound=BaseModel)


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Make nested objects, including definitions, compatible with strict output."""
    schema = copy.deepcopy(model.model_json_schema())

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(schema)
    return schema


def extract_json_object(text: str) -> str:
    """Extract the first balanced object, respecting quoted braces and escapes."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise LLMOutputParseError("The model returned no JSON object") from None
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise LLMOutputParseError("The model returned incomplete JSON") from None


class LLMClient:
    """Owns its HTTP client; use a context manager or close() after use.

    A supplied transport or OpenAI-compatible client_factory is a deliberate test
    override and may use an empty key. SDK retries are disabled. Up to two format
    downgrades are independent of the transient/parse retry budget, bounding each
    request to 3 + max_retries calls. With zero retries, exactly one call is allowed.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        client_factory: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._transport = transport
        self._factory = client_factory or OpenAI
        self._fixture_override = transport is not None or client_factory is not None
        self._sleep = sleep_fn
        self._http: httpx.Client | None = None
        self._client: Any = None
        self._preferred_tier = 0

    def _connect(self) -> Any:
        if self._client is not None:
            return self._client
        key = self.config.secrets.llm_api_key.get_secret_value().strip()
        if not key and not self._fixture_override:
            raise LLMConfigError("An LLM API key is required") from None
        proxy = self.config.proxy.x_proxy if self.config.llm.use_proxy else None
        try:
            self._http = httpx.Client(
                proxy=proxy or None,
                trust_env=False,
                timeout=self.config.llm.timeout_sec,
                transport=self._transport,
                # An explicit test transport must also intercept proxy routes.
                mounts={"all://": self._transport} if self._transport is not None else None,
            )
            self._client = self._factory(
                api_key=key or "offline-fixture-key",
                base_url=self.config.llm.base_url,
                timeout=self.config.llm.timeout_sec,
                max_retries=0,
                http_client=self._http,
            )
        except Exception:  # noqa: BLE001 -- provider initialization can contain credentials
            if self._http is not None:
                with suppress(Exception):
                    self._http.close()
                self._http = None
            raise LLMConfigError("Cannot initialize the LLM client") from None
        return self._client

    def image_part(self, media_path: str | Path) -> dict[str, Any]:
        """Load only verified raster images contained in the configured media root."""
        try:
            root = self.config.resolve_path(self.config.storage.media_dir)
            path = Path(media_path)
            path = (path if path.is_absolute() else root / path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("invalid media")
            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("oversized media")
            with path.open("rb") as stream:
                data = stream.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError("oversized media")
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                mime, expected = "image/png", "PNG"
            elif data.startswith(b"\xff\xd8\xff"):
                mime, expected = "image/jpeg", "JPEG"
            elif data.startswith((b"GIF87a", b"GIF89a")):
                mime, expected = "image/gif", "GIF"
            elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
                mime, expected = "image/webp", "WEBP"
            else:
                raise ValueError("unsupported media")
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as picture:
                    if picture.format != expected:
                        raise ValueError("invalid media format")
                    picture.verify()
            encoded = base64.b64encode(data).decode("ascii")
            return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        except Exception:  # noqa: BLE001 -- Pillow and filesystem errors can contain paths
            raise LLMCallError("Cannot load a supported image within the media directory") from None

    def request(
        self, model: type[_Model], messages: list[dict[str, Any]], *, name: str | None = None
    ) -> _Model:
        client = self._connect()
        tier = self._preferred_tier
        retries = 0
        while True:
            try:
                kwargs: dict[str, Any] = {}
                if tier == 0:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": name or model.__name__,
                            "schema": strict_json_schema(model),
                            "strict": True,
                        },
                    }
                elif tier == 1:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(
                    model=self.config.llm.model, messages=messages, **kwargs
                )
                content = response.choices[0].message.content
                if not isinstance(content, str):
                    raise LLMOutputParseError("The model returned no text")
                parsed = model.model_validate_json(extract_json_object(content))
                self._preferred_tier = tier
                return parsed
            except (ValidationError, LLMOutputParseError, IndexError):
                failure = LLMOutputParseError("The model output failed structured validation")
            except APIStatusError as exc:
                failure = LLMCallError("The model request was rejected")
                if exc.status_code in (400, 422) and tier < 2 and self.config.llm.max_retries > 0:
                    tier += 1
                    continue
                if exc.status_code != 429 and exc.status_code < 500:
                    raise failure from None
            except (APIConnectionError, APITimeoutError, httpx.TransportError):
                failure = LLMCallError("The model request could not be completed")
            except Exception:  # noqa: BLE001 -- injected providers may raise arbitrary errors
                raise LLMCallError("The model request could not be completed") from None
            if retries >= self.config.llm.max_retries:
                raise failure from None
            try:
                self._sleep(min(2**retries, 4))
            except Exception:  # noqa: BLE001 -- never expose injected callback details
                raise LLMCallError("The model retry could not be completed") from None
            retries += 1

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.close()
            if self._http is not None:
                self._http.close()
        except Exception:  # noqa: BLE001 -- provider cleanup can contain connection details
            raise LLMCallError("Cannot close the LLM client") from None
        finally:
            self._client = None
            self._http = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
