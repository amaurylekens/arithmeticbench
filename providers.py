"""Provider abstractions for arithmeticbench."""
from __future__ import annotations

from typing import Any, Dict, Optional, Protocol

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel


class ProviderError(RuntimeError):
    """Raised when the LLM provider call fails."""


class Provider(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        temperature: Optional[float],
    ) -> tuple[str, Dict[str, Any]]:
        ...


class LangChainProvider:
    """Adapter around LangChain's `init_chat_model` helper."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        *,
        host: Optional[str],
        api_key: Optional[str],
        default_temperature: Optional[float],
        timeout: Optional[float],
        extra_options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._default_temperature = default_temperature
        options: Dict[str, Any] = dict(extra_options or {})
        if host:
            options.setdefault("base_url", host.rstrip("/"))
        if api_key:
            options.setdefault("api_key", api_key)
        if default_temperature is not None:
            options.setdefault("temperature", float(default_temperature))
        if timeout is not None:
            options.setdefault("timeout", float(timeout))
        self._chat_model = self._initialize_chat_model(options)

    def _initialize_chat_model(self, options: Dict[str, Any]) -> BaseChatModel:
        attempt_options = dict(options)
        fallback_keys = ["timeout"]
        while True:
            try:
                return init_chat_model(
                    model=self._model_name,
                    model_provider=self._provider_name,
                    **attempt_options,
                )
            except TypeError as exc:
                removed = False
                for key in fallback_keys:
                    if key in attempt_options:
                        attempt_options.pop(key)
                        removed = True
                        break
                if removed:
                    continue
                raise ProviderError(
                    f"Provider '{self._provider_name}' rejected the supplied options: {exc}"
                ) from exc
            except (ValueError, RuntimeError) as exc:
                raise ProviderError(
                    f"Failed to initialize provider '{self._provider_name}': {exc}"
                ) from exc

    def generate(
        self,
        prompt: str,
        *,
        temperature: Optional[float],
    ) -> tuple[str, Dict[str, Any]]:
        call_kwargs: Dict[str, Any] = {}
        if temperature is not None:
            call_kwargs["temperature"] = float(temperature)
        elif self._default_temperature is not None:
            call_kwargs["temperature"] = float(self._default_temperature)
        try:
            message = self._chat_model.invoke(prompt, **call_kwargs)
        except TypeError:
            temp_value = call_kwargs.pop("temperature", None)
            config_kwargs: Dict[str, Any] = {}
            if temp_value is not None:
                config_kwargs["temperature"] = temp_value
            try:
                message = self._chat_model.invoke(
                    prompt,
                    config=config_kwargs if config_kwargs else None,
                )
            except (ValueError, RuntimeError) as exc:
                raise ProviderError(
                    f"Provider '{self._provider_name}' call failed: {exc}"
                ) from exc
        except (ValueError, RuntimeError) as exc:
            raise ProviderError(
                f"Provider '{self._provider_name}' call failed: {exc}"
            ) from exc
        content = _message_content(message)
        return content, {"response": content}


def _message_content(message: Any) -> str:
    if hasattr(message, "content"):
        content = message.content
    else:
        content = message
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and "text" in part:
                pieces.append(str(part["text"]))
            else:
                pieces.append(str(part))
        return "".join(pieces)
    return str(content)
