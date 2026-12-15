"""Interactive provider setup wizard.

Launched by the CLI when no configured provider is reachable and local
model-server discovery finds nothing. Walks the user through choosing
an Ollama endpoint, an OpenAI-compatible endpoint, or a local GGUF
file, probes for models where possible, and persists the choice as
mcpeanut user settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from peanut_logging import get_logger

from .config import (
    LOCAL_DISCOVERY_ENDPOINTS,
    LOCAL_DISCOVERY_TIMEOUT,
    set_user_setting,
    unset_user_setting,
)
from .local_discovery import probe_ollama, probe_openai

_logger = get_logger("provider_wizard")


@dataclass(frozen=True, slots=True)
class WizardResult:
    provider: str
    model: str
    base_url: str | None = None


def _default_endpoint(provider: str) -> str:
    """Pick a sensible default endpoint for a wizard choice."""

    if provider == "ollama":
        for entry in LOCAL_DISCOVERY_ENDPOINTS:
            if entry.get("protocol") == "ollama":
                return entry["url"]
        return "http://127.0.0.1:11434"
    for entry in LOCAL_DISCOVERY_ENDPOINTS:
        if entry.get("label") == "llama-cpp-server":
            return entry["url"]
    for entry in LOCAL_DISCOVERY_ENDPOINTS:
        if entry.get("protocol") in ("openai", "auto"):
            return entry["url"]
    return "http://127.0.0.1:8080"


def _validate_url(value: str) -> bool:
    stripped = value.strip()
    try:
        parsed = urlparse(stripped)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def _persist(result: WizardResult, print_fn) -> None:
    try:
        set_user_setting("llm.provider", result.provider)
        set_user_setting("llm.model", result.model)
        if result.base_url:
            set_user_setting("llm.base_url", result.base_url)
        else:
            unset_user_setting("llm.base_url")
    except Exception as exc:
        _logger.warning(
            "Failed to persist provider wizard configuration.",
            extra={
                "event": "provider_wizard_persist_failed",
                "error": str(exc),
            },
        )
        print_fn(f"Warning: could not save the configuration: {exc}")
        return
    _logger.info(
        "Provider wizard configuration persisted.",
        extra={
            "event": "provider_wizard_persisted",
            "provider": result.provider,
            "model": result.model,
            "base_url": result.base_url,
        },
    )
    print_fn(
        f"Saved provider '{result.provider}' with model '{result.model}'"
        + (
            f" at {result.base_url}."
            if result.base_url
            else "."
        )
    )


def _configure_http_provider(
    *,
    provider: str,
    protocol: str,
    default_url: str,
    input_fn,
    print_fn,
    timeout: float,
) -> WizardResult | None:
    while True:
        raw_url = input_fn(f"Endpoint URL [{default_url}]: ").strip()
        if raw_url.lower() in ("q", "quit"):
            return None
        url = (raw_url or default_url).strip().rstrip("/")
        if not _validate_url(url):
            print_fn(
                "Please enter an http:// or https:// URL with a host."
            )
            continue

        print_fn(f"Checking {url} for models...")
        if protocol == "ollama":
            models = probe_ollama(url, timeout)
        else:
            models = probe_openai(url, timeout)

        if models:
            print_fn(f"Found {len(models)} model(s):")
            for index, model_name in enumerate(models, start=1):
                print_fn(f"  {index}) {model_name}")

            while True:
                choice = input_fn(
                    "Model number or name [1]: "
                ).strip()
                if choice.lower() in ("q", "quit"):
                    return None
                if not choice:
                    chosen_model = models[0]
                    break
                if choice.isdigit():
                    number = int(choice)
                    if 1 <= number <= len(models):
                        chosen_model = models[number - 1]
                        break
                    print_fn("Invalid model number.")
                    continue
                chosen_model = choice
                break
        else:
            print_fn(f"Could not list models from {url}.")
            manual = input_fn(
                "Model name to use (blank to retry URL, q to quit): "
            ).strip()
            if manual.lower() in ("q", "quit"):
                return None
            if not manual:
                continue
            chosen_model = manual

        result = WizardResult(
            provider=provider,
            model=chosen_model,
            base_url=url,
        )
        _persist(result, print_fn)
        return result


def _configure_llama_cpp(*, input_fn, print_fn) -> WizardResult | None:
    while True:
        raw_path = input_fn(
            "Path to GGUF model file (q to quit): "
        ).strip()
        if raw_path.lower() in ("q", "quit"):
            return None
        if not raw_path:
            print_fn("Please enter a GGUF file path.")
            continue
        path = Path(raw_path.strip().strip('"').strip("'")).expanduser()
        if not path.is_file():
            print_fn(f"File not found: {path}")
            continue
        if path.suffix.lower() != ".gguf":
            print_fn("That does not look like a .gguf file.")
            continue
        result = WizardResult(
            provider="llama.cpp",
            model=str(path.resolve()),
            base_url=None,
        )
        _persist(result, print_fn)
        return result


def run_provider_wizard(
    *,
    input_fn=input,
    print_fn=print,
    timeout: float | None = None,
) -> WizardResult | None:
    """Interactively configure a provider when discovery finds none."""

    effective_timeout = (
        LOCAL_DISCOVERY_TIMEOUT if timeout is None else timeout
    )
    print_fn("")
    print_fn("No local model server with available models was found.")
    print_fn("Choose how mcpeanut should reach a model:")
    print_fn(
        "  1) Ollama "
        f"({_default_endpoint('ollama')})"
    )
    print_fn(
        "  2) OpenAI-compatible local server (llama.cpp server, "
        "LM Studio, vLLM, ...)"
    )
    print_fn("  3) llama.cpp GGUF file")
    print_fn("  q) Quit without saving")

    while True:
        try:
            choice = input_fn("Select provider [1-3, q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            return None
        if choice in ("q", "quit"):
            return None
        if choice in ("", "1", "ollama"):
            return _configure_http_provider(
                provider="ollama",
                protocol="ollama",
                default_url=_default_endpoint("ollama"),
                input_fn=input_fn,
                print_fn=print_fn,
                timeout=effective_timeout,
            )
        if choice in ("2", "openai", "openai-compatible"):
            return _configure_http_provider(
                provider="openai-compatible",
                protocol="openai-compatible",
                default_url=_default_endpoint("openai-compatible"),
                input_fn=input_fn,
                print_fn=print_fn,
                timeout=effective_timeout,
            )
        if choice in ("3", "llama.cpp", "llama", "llamacpp"):
            return _configure_llama_cpp(
                input_fn=input_fn, print_fn=print_fn
            )
        print_fn("Please choose 1, 2, 3, or q.")


__all__ = ["WizardResult", "run_provider_wizard"]
