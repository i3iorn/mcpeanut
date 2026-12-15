"""Discover local model servers on common ports.

At startup (or from the setup wizard) mcpeanut probes configured
local endpoints for an Ollama (``/api/tags``) or OpenAI-compatible
(``/v1/models``) model list. Probes run concurrently with a short
timeout because most candidate ports will simply be closed. Nothing
is probed except the configured local URLs.

If no endpoint reports models, callers fall back to the provider
setup wizard so the user can configure an endpoint or local GGUF.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from peanut_logging import get_logger

from .config import (
    LOCAL_DISCOVERY_ENDPOINTS,
    LOCAL_DISCOVERY_TIMEOUT,
)

_logger = get_logger("local_discovery")

_MAX_PROBE_RESPONSE_BYTES = 2_000_000


@dataclass(frozen=True, slots=True)
class DiscoveredProvider:
    """One reachable local server and the models it reports."""

    provider: str
    base_url: str
    label: str
    models: tuple[str, ...]

    @property
    def display_url(self) -> str:
        return self.base_url


def _open_no_proxy(request: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({})
    )
    return opener.open(request, timeout=timeout)


def _get_json(url: str, timeout: float) -> Any | None:
    try:
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/json"},
            method="GET",
        )
        with _open_no_proxy(request, timeout) as response:
            raw = response.read(_MAX_PROBE_RESPONSE_BYTES)
        return json.loads(raw.decode("utf-8"))
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
        UnicodeDecodeError,
    ):
        return None


def _dedupe_names(names: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        stripped = name.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            ordered.append(stripped)
    return tuple(ordered)


def probe_ollama(
    base_url: str,
    timeout: float | None = None,
) -> tuple[str, ...] | None:
    """Return model names from an Ollama ``/api/tags`` endpoint."""

    url = base_url.rstrip("/")
    if url.endswith("/api"):
        url = url[: -len("/api")]
    data = _get_json(
        f"{url}/api/tags",
        LOCAL_DISCOVERY_TIMEOUT if timeout is None else timeout,
    )
    if not isinstance(data, dict):
        return None
    raw_models = data.get("models")
    if not isinstance(raw_models, list):
        return None

    names: list[str] = []
    for entry in raw_models:
        if isinstance(entry, str):
            names.append(entry)
        elif isinstance(entry, dict):
            name = entry.get("name") or entry.get("model") or entry.get("id")
            if isinstance(name, str):
                names.append(name)
    models = _dedupe_names(names)
    return models or None


def probe_openai(
    base_url: str,
    timeout: float | None = None,
) -> tuple[str, ...] | None:
    """Return model ids from an OpenAI-compatible models endpoint."""

    stripped = base_url.rstrip("/")
    candidates = (
        [f"{stripped}/models"]
        if stripped.endswith("/v1")
        else [f"{stripped}/v1/models", f"{stripped}/models"]
    )
    effective_timeout = (
        LOCAL_DISCOVERY_TIMEOUT if timeout is None else timeout
    )
    for url in candidates:
        data = _get_json(url, effective_timeout)
        raw_models: Any = []
        if isinstance(data, dict):
            raw_models = data.get("data")
            if raw_models is None:
                raw_models = data.get("models", [])
        elif isinstance(data, list):
            raw_models = data
        if not isinstance(raw_models, list):
            continue

        names: list[str] = []
        for entry in raw_models:
            if isinstance(entry, str):
                names.append(entry)
            elif isinstance(entry, dict):
                name = entry.get("id") or entry.get("name")
                if isinstance(name, str):
                    names.append(name)
        models = _dedupe_names(names)
        if models:
            return models
    return None


def probe_models(
    provider: str,
    base_url: str | None,
    timeout: float | None = None,
) -> tuple[str, ...] | None:
    """Probe one provider/base_url pair for its model list."""

    normalized = provider.strip().lower()
    if normalized == "ollama":
        return probe_ollama(
            base_url or _default_url("ollama"), timeout=timeout
        )
    if normalized == "openai-compatible":
        return probe_openai(
            base_url or _default_url("openai-compatible"),
            timeout=timeout,
        )
    return None


def _default_url(provider: str) -> str:
    for endpoint in LOCAL_DISCOVERY_ENDPOINTS:
        if provider == "ollama" and endpoint.get("protocol") == "ollama":
            return endpoint["url"]
        if provider == "openai-compatible" and endpoint.get("label") == (
            "llama-cpp-server"
        ):
            return endpoint["url"]
    for endpoint in LOCAL_DISCOVERY_ENDPOINTS:
        if provider == "openai-compatible" and endpoint.get("protocol") in (
            "openai",
            "auto",
        ):
            return endpoint["url"]
    if provider == "ollama":
        return "http://127.0.0.1:11434"
    return "http://127.0.0.1:8080"


def discover_local_models(
    endpoints: list[dict[str, str]] | tuple[dict[str, str], ...] | None = None,
    *,
    timeout: float | None = None,
) -> list[DiscoveredProvider]:
    """Probe all configured local endpoints concurrently.

    Returns reachable providers with a non-empty model list, in
    configured endpoint order.
    """

    entries = (
        list(LOCAL_DISCOVERY_ENDPOINTS)
        if endpoints is None
        else list(endpoints)
    )
    if not entries:
        return []
    effective_timeout = (
        LOCAL_DISCOVERY_TIMEOUT if timeout is None else timeout
    )

    def probe_one(index_and_entry):
        index, entry = index_and_entry
        if not isinstance(entry, dict):
            return None
        url = str(entry.get("url", "")).strip().rstrip("/")
        if not url:
            return None
        protocol = str(entry.get("protocol", "auto")).strip().lower()
        label = str(entry.get("label") or entry.get("name") or url)

        provider = ""
        models: tuple[str, ...] | None = None
        if protocol == "ollama":
            models = probe_ollama(url, effective_timeout)
            provider = "ollama"
        elif protocol == "openai":
            models = probe_openai(url, effective_timeout)
            provider = "openai-compatible"
        else:
            models = probe_openai(url, effective_timeout)
            if models:
                provider = "openai-compatible"
            else:
                models = probe_ollama(url, effective_timeout)
                if models:
                    provider = "ollama"

        if not models or not provider:
            return None
        return index, DiscoveredProvider(
            provider=provider,
            base_url=url,
            label=label,
            models=models,
        )

    indexed = list(enumerate(entries))
    found: list[DiscoveredProvider] = []
    with ThreadPoolExecutor(
        max_workers=max(1, len(indexed))
    ) as pool:
        results = list(pool.map(probe_one, indexed))

    seen: set[tuple[str, str]] = set()
    for result in sorted(
        (item for item in results if item is not None),
        key=lambda item: item[0],
    ):
        discovered = result[1]
        key = (discovered.provider, discovered.base_url)
        if key not in seen:
            seen.add(key)
            found.append(discovered)

    _logger.info(
        "Local model discovery completed.",
        extra={
            "event": "local_discovery_completed",
            "endpoint_count": len(entries),
            "discovered_count": len(found),
            "providers": [
                {
                    "provider": item.provider,
                    "base_url": item.base_url,
                    "label": item.label,
                    "model_count": len(item.models),
                }
                for item in found
            ],
        },
    )
    return found


__all__ = [
    "DiscoveredProvider",
    "discover_local_models",
    "probe_models",
    "probe_ollama",
    "probe_openai",
]
