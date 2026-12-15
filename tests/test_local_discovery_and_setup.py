"""Local model discovery, provider resolution, and setup wizard tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mcpeanut.config import get_user_setting, set_user_setting
from mcpeanut.config import user as user_config
from mcpeanut.local_discovery import (
    DiscoveredProvider,
    discover_local_models,
    probe_ollama,
    probe_openai,
)
from mcpeanut.provider_setup import resolve_provider_selection
from mcpeanut.provider_wizard import WizardResult, run_provider_wizard


def _start_server(routes):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = routes.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    return server, url


def test_probe_ollama_and_openai():
    server, url = _start_server(
        {
            "/api/tags": {
                "models": [
                    {"name": "llama3:latest"},
                    {"model": "qwen2.5:7b"},
                ]
            },
            "/v1/models": {
                "data": [
                    {"id": "gpt-local"},
                    {"id": "local-2"},
                ]
            },
        }
    )
    try:
        assert probe_ollama(url, timeout=1.0) == (
            "llama3:latest",
            "qwen2.5:7b",
        )
        assert probe_openai(url, timeout=1.0) == (
            "gpt-local",
            "local-2",
        )
    finally:
        server.shutdown()
        server.server_close()


def test_probe_skips_empty_model_lists_and_unreachable_servers():
    server, url = _start_server(
        {"/api/tags": {"models": []}, "/v1/models": {"data": []}}
    )
    try:
        assert probe_ollama(url, timeout=1.0) is None
        assert probe_openai(url, timeout=1.0) is None
    finally:
        server.shutdown()
        server.server_close()

    assert probe_ollama("http://127.0.0.1:1", timeout=0.1) is None
    assert probe_openai("http://127.0.0.1:1", timeout=0.1) is None


def test_discover_local_models_probes_protocols_in_order():
    server, url = _start_server(
        {
            "/api/tags": {"models": [{"name": "ollama-model"}]},
            "/v1/models": {"data": [{"id": "openai-model"}]},
        }
    )
    try:
        endpoints = [
            {"label": "ollama", "url": url, "protocol": "ollama"},
            {"label": "openai", "url": url, "protocol": "openai"},
            {"label": "auto", "url": url, "protocol": "auto"},
            {"label": "dead", "url": "http://127.0.0.1:1", "protocol": "auto"},
        ]
        discovered = discover_local_models(endpoints, timeout=0.3)
    finally:
        server.shutdown()
        server.server_close()

    # The explicit "openai" entry wins the (provider, url) dedupe;
    # the trailing auto entry resolves to the same pair and collapses.
    assert [item.provider for item in discovered] == [
        "ollama",
        "openai-compatible",
    ]
    assert discovered[0].models == ("ollama-model",)
    assert discovered[1].models == ("openai-model",)
    assert discovered[1].label == "openai"


def test_discover_local_models_auto_falls_back_to_ollama():
    server, url = _start_server(
        {"/api/tags": {"models": [{"name": "only-ollama"}]}}
    )
    try:
        discovered = discover_local_models(
            [{"label": "local", "url": url, "protocol": "auto"}],
            timeout=0.5,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(discovered) == 1
    assert discovered[0].provider == "ollama"
    assert discovered[0].models == ("only-ollama",)


def test_provider_setup_explicit_flags_win():
    calls = []
    selection = resolve_provider_selection(
        explicit_provider="ollama",
        explicit_model="my-model",
        explicit_base_url="http://127.0.0.1:11434",
        discover_fn=lambda: calls.append("discover") or [],
        wizard_fn=lambda: calls.append("wizard"),
    )
    assert selection is not None
    assert selection.source == "explicit"
    assert (selection.provider, selection.model, selection.base_url) == (
        "ollama",
        "my-model",
        "http://127.0.0.1:11434",
    )
    assert calls == []


def test_provider_setup_uses_reachable_persisted_config(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.provider_setup.probe_models",
        lambda provider, base_url, timeout=None: ("saved-model",),
    )
    selection = resolve_provider_selection(
        user_provider="ollama",
        user_model="saved-model",
        user_base_url="http://127.0.0.1:11434",
        discover_fn=lambda: [],
        wizard_fn=lambda: None,
    )
    assert selection is not None
    assert selection.source == "configured"
    assert selection.model == "saved-model"


def test_provider_setup_discovers_when_persisted_is_unreachable(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.provider_setup.probe_models",
        lambda provider, base_url, timeout=None: None,
    )
    discovered = [
        DiscoveredProvider(
            provider="openai-compatible",
            base_url="http://127.0.0.1:8080",
            label="llama-cpp-server",
            models=("local-a", "local-b"),
        )
    ]
    selection = resolve_provider_selection(
        user_provider="ollama",
        user_model="missing",
        discover_fn=lambda: discovered,
        wizard_fn=lambda: None,
    )
    assert selection is not None
    assert selection.source == "discovered"
    assert selection.provider == "openai-compatible"
    assert selection.base_url == "http://127.0.0.1:8080"
    assert selection.model == "local-a"
    assert "local-a" in selection.note


def test_provider_setup_prefers_persisted_model_when_discovered():
    discovered = [
        DiscoveredProvider(
            provider="ollama",
            base_url="http://127.0.0.1:11434",
            label="ollama",
            models=("first", "preferred"),
        )
    ]
    selection = resolve_provider_selection(
        user_model="preferred",
        discover_fn=lambda: discovered,
    )
    assert selection is not None
    assert selection.source == "discovered"
    assert selection.model == "preferred"


def test_provider_setup_uses_wizard_when_nothing_found():
    wizard_result = WizardResult(
        provider="llama.cpp",
        model="/tmp/model.gguf",
        base_url=None,
    )
    selection = resolve_provider_selection(
        discover_fn=lambda: [],
        wizard_fn=lambda: wizard_result,
    )
    assert selection is not None
    assert selection.source == "wizard"
    assert selection.provider == "llama.cpp"
    assert selection.model == "/tmp/model.gguf"


def test_provider_setup_returns_none_when_wizard_cancelled():
    assert (
        resolve_provider_selection(
            discover_fn=lambda: [],
            wizard_fn=lambda: None,
        )
        is None
    )


def test_provider_setup_treats_existing_llama_cpp_file_as_configured(
    tmp_path,
):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    selection = resolve_provider_selection(
        user_provider="llama.cpp",
        user_model=str(model),
        discover_fn=lambda: [],
        wizard_fn=lambda: None,
    )
    assert selection is not None
    assert selection.source == "configured"


@pytest.fixture(autouse=True)
def isolated_user_config(tmp_path, monkeypatch):
    monkeypatch.setenv(
        user_config.USER_CONFIG_DIR_ENV_VAR,
        str(tmp_path / "user-config"),
    )


def _scripted_input(answers, printed):
    iterator = iter(answers)

    def input_fn(prompt=""):
        try:
            answer = next(iterator)
        except StopIteration as exc:
            raise AssertionError(f"Unexpected extra prompt: {prompt!r}") from exc
        return answer

    def print_fn(text=""):
        printed.append(str(text))

    return input_fn, print_fn


def test_wizard_configures_ollama_and_persists(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.provider_wizard.probe_ollama",
        lambda url, timeout: ("model-a", "model-b"),
    )
    printed = []
    input_fn, print_fn = _scripted_input(
        ["1", "", "2"], printed
    )
    result = run_provider_wizard(
        input_fn=input_fn, print_fn=print_fn, timeout=0.1
    )
    assert result == WizardResult(
        provider="ollama",
        model="model-b",
        base_url="http://127.0.0.1:11434",
    )
    assert get_user_setting("llm.provider") == "ollama"
    assert get_user_setting("llm.model") == "model-b"
    assert get_user_setting("llm.base_url") == "http://127.0.0.1:11434"


def test_wizard_configures_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.provider_wizard.probe_openai",
        lambda url, timeout: ("local-model",),
    )
    printed = []
    input_fn, print_fn = _scripted_input(
        [
            "2",
            "http://127.0.0.1:9931",
            "",
        ],
        printed,
    )
    result = run_provider_wizard(
        input_fn=input_fn, print_fn=print_fn, timeout=0.1
    )
    assert result == WizardResult(
        provider="openai-compatible",
        model="local-model",
        base_url="http://127.0.0.1:9931",
    )
    assert get_user_setting("llm.provider") == "openai-compatible"
    assert get_user_setting("llm.base_url") == "http://127.0.0.1:9931"


def test_wizard_allows_manual_model_when_probe_fails(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.provider_wizard.probe_ollama",
        lambda url, timeout: None,
    )
    printed = []
    input_fn, print_fn = _scripted_input(
        ["1", "", "manual-model"], printed
    )
    result = run_provider_wizard(
        input_fn=input_fn, print_fn=print_fn, timeout=0.1
    )
    assert result is not None
    assert result.provider == "ollama"
    assert result.model == "manual-model"
    assert get_user_setting("llm.model") == "manual-model"


def test_wizard_configures_llama_cpp_file_and_clears_base_url(
    tmp_path, monkeypatch
):
    set_user_setting("llm.base_url", "http://old.example:8080")
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"gguf")
    printed = []
    input_fn, print_fn = _scripted_input(
        ["3", str(model)], printed
    )
    result = run_provider_wizard(
        input_fn=input_fn, print_fn=print_fn, timeout=0.1
    )
    assert result is not None
    assert result.provider == "llama.cpp"
    assert result.model == str(model.resolve())
    assert get_user_setting("llm.base_url") is None
    assert get_user_setting("llm.provider") == "llama.cpp"


def test_wizard_quit_saves_nothing():
    printed = []
    input_fn, print_fn = _scripted_input(["q"], printed)
    assert (
        run_provider_wizard(
            input_fn=input_fn, print_fn=print_fn, timeout=0.1
        )
        is None
    )
    assert get_user_setting("llm.provider") is None


def test_stage_provider_falls_back_when_pinned_role_model_missing(
    monkeypatch,
):
    from mcpeanut.config import OrchestrationConfig
    from mcpeanut.orchestration.stages import StageProviders

    created = []

    class FakeClient:
        def __init__(self, provider, model):
            self.provider_name = provider
            self.model = model
            self.models = ["available-default"]

    def fake_create(provider, settings):
        created.append(settings.model)
        return FakeClient(provider, settings.model)

    monkeypatch.setattr(
        "mcpeanut.orchestration.stages.create_provider", fake_create
    )
    base = OrchestrationConfig(tool_matcher_model="pinned-missing")
    config = base
    providers = StageProviders(
        provider="ollama",
        default_model="available-default",
        config=config,
    )

    client = providers.client("tool_matcher")

    assert client.model == "available-default"
    assert created == ["pinned-missing", "available-default"]
