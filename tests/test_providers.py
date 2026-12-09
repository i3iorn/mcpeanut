from __future__ import annotations

import sys

import pytest

from mcpeanut.providers import (
    ModelSettings,
    ProviderNotAvailableError,
    UnknownProviderError,
    available_providers,
    create_provider,
)


def settings(**overrides) -> ModelSettings:

    base = {
        "model": "some-model",
        "context_length": 4096,
        "max_output_tokens": 512,
    }
    base.update(overrides)

    return ModelSettings(**base)


def test_ollama_is_registered_and_builds_a_client():

    assert "ollama" in available_providers()

    client = create_provider("ollama", settings(model="llama"))

    assert client.model == "llama"
    assert callable(client.chat)


def test_provider_name_is_case_and_space_insensitive():

    assert create_provider("  Ollama ", settings()).model == "some-model"


def test_llama_cpp_is_registered():
    """The llama.cpp provider is registered and discoverable."""
    assert "llama.cpp" in available_providers()


def test_llama_cpp_rejects_missing_sdk(monkeypatch):
    """A llama.cpp provider whose package is absent fails on selection."""
    for name in list(sys.modules):
        if name.startswith("mcpeanut.providers.llama_cpp"):
            monkeypatch.delitem(sys.modules, name)

    monkeypatch.setitem(sys.modules, "llama_cpp", None)

    with pytest.raises(ProviderNotAvailableError, match="pip install llama-cpp-python"):
        create_provider("llama.cpp", settings())


def test_llama_cpp_name_is_case_and_space_insensitive_via_registry(monkeypatch):
    """The provider name is normalized like ollama's.

    Deliberately does not require llama-cpp-python to be installed:
    a case/space variant that reaches the llama.cpp loader (rather
    than raising UnknownProviderError) proves normalization. Force
    the SDK import to fail so the assertion works on any machine.
    """
    for name in list(sys.modules):
        if name.startswith("mcpeanut.providers.llama_cpp"):
            monkeypatch.delitem(sys.modules, name)

    monkeypatch.setitem(sys.modules, "llama_cpp", None)

    with pytest.raises(ProviderNotAvailableError, match="llama-cpp-python"):
        create_provider("  LLAMA.CPP  ", settings())


def test_unknown_provider_names_the_available_ones():

    with pytest.raises(UnknownProviderError) as excinfo:
        create_provider("bogus", settings())

    message = str(excinfo.value)

    assert "bogus" in message
    assert "ollama" in message


def test_missing_sdk_is_reported_as_unavailable(monkeypatch):
    """A provider whose package is absent must fail on selection.

    The SDK import lives inside the loader precisely so that a
    missing package cannot break startup for someone using a
    different provider.
    """

    for name in list(sys.modules):
        if name.startswith("mcpeanut.providers.ollama"):
            monkeypatch.delitem(sys.modules, name)

    monkeypatch.setitem(sys.modules, "ollama", None)

    with pytest.raises(ProviderNotAvailableError, match="pip install ollama"):
        create_provider("ollama", settings())


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "  "},
        {"context_length": 0},
        {"max_output_tokens": -1},
        {"request_timeout": 0},
    ],
)
def test_model_settings_rejects_nonsense(overrides):

    with pytest.raises(ValueError):
        settings(**overrides)
