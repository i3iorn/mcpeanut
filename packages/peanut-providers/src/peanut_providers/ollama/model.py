from __future__ import annotations

from dataclasses import dataclass

import ollama

from .helpers import _logger, _to_dict, _get_dict, _get_str, _get_int


@dataclass(frozen=True, slots=True)
class OllamaModel:
    """Metadata about an Ollama model."""

    name: str
    context_length: int | None = None
    parameter_size: str | None = None
    quantization: str | None = None

    @classmethod
    def load(
        cls,
        name: str,
        *,
        host: str | None = None,
    ) -> OllamaModel:
        """Load model metadata from Ollama."""

        name = name.strip()

        if not name:
            raise ValueError(
                "model name must not be empty."
            )

        try:
            if host:
                response = ollama.Client(host=host).show(name)
            else:
                response = ollama.show(
                    name
                )

        except Exception as exc:

            _logger.exception(
                "ollama.show('%s') failed — is Ollama running and "
                "is the model pulled?",
                name,
            )

            raise RuntimeError(
                f"Failed to load Ollama model "
                f"'{name}': {exc}"
            ) from exc

        data = _to_dict(
            response
        )

        model_info = _get_dict(
            data,
            "model_info",
        )

        details = _get_dict(
            data,
            "details",
        )

        return cls(
            name=name,
            context_length=_get_int(
                model_info,
                "llama.context_length",
            ),
            parameter_size=_get_str(
                details,
                "parameter_size",
            ),
            quantization=_get_str(
                details,
                "quantization_level",
            ),
        )
