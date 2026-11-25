"""Ollama LLM connection and health-checking module for TripGenie.

Manages the local Ollama LLM instance (qwen2.5:3b) and provides robust
pre-flight health checks with clear, beginner-friendly error messages if
Ollama is not running or the model is not pulled.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Optional
from langchain_ollama import ChatOllama

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class OllamaServiceError(Exception):
    """Raised when the local Ollama service is unreachable or misconfigured."""
    pass


class OllamaModelNotFoundError(Exception):
    """Raised when the specified model is not downloaded in Ollama."""
    pass


def check_ollama_health(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    required_model: str = DEFAULT_OLLAMA_MODEL,
    timeout_seconds: float = 3.0,
) -> bool:
    """Check if the local Ollama server is running and the required model is installed.

    Args:
        base_url: The Ollama API endpoint (default: http://localhost:11434).
        required_model: The model name to look for (default: qwen2.5:3b).
        timeout_seconds: Network connection timeout in seconds.

    Returns:
        True if Ollama is running and the model is present.

    Raises:
        OllamaServiceError: If Ollama is not running or unreachable.
        OllamaModelNotFoundError: If Ollama is running but the model is missing.
    """
    tags_url = f"{base_url.rstrip('/')}/api/tags"

    try:
        req = urllib.request.Request(tags_url, headers={"User-Agent": "TripGenie-Agent"})
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            if response.status != 200:
                raise OllamaServiceError(
                    f"Ollama server responded with HTTP {response.status} at {tags_url}."
                )
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OllamaServiceError(
            f"\n[!] Unable to connect to Ollama at '{base_url}'.\n"
            "    Troubleshooting steps:\n"
            "    1. Make sure Ollama is installed on your computer.\n"
            "    2. Start Ollama by launching the Ollama desktop application or running 'ollama serve' in terminal.\n"
            f"    3. Original error: {exc}"
        ) from exc
    except Exception as exc:
        raise OllamaServiceError(
            f"Unexpected error while communicating with Ollama at '{tags_url}': {exc}"
        ) from exc

    # Parse installed models list
    models_list = payload.get("models", [])
    installed_names = [m.get("name", "") for m in models_list]

    # Model names can be 'qwen2.5:3b' or 'qwen2.5:3b:latest'
    req_clean = required_model.lower().strip()
    match_found = any(
        req_clean == name.lower() or req_clean in name.lower()
        for name in installed_names
    )

    if not match_found:
        installed_str = ", ".join(installed_names) if installed_names else "None"
        raise OllamaModelNotFoundError(
            f"\n[!] Required model '{required_model}' was not found in your Ollama installation.\n"
            f"    Currently installed models: {installed_str}\n"
            f"    To install the required model, run:\n"
            f"        ollama pull {required_model}\n"
        )

    return True


def get_ollama_llm(
    model_name: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    perform_health_check: bool = True,
) -> ChatOllama:
    """Initialize and return a ChatOllama instance connected to the local model.

    Args:
        model_name: Name of the Ollama model (default: 'qwen2.5:3b').
        temperature: Sampling temperature (0.0 for deterministic, 0.2 recommended for RAG).
        base_url: Base URL for Ollama (default: 'http://localhost:11434').
        perform_health_check: Whether to verify server health and model presence first.

    Returns:
        Configured ChatOllama instance.
    """
    if perform_health_check:
        check_ollama_health(base_url=base_url, required_model=model_name)

    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=temperature,
    )
