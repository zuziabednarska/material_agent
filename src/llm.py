"""Provider-agnostic LLM factory for DREAMS agents.

Centralizes chat model initialization so ``Supervisor``, ``DFT_Agent``,
``HPC_Agent``, and the convergence helper in :mod:`src.tools` can seamlessly
switch between cloud APIs (Groq, Anthropic, OpenAI-compatible endpoints) and
local/cluster inference servers (Ollama, vLLM) via YAML configuration without
modifying agent code.

Supported ``LLM_PROVIDER`` values:
    * ``"groq"`` — Groq Cloud OpenAI-compatible API
      (default ``base_url="https://api.groq.com/openai/v1"``).
    * ``"ollama"`` — Local or remote Ollama OpenAI-compatible endpoint
      (default ``base_url="http://localhost:11434/v1"``, dummy key ``"ollama"``).
    * ``"vllm"`` / ``"openai_compatible"`` / ``"openai"`` — Any OpenAI-compatible
      endpoint configured via ``LLM_BASE_URL`` and ``LLM_API_KEY``.
    * ``"anthropic"`` — Legacy Anthropic Claude backend (``ChatAnthropic``).
"""

from __future__ import annotations

import os
from typing import Any, Dict

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI


_DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}

_ENV_API_KEYS = {
    "groq": "GROQ_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "LLM_API_KEY",
    "vllm": "LLM_API_KEY",
}


def get_llm(config: Dict[str, Any], role: str = "default"):
    """Instantiate a LangChain chat model from the DREAMS configuration dict.

    Supports optional per-role model overrides via ``SUPERVISOR_MODEL`` and
    ``WORKER_MODEL`` keys in ``config`` (falling back to ``LLM_MODEL`` or
    ``ANTHROPIC_MODEL``). API keys can be provided in ``config["LLM_API_KEY"]``
    (or ``config["ANTHROPIC_API_KEY"]`` for Anthropic) or via standard
    environment variables (e.g. ``GROQ_API_KEY``, ``OPENAI_API_KEY``).

    Args:
        config (dict): Configuration dictionary loaded by :func:`src.utils.load_config`.
        role (str): Logical agent role (``"supervisor"``, ``"worker"``, or
            ``"default"``) used to look up optional role-specific model overrides.

    Returns:
        BaseChatModel: Configured ``ChatOpenAI`` or ``ChatAnthropic`` instance.

    Raises:
        ValueError: If ``LLM_PROVIDER`` is unsupported, or a required model name
            or API key is missing.
    """
    provider = str(config.get("LLM_PROVIDER", "anthropic")).strip().lower()
    temperature = float(config.get("LLM_TEMPERATURE", 0.0))

    role_key = f"{role.upper()}_MODEL"
    model = (
        config.get(role_key)
        or config.get("LLM_MODEL")
        or config.get("ANTHROPIC_MODEL")
    )
    if not model:
        raise ValueError(
            f"No model configured for role '{role}'. Set 'LLM_MODEL' (or '{role_key}') in config."
        )

    if provider == "anthropic":
        api_key = config.get("LLM_API_KEY") or config.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Missing API key for provider 'anthropic'. Set 'LLM_API_KEY' or 'ANTHROPIC_API_KEY'.")
        return ChatAnthropic(model=model, api_key=api_key, temperature=temperature)

    if provider in {"groq", "ollama", "vllm", "openai_compatible", "openai"}:
        base_url = config.get("LLM_BASE_URL") or _DEFAULT_BASE_URLS.get(provider)
        env_var = _ENV_API_KEYS.get(provider, "LLM_API_KEY")
        api_key = config.get("LLM_API_KEY") or os.environ.get(env_var)
        if not api_key and provider in {"ollama", "vllm"}:
            api_key = "not-needed"
        if not api_key:
            raise ValueError(
                f"Missing API key for provider '{provider}'. "
                f"Set 'LLM_API_KEY' in config/local.yaml or environment variable '{env_var}'."
            )

        kwargs: Dict[str, Any] = {
            "model": model,
            "api_key": api_key,
            "temperature": temperature,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. "
        "Choose one of: 'groq', 'ollama', 'vllm', 'openai_compatible', 'openai', 'anthropic'."
    )
