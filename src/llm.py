"""OpenAI-compatible LLM factory for DREAMS agents.

Centralizes chat model initialization via :class:`langchain_openai.ChatOpenAI`
so ``Supervisor``, ``DFT_Agent``, ``HPC_Agent``, and the convergence helper in
:mod:`src.tools` can switch seamlessly between cloud OpenAI-compatible APIs
(Groq, OpenAI, custom endpoints) and local/cluster inference servers (Ollama,
vLLM) purely through YAML configuration.

Supported ``LLM_PROVIDER`` values:
    * ``"groq"`` — Groq Cloud OpenAI-compatible API
      (default ``base_url="https://api.groq.com/openai/v1"``).
    * ``"ollama"`` — Local or remote Ollama OpenAI-compatible endpoint
      (default ``base_url="http://localhost:11434/v1"``, dummy key ``"not-needed"``).
    * ``"vllm"`` / ``"openai_compatible"`` / ``"openai"`` — Any OpenAI-compatible
      endpoint configured via ``LLM_BASE_URL`` and ``LLM_API_KEY``.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from langchain_openai import ChatOpenAI


_SUPPORTED_PROVIDERS = {"groq", "ollama", "vllm", "openai_compatible", "openai"}

_DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}

_ENV_API_KEYS = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "LLM_API_KEY",
    "vllm": "LLM_API_KEY",
}


def get_llm(config: Dict[str, Any], role: str = "default") -> ChatOpenAI:
    """Instantiate a ``ChatOpenAI`` model from the DREAMS configuration dict.

    Supports optional per-role model overrides via ``SUPERVISOR_MODEL`` and
    ``WORKER_MODEL`` keys in ``config`` (falling back to ``LLM_MODEL``), and
    optional runtime controls:
        * ``LLM_TEMPERATURE`` (default ``0.0``) — deterministic sampling.
        * ``LLM_MAX_RETRIES`` (default ``8``) — HTTP retry resilience for
          transient ``429 RateLimitError`` windows on rate-limited APIs.
        * ``LLM_TIMEOUT`` — optional per-request timeout in seconds.
        * ``LLM_SEED`` — optional integer RNG seed (defaults to ``42`` when
          ``LLM_TEMPERATURE == 0.0`` for deterministic scientific runs).
        * ``LLM_MAX_TOKENS`` — optional per-response output token cap (also
          forwarded in ``extra_body["max_tokens"]`` for Ollama, which ignores
          ``max_completion_tokens``).
        * ``LLM_REASONING_EFFORT`` — optional reasoning budget passed via
          ``extra_body={"reasoning_effort": ...}`` (e.g. ``"none"`` for Qwen3
          or ``"low"`` for ``gpt-oss:20b`` on Ollama at ``temperature=0.0``).

    Runtime environment overrides ``LLM_BASE_URL`` (or ``OPENAI_BASE_URL`` when
    ``LLM_BASE_URL`` is unset in config) and ``LLM_MODEL`` / ``SUPERVISOR_MODEL`` /
    ``WORKER_MODEL`` are also supported so batch jobs on GPU clusters (e.g. ICM Rysy)
    can inject dynamic per-job local ports without editing YAML files.

    API keys can be provided in ``config["LLM_API_KEY"]`` or via standard
    environment variables (e.g.
    ``GROQ_API_KEY``, ``OPENAI_API_KEY``, ``LLM_API_KEY``). Local providers
    (``ollama``, ``vllm``) work without a real API key.

    Args:
        config (dict): Configuration dictionary loaded by :func:`src.utils.load_config`.
        role (str): Logical agent role (``"supervisor"``, ``"worker"``, or
            ``"default"``) used to look up optional role-specific model overrides.

    Returns:
        ChatOpenAI: Configured OpenAI-compatible chat model instance.

    Raises:
        ValueError: If ``LLM_PROVIDER`` is unsupported, or a required model name
            or API key is missing.
    """
    provider = str(config.get("LLM_PROVIDER", "openai_compatible")).strip().lower()
    if provider not in _SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. "
            f"Choose one of: {sorted(_SUPPORTED_PROVIDERS)}."
        )

    raw_temp = config.get("LLM_TEMPERATURE")
    temperature = float(0.0 if (raw_temp is None or str(raw_temp).strip() == "") else raw_temp)
    raw_retries = config.get("LLM_MAX_RETRIES")
    max_retries = int(8 if (raw_retries is None or str(raw_retries).strip() == "") else raw_retries)
    reasoning_effort = config.get("LLM_REASONING_EFFORT")
    timeout = config.get("LLM_TIMEOUT")
    max_tokens = config.get("LLM_MAX_TOKENS")
    seed = config.get("LLM_SEED")
    if seed is None and temperature == 0.0:
        seed = 42

    role_key = f"{role.upper()}_MODEL"
    model = (
        os.environ.get(role_key)
        or config.get(role_key)
        or os.environ.get("LLM_MODEL")
        or config.get("LLM_MODEL")
    )
    if not model:
        raise ValueError(
            f"No model configured for role '{role}'. Set 'LLM_MODEL' (or '{role_key}') in config."
        )

    base_url = (
        os.environ.get("LLM_BASE_URL")
        or config.get("LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or _DEFAULT_BASE_URLS.get(provider)
    )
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
        "max_retries": max_retries,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if timeout:
        kwargs["timeout"] = float(timeout)
    if seed is not None and str(seed).strip() != "":
        kwargs["seed"] = int(seed)
    extra_body: Dict[str, Any] = {}
    if max_tokens:
        max_tokens_int = int(max_tokens)
        kwargs["max_tokens"] = max_tokens_int
        # Newer langchain-openai rewrites max_tokens -> max_completion_tokens on
        # the wire, which Ollama's /v1/chat/completions currently ignores.
        if provider == "ollama":
            extra_body["max_tokens"] = max_tokens_int
    if reasoning_effort:
        extra_body["reasoning_effort"] = str(reasoning_effort).strip().lower()
    if extra_body:
        kwargs["extra_body"] = extra_body
    return ChatOpenAI(**kwargs)
