"""LLM API keys for the paper analyzer.

Bring your own keys. Provide them either via environment variables
(comma-separated; multiple keys rotate to spread rate limits):

    PAPERSCOPE_ANTHROPIC_API_KEYS=key1,key2   # Claude (console.anthropic.com)
    PAPERSCOPE_GEMINI_API_KEYS=...            # Gemini (aistudio.google.com)
    PAPERSCOPE_GOOGLE_API_KEYS=key1,key2      # Gemma (same key as Gemini)
    PAPERSCOPE_MISTRAL_API_KEYS=...
    PAPERSCOPE_GROQ_API_KEYS=...
    PAPERSCOPE_PERPLEXITY_API_KEYS=...

The ``gemini`` provider falls back to the ``google`` key if no gemini-specific
key is set (both come from Google AI Studio).

or in a local ``config.json`` (or ``$PAPERSCOPE_CONFIG_PATH``):

    {"llm_api_keys": {"anthropic": ["..."], "gemini": ["..."]}}

Nothing is hardcoded; no keys ship with this repo.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _config() -> dict:
    candidates = [
        os.environ.get("PAPERSCOPE_CONFIG_PATH"),
        "config.json",
        str(Path(__file__).resolve().parent.parent / "config.json"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            try:
                return json.loads(Path(c).read_text())
            except json.JSONDecodeError:
                pass
    return {}


def get_api_keys(provider: str) -> list[str]:
    """Return the API keys for a provider (env wins over config.json)."""
    env = os.environ.get(f"PAPERSCOPE_{provider.upper()}_API_KEYS")
    if env:
        return [k.strip() for k in env.split(",") if k.strip()]
    return list(_config().get("llm_api_keys", {}).get(provider, []))
