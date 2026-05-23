"""Thin LLM wrapper for the APEX pipeline.

This module is intentionally a self-contained copy of the minimal interface
used by the old pipeline (``functions/call_llms.py``) so that the APEX subtree
has no import-time dependency on the old code.

Two helpers are exposed:
- :func:`call_llm` returns the assistant's reply *string* given a system
  prompt + user prompt + ``ModelConfig``.
- :func:`call_llm_messages` accepts a full ``messages`` list and appends the
  assistant reply (in place via a new returned list).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI  # type: ignore
except Exception as _exc:  # pragma: no cover - import-time fallback
    OpenAI = None  # type: ignore
    _IMPORT_ERROR = _exc
else:
    _IMPORT_ERROR = None


@dataclass
class ModelConfig:
    """Configuration for a single LLM call."""

    model_name: str
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 8192

    @classmethod
    def from_step(cls, step_cfg: Dict[str, Any], api_configs: Dict[str, Any]) -> "ModelConfig":
        """Build a ``ModelConfig`` from a yaml ``step_models[<name>]`` block.

        ``api_configs`` is the top-level mapping from model name to ``{api_base:
        <env_var_name>, api_key_env: <env_var_name>}``.
        """
        model_name = step_cfg["model_name"]
        endpoint = api_configs.get(model_name, api_configs.get("default", {}))
        api_base = os.getenv(endpoint["api_base"]) if endpoint.get("api_base") else None
        api_key = os.getenv(endpoint["api_key_env"]) if endpoint.get("api_key_env") else None
        return cls(
            model_name=model_name,
            api_base=api_base,
            api_key=api_key,
            temperature=float(step_cfg.get("temperature", 0.7)),
            max_tokens=int(step_cfg.get("max_tokens", 8192)),
        )


def _client(cfg: ModelConfig):
    if OpenAI is None:  # pragma: no cover - import-time fallback
        raise RuntimeError(f"openai package not installed: {_IMPORT_ERROR!r}")
    return OpenAI(api_key=cfg.api_key, base_url=cfg.api_base)


def call_llm(system_prompt: str, user_prompt: str, cfg: ModelConfig) -> str:
    """Single-shot chat completion. Returns assistant content."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return call_llm_messages(messages, cfg)[-1]["content"]


def call_llm_messages(messages: List[Dict[str, str]], cfg: ModelConfig) -> List[Dict[str, str]]:
    """Append the assistant reply to ``messages`` and return the new list."""
    client = _client(cfg)
    response = client.chat.completions.create(
        model=cfg.model_name,
        messages=messages,
        temperature=cfg.temperature,
        extra_body={"max_completion_tokens": cfg.max_tokens},
    )
    content = response.choices[0].message.content
    return [*messages, {"role": "assistant", "content": content}]
