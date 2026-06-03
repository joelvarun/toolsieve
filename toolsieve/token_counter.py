"""Token counting utilities for measuring tool definition overhead."""

from __future__ import annotations

import json
from typing import Any

_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        try:
            import tiktoken
            _encoder = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            _encoder = "fallback"
    return _encoder


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base) or a word-based fallback."""
    enc = _get_encoder()
    if enc == "fallback":
        return estimate_tokens(text)
    return len(enc.encode(text))


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token (GPT tokenizer heuristic)."""
    return max(1, len(text) // 4)


def tool_definition_tokens(tool: dict[str, Any]) -> int:
    """Count tokens in a serialized tool definition (OpenAI function-calling format)."""
    serialized = json.dumps(tool, separators=(",", ":"))
    return count_tokens(serialized)


def total_definition_tokens(tools: list[dict[str, Any]]) -> int:
    """Count total tokens across a list of tool definitions."""
    return sum(tool_definition_tokens(t) for t in tools)
