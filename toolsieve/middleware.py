"""Drop-in middleware for OpenAI and Anthropic clients.

Wraps the chat completion call to automatically prune tool definitions
before sending to the API. Works with any client that accepts a `tools`
parameter in the request.

Usage:
    from toolsieve.middleware import patch_openai_client

    client = openai.OpenAI()
    pruner = ToolPruner(registry, scorer)
    patched = patch_openai_client(client, pruner)
    # Now use patched.chat.completions.create(...) as normal
"""

from __future__ import annotations

from typing import Any


class PrunedCompletions:
    """Wrapper around chat.completions that intercepts the tools parameter."""

    def __init__(self, original_completions: Any, pruner: Any):
        self._original = original_completions
        self._pruner = pruner

    def create(self, **kwargs: Any) -> Any:
        """Intercept the create call to prune tools before forwarding."""
        tools = kwargs.get("tools")
        messages = kwargs.get("messages", [])

        if tools and len(tools) > self._pruner.max_tools:
            # Extract query context from the last user message
            query = ""
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        query = content
                    elif isinstance(content, list):
                        query = " ".join(
                            p.get("text", "")
                            for p in content
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    break

            # Detect last tool call from assistant messages
            last_tool = None
            for msg in reversed(messages):
                if msg.get("role") == "assistant":
                    tool_calls = msg.get("tool_calls", [])
                    if tool_calls:
                        last_tool = tool_calls[-1].get("function", {}).get("name")
                        break

            result = self._pruner.prune(query, last_tool=last_tool)
            kwargs["tools"] = result.full_definitions

        return self._original.create(**kwargs)


class PrunedChat:
    """Wrapper around client.chat that provides pruned completions."""

    def __init__(self, original_chat: Any, pruner: Any):
        self.completions = PrunedCompletions(original_chat.completions, pruner)


class PatchedClient:
    """Wrapper around an OpenAI client with automatic tool pruning."""

    def __init__(self, client: Any, pruner: Any):
        self._client = client
        self.chat = PrunedChat(client.chat, pruner)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def patch_openai_client(client: Any, pruner: Any) -> PatchedClient:
    """Wrap an OpenAI client to automatically prune tool definitions.

    Args:
        client: An openai.OpenAI() or openai.AsyncOpenAI() instance.
        pruner: A ToolPruner instance configured with your tool registry.

    Returns:
        A patched client that transparently prunes tools on each request.
    """
    return PatchedClient(client, pruner)
