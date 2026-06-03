"""Tool registry: stores tool definitions and generates lightweight manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolEntry:
    """A registered tool with its full definition and metadata."""
    name: str
    description: str
    parameters: dict[str, Any]
    category: str = ""
    full_definition: dict[str, Any] = field(default_factory=dict)

    def to_openai_format(self) -> dict[str, Any]:
        """Return the full OpenAI function-calling tool definition."""
        return self.full_definition or {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_manifest_line(self) -> str:
        """Return a one-line manifest entry (name + short description)."""
        short = self.description.split(".")[0].strip()
        if len(short) > 80:
            short = short[:77] + "..."
        return f"{self.name}: {short}"


class ToolRegistry:
    """Central registry for all available tools.

    Stores full definitions and produces lightweight manifests for pruning.
    """

    def __init__(self):
        self._tools: dict[str, ToolEntry] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
        category: str = "",
        full_definition: dict[str, Any] | None = None,
    ) -> ToolEntry:
        """Register a tool. Returns the created entry."""
        entry = ToolEntry(
            name=name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            category=category,
            full_definition=full_definition or {},
        )
        self._tools[name] = entry
        return entry

    def register_openai(self, tool_def: dict[str, Any]) -> ToolEntry:
        """Register from an OpenAI-format tool definition dict."""
        func = tool_def.get("function", tool_def)
        return self.register(
            name=func["name"],
            description=func.get("description", ""),
            parameters=func.get("parameters", {}),
            full_definition=tool_def if "type" in tool_def else {
                "type": "function",
                "function": func,
            },
        )

    def get(self, name: str) -> ToolEntry | None:
        return self._tools.get(name)

    def all_names(self) -> list[str]:
        return list(self._tools.keys())

    def all_entries(self) -> list[ToolEntry]:
        return list(self._tools.values())

    def full_definitions(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return full OpenAI-format definitions for the given tool names (or all)."""
        if names is None:
            names = self.all_names()
        return [
            self._tools[n].to_openai_format()
            for n in names
            if n in self._tools
        ]

    def manifest(self) -> str:
        """Return a lightweight manifest: one line per tool, name + short description."""
        lines = [entry.to_manifest_line() for entry in self._tools.values()]
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    @classmethod
    def from_openai_list(cls, tools: list[dict[str, Any]]) -> "ToolRegistry":
        """Build a registry from a list of OpenAI-format tool definitions."""
        reg = cls()
        for t in tools:
            reg.register_openai(t)
        return reg
