"""Tests for the tool pruner."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from toolsieve.registry import ToolRegistry
from toolsieve.scorer import HybridScorer
from toolsieve.pruner import ToolPruner


def _make_tool_def(name: str, desc: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}},
        },
    }


def _build_pruner(n_tools: int = 20, **kwargs) -> ToolPruner:
    registry = ToolRegistry()
    descs = [
        "Read file from disk", "Write file to disk", "Search the web",
        "Send email message", "Query SQL database", "Execute shell command",
        "Create git commit", "List directory contents", "Parse JSON data",
        "Make HTTP request", "Send Slack message", "Generate image",
        "Transcribe audio", "Run Python script", "Compress archive",
        "Navigate browser", "Click element", "Create calendar event",
        "List tasks", "Deploy container",
    ]
    for i in range(n_tools):
        name = f"tool_{i}"
        desc = descs[i % len(descs)]
        registry.register_openai(_make_tool_def(name, desc))

    scorer = HybridScorer()
    return ToolPruner(registry=registry, scorer=scorer, **kwargs)


def test_prune_reduces_tools():
    pruner = _build_pruner(n_tools=20, mode="top_k", top_k=5)
    result = pruner.prune("read the file")
    assert len(result.selected_tools) == 5
    assert result.tokens_after < result.tokens_before
    assert result.reduction_pct > 0


def test_prune_adaptive_mode():
    pruner = _build_pruner(n_tools=20, mode="adaptive", coverage_target=0.8, min_tools=3)
    result = pruner.prune("search the web for information")
    assert len(result.selected_tools) >= 3
    assert len(result.selected_tools) <= 20


def test_prune_threshold_mode():
    pruner = _build_pruner(n_tools=20, mode="threshold", threshold=0.1)
    result = pruner.prune("query the SQL database")
    assert len(result.selected_tools) >= 1
    assert result.tokens_saved >= 0


def test_force_include():
    pruner = _build_pruner(n_tools=20, mode="top_k", top_k=3)
    result = pruner.prune("something unrelated", force_include=["tool_19"])
    assert "tool_19" in result.selected_tools


def test_prune_result_fields():
    pruner = _build_pruner(n_tools=10, mode="top_k", top_k=3)
    result = pruner.prune("test query")
    assert result.tokens_before > 0
    assert result.tokens_after > 0
    assert result.tokens_saved == result.tokens_before - result.tokens_after
    assert len(result.full_definitions) == len(result.selected_tools)
    assert isinstance(result.scores, dict)


def test_min_max_bounds():
    pruner = _build_pruner(n_tools=20, mode="threshold", threshold=0.99, min_tools=5, max_tools=10)
    result = pruner.prune("test")
    assert len(result.selected_tools) >= 5


def test_record_actual_call():
    pruner = _build_pruner(n_tools=10, mode="adaptive")
    pruner.record_actual_call("tool_0")
    pruner.record_actual_call("tool_1")
    # After recording, Markov and recency should influence scoring
    result = pruner.prune("anything", last_tool="tool_0")
    assert len(result.selected_tools) >= pruner.min_tools


if __name__ == "__main__":
    test_prune_reduces_tools()
    test_prune_adaptive_mode()
    test_prune_threshold_mode()
    test_force_include()
    test_prune_result_fields()
    test_min_max_bounds()
    test_record_actual_call()
    print("All pruner tests passed.")
