"""Core pruning logic: selects the minimal tool set for each LLM request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from toolsieve.registry import ToolRegistry
from toolsieve.scorer import HybridScorer
from toolsieve.token_counter import total_definition_tokens


@dataclass
class PruneResult:
    """Result of a pruning operation."""
    selected_tools: list[str]
    full_definitions: list[dict[str, Any]]
    scores: dict[str, float]
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    reduction_pct: float


class ToolPruner:
    """Selects a minimal, relevant tool subset for each LLM request.

    Supports three selection modes:
      - top_k: always pick exactly K tools
      - threshold: pick all tools scoring above a threshold
      - adaptive: pick tools until cumulative score covers a target fraction
    """

    def __init__(
        self,
        registry: ToolRegistry,
        scorer: HybridScorer,
        mode: str = "adaptive",
        top_k: int = 8,
        threshold: float = 0.15,
        coverage_target: float = 0.85,
        min_tools: int = 3,
        max_tools: int = 15,
    ):
        self.registry = registry
        self.scorer = scorer
        self.mode = mode
        self.top_k = top_k
        self.threshold = threshold
        self.coverage_target = coverage_target
        self.min_tools = min_tools
        self.max_tools = max_tools

        # Index all tools in the scorer
        for entry in registry.all_entries():
            scorer.index_tool(entry.name, entry.description)

        # Pre-compute full token count
        self._full_tokens = total_definition_tokens(registry.full_definitions())

    def prune(
        self,
        query: str,
        last_tool: str | None = None,
        force_include: list[str] | None = None,
    ) -> PruneResult:
        """Select the best tool subset for the given query.

        Args:
            query: The user message or conversation context.
            last_tool: The most recently called tool (for Markov prediction).
            force_include: Tool names to always include regardless of score.

        Returns:
            PruneResult with selected tools and token savings.
        """
        all_names = self.registry.all_names()
        scores = self.scorer.score(query, all_names, last_tool)

        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # Select based on mode
        if self.mode == "top_k":
            selected = [name for name, _ in ranked[: self.top_k]]
        elif self.mode == "threshold":
            selected = [name for name, s in ranked if s >= self.threshold]
        elif self.mode == "adaptive":
            selected = self._adaptive_select(ranked)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Enforce min/max bounds
        if len(selected) < self.min_tools:
            selected = [name for name, _ in ranked[: self.min_tools]]
        if len(selected) > self.max_tools:
            selected = selected[: self.max_tools]

        # Force-include specified tools
        if force_include:
            for name in force_include:
                if name in self.registry and name not in selected:
                    selected.append(name)

        # Get full definitions and compute tokens
        full_defs = self.registry.full_definitions(selected)
        tokens_after = total_definition_tokens(full_defs)
        tokens_saved = self._full_tokens - tokens_after
        reduction_pct = (tokens_saved / self._full_tokens * 100) if self._full_tokens > 0 else 0.0

        return PruneResult(
            selected_tools=selected,
            full_definitions=full_defs,
            scores=scores,
            tokens_before=self._full_tokens,
            tokens_after=tokens_after,
            tokens_saved=tokens_saved,
            reduction_pct=reduction_pct,
        )

    def _adaptive_select(self, ranked: list[tuple[str, float]]) -> list[str]:
        """Select tools until cumulative normalized score reaches coverage_target."""
        total_score = sum(s for _, s in ranked)
        if total_score == 0:
            return [name for name, _ in ranked[: self.min_tools]]

        cumulative = 0.0
        selected = []
        for name, score in ranked:
            selected.append(name)
            cumulative += score
            if cumulative / total_score >= self.coverage_target:
                break

        return selected

    def record_actual_call(self, tool_name: str) -> None:
        """Record that the LLM actually called this tool (updates Markov model)."""
        self.scorer.record_tool_call(tool_name)
