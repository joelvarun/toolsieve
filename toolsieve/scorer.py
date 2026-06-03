"""Hybrid scoring engine: TF-IDF relevance + Markov sequence prediction + recency."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Sequence


def _tokenize(text: str) -> list[str]:
    """Lowercase split on non-alphanumeric characters."""
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) > 1]


@dataclass
class TFIDFIndex:
    """Lightweight TF-IDF index over tool descriptions."""

    doc_freqs: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tf_vectors: dict[str, dict[str, float]] = field(default_factory=dict)
    n_docs: int = 0

    def index(self, doc_id: str, text: str) -> None:
        tokens = _tokenize(text)
        if not tokens:
            return
        tf = Counter(tokens)
        max_tf = max(tf.values())
        norm_tf = {t: 0.5 + 0.5 * (c / max_tf) for t, c in tf.items()}
        self.tf_vectors[doc_id] = norm_tf
        for t in set(tokens):
            self.doc_freqs[t] += 1
        self.n_docs += 1

    def query(self, text: str) -> dict[str, float]:
        """Return {doc_id: relevance_score} for a query string."""
        tokens = _tokenize(text)
        if not tokens:
            return {}
        query_tf = Counter(tokens)
        scores: dict[str, float] = {}
        for doc_id, tf_vec in self.tf_vectors.items():
            score = 0.0
            for token, qtf in query_tf.items():
                if token in tf_vec:
                    df = self.doc_freqs.get(token, 1)
                    idf = math.log((self.n_docs + 1) / (df + 1)) + 1
                    score += tf_vec[token] * idf * qtf
            scores[doc_id] = score
        # Normalize to [0, 1]
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}
        return scores


class MarkovPredictor:
    """First-order Markov chain on tool-call sequences.

    Tracks transition probabilities: P(next_tool | last_tool).
    """

    def __init__(self, smoothing: float = 0.01):
        self._transitions: dict[str, Counter] = defaultdict(Counter)
        self._total: dict[str, int] = defaultdict(int)
        self._smoothing = smoothing
        self._all_tools: set[str] = set()

    def observe(self, sequence: Sequence[str]) -> None:
        """Record a tool-call sequence."""
        for tool in sequence:
            self._all_tools.add(tool)
        for i in range(len(sequence) - 1):
            prev_tool = sequence[i]
            next_tool = sequence[i + 1]
            self._transitions[prev_tool][next_tool] += 1
            self._total[prev_tool] += 1

    def predict(self, last_tool: str | None) -> dict[str, float]:
        """Return {tool_name: transition_probability} given the last tool called.

        Returns uniform distribution if last_tool is None or unseen.
        """
        if last_tool is None or last_tool not in self._transitions:
            n = len(self._all_tools)
            if n == 0:
                return {}
            uniform = 1.0 / n
            return {t: uniform for t in self._all_tools}

        counts = self._transitions[last_tool]
        total = self._total[last_tool]
        n_tools = len(self._all_tools)
        denom = total + self._smoothing * n_tools

        probs = {}
        for tool in self._all_tools:
            c = counts.get(tool, 0)
            probs[tool] = (c + self._smoothing) / denom

        # Normalize
        s = sum(probs.values())
        if s > 0:
            probs = {k: v / s for k, v in probs.items()}
        return probs


class HybridScorer:
    """Combines TF-IDF relevance, Markov prediction, and recency into a single score.

    final_score = w_tfidf * tfidf_score + w_markov * markov_score + w_recency * recency_score

    All component scores are normalized to [0, 1] before weighting.
    """

    def __init__(
        self,
        w_tfidf: float = 0.6,
        w_markov: float = 0.25,
        w_recency: float = 0.15,
    ):
        self.w_tfidf = w_tfidf
        self.w_markov = w_markov
        self.w_recency = w_recency
        self.tfidf = TFIDFIndex()
        self.markov = MarkovPredictor()
        self._recent_tools: list[str] = []
        self._max_recent: int = 20

    def index_tool(self, name: str, description: str) -> None:
        """Add a tool to the TF-IDF index and Markov vocabulary."""
        self.tfidf.index(name, description + " " + name.replace("_", " "))
        self.markov._all_tools.add(name)

    def record_tool_call(self, tool_name: str) -> None:
        """Record that a tool was called (updates Markov chain and recency)."""
        self._recent_tools.append(tool_name)
        if len(self._recent_tools) > self._max_recent:
            self._recent_tools = self._recent_tools[-self._max_recent:]
        if len(self._recent_tools) >= 2:
            self.markov.observe(self._recent_tools[-2:])

    def score(
        self,
        query: str,
        tool_names: list[str],
        last_tool: str | None = None,
    ) -> dict[str, float]:
        """Score each tool for relevance to the query and recent context.

        Returns {tool_name: score} with scores in [0, 1].
        """
        # TF-IDF relevance
        tfidf_scores = self.tfidf.query(query)

        # Markov prediction
        if last_tool is None and self._recent_tools:
            last_tool = self._recent_tools[-1]
        markov_scores = self.markov.predict(last_tool)

        # Recency: tools used recently get a boost, decaying with distance
        recency_scores: dict[str, float] = {}
        for i, t in enumerate(reversed(self._recent_tools)):
            if t not in recency_scores:
                recency_scores[t] = math.exp(-0.3 * i)

        # Combine
        combined: dict[str, float] = {}
        for name in tool_names:
            tfidf_s = tfidf_scores.get(name, 0.0)
            markov_s = markov_scores.get(name, 0.0)
            recency_s = recency_scores.get(name, 0.0)
            combined[name] = (
                self.w_tfidf * tfidf_s
                + self.w_markov * markov_s
                + self.w_recency * recency_s
            )

        # Normalize to [0, 1]
        if combined:
            max_s = max(combined.values())
            if max_s > 0:
                combined = {k: v / max_s for k, v in combined.items()}

        return combined

    def observe_sequence(self, sequence: Sequence[str]) -> None:
        """Batch-observe a full tool-call sequence for Markov training."""
        self.markov.observe(sequence)
        for t in sequence:
            self._recent_tools.append(t)
        if len(self._recent_tools) > self._max_recent:
            self._recent_tools = self._recent_tools[-self._max_recent:]
