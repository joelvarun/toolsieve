"""Tests for the hybrid scoring engine."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from toolsieve.scorer import TFIDFIndex, MarkovPredictor, HybridScorer


def test_tfidf_basic_relevance():
    idx = TFIDFIndex()
    idx.index("file_read", "Read the contents of a file from the filesystem")
    idx.index("web_search", "Search the web using a query string and return results")
    idx.index("send_email", "Send an email message with subject and body")

    scores = idx.query("read the file contents")
    assert scores["file_read"] > scores["web_search"]
    assert scores["file_read"] > scores["send_email"]


def test_tfidf_empty_query():
    idx = TFIDFIndex()
    idx.index("tool_a", "Some tool description")
    scores = idx.query("")
    assert scores == {}


def test_markov_prediction():
    mp = MarkovPredictor()
    mp.observe(["git_status", "git_diff", "git_commit"])
    mp.observe(["git_status", "git_diff", "git_commit"])
    mp.observe(["git_status", "git_log"])

    # After git_status, git_diff should be most likely
    probs = mp.predict("git_status")
    assert probs["git_diff"] > probs["git_commit"]


def test_markov_unseen_tool():
    mp = MarkovPredictor()
    mp.observe(["a", "b", "c"])

    # Unseen tool should give uniform distribution
    probs = mp.predict("unseen_tool")
    assert abs(probs["a"] - probs["b"]) < 0.01


def test_markov_none_last_tool():
    mp = MarkovPredictor()
    mp.observe(["a", "b"])
    probs = mp.predict(None)
    assert len(probs) == 2


def test_hybrid_scorer_integration():
    scorer = HybridScorer()
    scorer.index_tool("read_file", "Read file contents from the filesystem")
    scorer.index_tool("web_search", "Search the web for information")
    scorer.index_tool("send_email", "Send an email to recipients")

    scores = scorer.score("read the source code file", ["read_file", "web_search", "send_email"])
    assert scores["read_file"] >= scores["web_search"]
    assert scores["read_file"] >= scores["send_email"]


def test_hybrid_scorer_recency_boost():
    scorer = HybridScorer(w_tfidf=0.3, w_markov=0.2, w_recency=0.5)
    scorer.index_tool("tool_a", "Generic tool alpha")
    scorer.index_tool("tool_b", "Generic tool beta")

    # Record tool_a as recently used
    scorer.record_tool_call("tool_a")

    # With a neutral query, recency should boost tool_a
    scores = scorer.score("do something", ["tool_a", "tool_b"])
    assert scores["tool_a"] > scores["tool_b"]


if __name__ == "__main__":
    test_tfidf_basic_relevance()
    test_tfidf_empty_query()
    test_markov_prediction()
    test_markov_unseen_tool()
    test_markov_none_last_tool()
    test_hybrid_scorer_integration()
    test_hybrid_scorer_recency_boost()
    print("All scorer tests passed.")
