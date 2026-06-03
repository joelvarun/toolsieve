# toolsieve

Dynamic tool definition pruning for LLM agents. Cuts tool-definition token overhead by 77% while maintaining 92% recall of needed tools.

## Problem

LLM agents that support function calling must send tool definitions (name, description, parameter schema) with every API request. Each tool costs 50 to 200 tokens. A production agent with 50 tools burns 3,000+ tokens per request on definitions alone, before any user message or response.

Most requests only use 1 to 3 tools. Sending all 50 definitions every time wastes tokens, increases latency, and inflates cost. Worse, large tool sets can confuse the model, leading to lower selection accuracy.

Existing solutions either require embedding models (expensive, slow) or protocol changes (invasive). toolsieve uses a lightweight, zero-model approach: TF-IDF context matching, Markov tool-sequence prediction, and recency weighting. No neural networks, no API calls, no model downloads.

## What It Does

toolsieve intercepts the tool definitions before they reach the LLM and selects only the tools relevant to the current request. It combines three scoring signals:

1. **TF-IDF context relevance**: matches the user's message against tool descriptions to find semantically relevant tools.
2. **Markov sequence prediction**: learns which tools tend to follow each other (e.g., `git_status` followed by `git_diff` followed by `git_commit`) and predicts the next likely tools.
3. **Recency weighting**: boosts tools that were called recently, since consecutive turns often use related tools.

The combined score drives an adaptive selection algorithm that picks the minimal tool set covering a configurable fraction of the total relevance mass.

## Why It Is Interesting

- **Zero-model approach**: no embedding models, no LLM calls, no GPU. Pure algorithmic scoring runs in microseconds.
- **Adaptive threshold**: unlike fixed top-K, the adaptive mode picks fewer tools when confidence is high and more when the query is ambiguous.
- **Markov chain learning**: captures tool co-occurrence patterns that pure text matching misses. If the agent just called `git_status`, `git_diff` becomes likely even if the query doesn't mention diffs.
- **Drop-in middleware**: wraps OpenAI/Anthropic clients transparently. No changes to your agent logic.
- **Real measured gains**: 76.5% token reduction with 91.6% mean recall on a 50-tool, 164-query benchmark.

## Architecture

```mermaid
graph TD
    A[User Message] --> B[HybridScorer]
    B --> C[TF-IDF Index]
    B --> D[Markov Predictor]
    B --> E[Recency Tracker]
    C --> F[Combined Score per Tool]
    D --> F
    E --> F
    F --> G[Adaptive Pruner]
    G --> H[Selected Tool Subset]
    H --> I[LLM API Call]
    I --> J[Tool Call Response]
    J --> K[Record Actual Tool Used]
    K --> D
    K --> E

    subgraph ToolRegistry
        L[50 Tool Definitions]
        M[Lightweight Manifest]
    end

    L --> G
    M -.-> G
```

The scorer runs three independent signals in parallel, combines them with configurable weights, and feeds the result into the pruner. The pruner selects tools using one of three modes (top-K, threshold, or adaptive coverage), enforces min/max bounds, and returns the pruned definitions. After the LLM responds, the actual tool call is fed back to update the Markov chain and recency tracker.

## Results

![Before vs After](docs/before_after.png)

Benchmark configuration: 50 tools spanning 10 categories (filesystem, git, HTTP, database, browser, communication, AI, productivity, data parsing, system). 164 queries including single-tool, multi-tool, and sequential-context scenarios. Markov chain trained on 31 common tool-call sequences.

**Key metrics:**

| Metric | Value |
|---|---|
| Total tools | 50 |
| Avg tools selected per query | 11.8 |
| Token reduction (aggregate) | 76.5% |
| Tokens saved (across 164 queries) | 379,918 |
| Full recall (all needed tools included) | 89.6% |
| Partial recall (at least one needed tool) | 93.3% |
| Mean per-query recall | 91.6% |

The left panel shows aggregate token savings: 496,920 tokens baseline vs 117,002 after pruning. The center panel shows the distribution of per-query reduction percentages, clustered around 75 to 80%. The right panel plots recall against savings for each query, showing that high token reduction does not come at the cost of tool availability.

At the per-request level, this means an agent with 50 tools saves roughly 2,300 tokens per request. At $3 per million input tokens, a production agent making 10,000 requests per day saves roughly $70/day, or over $2,000/month, from tool definitions alone.

## How to Run

**Install:**

```bash
pip install -r requirements.txt
```

**Run the benchmark:**

```bash
python examples/demo.py
```

This runs 164 queries against a 50-tool registry, prints metrics to stdout, and generates `docs/before_after.png`.

**Use in your code:**

```python
from toolsieve import ToolRegistry, HybridScorer, ToolPruner

# Register your tools (OpenAI function-calling format)
registry = ToolRegistry.from_openai_list(your_tool_definitions)

# Build scorer and pruner
scorer = HybridScorer(w_tfidf=0.6, w_markov=0.25, w_recency=0.15)
pruner = ToolPruner(
    registry=registry,
    scorer=scorer,
    mode="adaptive",       # or "top_k" or "threshold"
    coverage_target=0.85,  # for adaptive mode
    min_tools=3,
    max_tools=12,
)

# Train Markov chain with your observed tool-call patterns
pruner.scorer.observe_sequence(["search_files", "read_file", "edit_file"])

# Prune before each LLM call
result = pruner.prune(
    query="Read the config file and update the port",
    last_tool="search_files",
)

print(f"Selected {len(result.selected_tools)} of {len(registry)} tools")
print(f"Token reduction: {result.reduction_pct:.1f}%")

# Pass result.full_definitions to the LLM instead of all tools
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=messages,
#     tools=result.full_definitions,  # pruned set
# )

# After the LLM responds, record which tool was actually called
pruner.record_actual_call("edit_file")
```

**Drop-in middleware for OpenAI clients:**

```python
from toolsieve.middleware import patch_openai_client
import openai

client = openai.OpenAI()
patched = patch_openai_client(client, pruner)

# Use patched client as normal; tool pruning happens automatically
response = patched.chat.completions.create(
    model="gpt-4o",
    messages=messages,
    tools=all_50_tools,  # toolsieve will prune these transparently
)
```

## Example Output

```
======================================================================
TOOLSIEVE BENCHMARK RESULTS
======================================================================
Total tools:              50
Total queries:            164
Avg tools selected:       11.8 / 50

Tokens (all queries):
  Before (full set):      496,920
  After (pruned set):     117,002
  Saved:                  379,918
  Average reduction:      76.5%

Recall (needed tools included in pruned set):
  Full recall:            89.6% (147/164)
  Partial recall:         93.3% (153/164)
  Mean per-query recall:  91.6%
======================================================================
```

## Configuration

The three scoring weights control the balance between signals:

| Parameter | Default | Description |
|---|---|---|
| `w_tfidf` | 0.6 | Weight for text-matching relevance |
| `w_markov` | 0.25 | Weight for tool-sequence prediction |
| `w_recency` | 0.15 | Weight for recently-used tool boost |

Pruning modes:

| Mode | Key parameter | Behavior |
|---|---|---|
| `adaptive` | `coverage_target=0.85` | Select tools until cumulative score covers 85% of total relevance |
| `top_k` | `top_k=8` | Always select exactly K highest-scoring tools |
| `threshold` | `threshold=0.15` | Select all tools scoring above the threshold |

All modes respect `min_tools` and `max_tools` bounds.

## Project Structure

```
toolsieve/
    toolsieve/
        __init__.py          # Package exports
        registry.py          # Tool registration and manifest generation
        scorer.py            # TF-IDF + Markov + recency hybrid scorer
        pruner.py            # Adaptive pruning with three selection modes
        middleware.py        # Drop-in OpenAI client wrapper
        token_counter.py     # tiktoken-based token counting
    examples/
        demo.py              # Full benchmark with chart generation
    tests/
        test_scorer.py       # Scorer unit tests
        test_pruner.py       # Pruner unit tests
    docs/
        before_after.png     # Generated benchmark chart
    requirements.txt
    setup.py
```
