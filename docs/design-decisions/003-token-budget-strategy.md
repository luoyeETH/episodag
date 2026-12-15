# ADR 003: Deterministic Token-Budget Context Compilation & Rendered-Budget Enforcement

- **Status:** Accepted (`v0.2.0` core) — **Amendment Planned for `v0.5.0`**
- **Date:** 2026-11-15 (audited & amended 2026-12-15)
- **Applies to:** `src/episodag/compiler.py`, `src/episodag/models.py`, `src/episodag/memory.py`

---

## Context

Most memory libraries expose `recall(query, top_k=10)`. `top_k` is a poor primitive for real agent context windows:
- Ten short preference notes might consume 120 tokens while ten verbose stack traces consume 9,000 tokens.
- Heuristic truncation silently drops critical invariants or breaks causal context without telling the developer what was omitted.
- Non-deterministic floating-point tie-breaking or unordered set iteration makes prompt regressions impossible to reproduce in CI.

`episodag` treats context assembly as a **deterministic compiler problem**: given `(store state, query, branch, as_of, max_tokens)`, emit the highest-value context bundle that strictly fits the budget, paired with an exact `ProvenanceReceipt` and SHA-256 `determinism_hash`.

## Decision (Implemented in `v0.2.0`–`v0.4.2`)

1. **Pluggable `Tokenizer` protocol (`models.py`)**: Core ships with a zero-dependency `DefaultTokenizer` while accepting any object implementing `count_tokens(text: str) -> int` (such as a `tiktoken` wrapper).
2. **Tiered deterministic packing (`compiler.py`)**:
   - **Pinned invariants first** (in `(-final_score, node_id)` order) so durable constraints are never crowded out by noisy recent episodes.
   - **Exact 0/1 Knapsack DP** over non-pinned eligible candidates (using quantized integer micro-scores `round(final_score * 1e6)`), maximizing total score within remaining token budget rather than greedily taking one bulky mediocre node over three dense high-value facts.
   - **Deterministic complexity guard**: When `n_candidates * remaining_budget > 250_000` DP cells, fall back deterministically to the better of value-density greedy vs. score-order greedy (classic $1/2$-approximation) so large budgets never stall latency.
   - **Causal prerequisite pull**: Pull direct causal ancestors of selected items if budget remains, or swap out strictly lower-value (`< 0.5x` anchor score), non-pinned, non-protected leaves.
3. **Complete eviction accounting**: Every evaluated candidate not selected is recorded in `ProvenanceReceipt.evicted` with a typed `EvictionReason` (`budget_exceeded`, `superseded`, `low_score`, `branch_excluded`, `not_yet_valid`, `layer_excluded`).

## Audit Finding in `v0.4.2`: The Content-Only Accounting Gap

Code review of `v0.4.2` exposed a real discrepancy between the stated invariant and actual rendered prompt size:

- `memory.py` computes `node.token_count = tokenizer.count_tokens(content)` on **raw content only**.
- `compiler.py` checks `used_tokens <= max_tokens` by summing `node.token_count` **before** calling `_render_context(ordered_included, bundle_edges)`.
- `_render_context()` then wraps each item with metadata headers and appends causal edge lines:
  ```text
  [semantic|sem_8597b8cbfb271270|pinned] (db.region is eu-central-1) Primary DB write region is eu-central-1
  [edge] sem_8597b8cbfb271270 --derived_from--> epi_56e6f8b829eb0e55
  ```
- Consequently, while `sum(node.token_count) <= max_tokens` always holds in `v0.4.2`, `tokenizer.count_tokens(bundle.text)` can exceed `max_tokens`—especially under tight budgets (e.g., `64`–`256` tokens) or dense edge subgraphs.
- In addition, `DefaultTokenizer` treats every non-ASCII character as 1 token, underestimating BPE token counts for Chinese/Japanese/Korean text, Emoji/ZWJ sequences, and dense punctuation/JSON payloads.

## Planned Amendment (`v0.5.0`: Strict Rendered-Text Budget)

To make deterministic budget control airtight without sacrificing the zero-dependency stdlib core:

1. **Inject `Tokenizer` into `ContextCompiler`**: Measure per-item **rendered line cost** (header + `(subject predicate value)` + content + newline) during packing rather than raw `content` cost alone.
2. **Budget-aware edge rendering**: Account for `[edge]` lines explicitly—omit lowest-priority edge lines first (or compact headers) when edges would push rendered text over `max_tokens`.
3. **Second-pass final verification & deterministic re-trim**: After `_render_context()`, run `actual_tokens = tokenizer.count_tokens(rendered_text)`. If BPE cross-boundary effects or edge lines push `actual_tokens > max_tokens`, deterministically evict lowest-value non-pinned items (recording `budget_exceeded` in the receipt) and re-render until `actual_tokens <= max_tokens` is strictly satisfied.
4. **Explicit accounting modes**: Distinguish **estimated mode** (built-in pure-stdlib `DefaultTokenizer`, recalibrated for CJK/code/JSON/Emoji) from **exact mode** (pluggable model tokenizer such as an optional `tiktoken` adapter via `pip install episodag[tiktoken]` or custom `Tokenizer`).
5. **Adversarial boundary test suite**: Enforce `tokenizer.count_tokens(bundle.text) <= max_tokens` across English prose, Chinese/CJK, Python/TypeScript code snippets, minified JSON, and multi-codepoint Emoji at tiny (`max_tokens=0, 1, 16, 32`) and large budgets.

## Consequences

- **Before `v0.5.0`**: Users relying on strict prompt ceilings should treat `v0.4.2` `max_tokens` as a *content-token* budget and leave ~25–35% headroom for rendered metadata headers and edge lines.
- **After `v0.5.0`**: `bundle.used_tokens` will reflect the exact token count of `bundle.text` under the active tokenizer, making the hard ceiling invariant empirically verifiable end-to-end.
