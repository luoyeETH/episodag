# ADR 003: Deterministic Token-Budget Context Compilation & Rendered-Budget Enforcement

- **Status:** Accepted (`v0.2.0` core; **Amended & Implemented in `v0.5.0`**)
- **Date:** 2026-11-15 (audited & amended 2026-12-15)
- **Applies to:** `src/episodag/compiler.py`, `src/episodag/tokenizers.py`, `src/episodag/models.py`, `src/episodag/memory.py`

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

## Amendment Implemented in `v0.5.0`: Strict Rendered-Text Budget

All five safeguards shipped in `v0.5.0` while preserving the 100% pure Python stdlib core:

1. **`Tokenizer` injected into `ContextCompiler`**: Packing computes exact rendered line costs (`_render_node_line(...)`) plus pairwise newline overhead `nl_overhead = max(0, count("a\nb") - count("a") - count("b"))` using an effective knapsack budget of `max_tokens + nl_overhead`.
2. **Second-pass post-render verification & deterministic re-trim**: After rendering selected items, `ContextCompiler` recounts `bundle.text` with the active tokenizer. If non-additive BPE merges or header growth still push rendered tokens above `max_tokens`, lowest-priority items are deterministically trimmed (`receipt.trimmed_items`) and logged as `EvictionReason.BUDGET_EXCEEDED` until `rendered_tokens <= max_tokens`.
3. **Budget-aware edge packing**: Induced `[edge]` lines are sorted by causal priority (`caused_by`, `derived_from`, `supersedes`, `supports`, `contradicts`) and appended only while `count_tokens(current_text + "\n" + edge_line) <= max_tokens`, recording skipped edges in `receipt.omitted_edges`.
4. **Explicit `budget_mode` & `tokenizer_mode`**: `compile(..., budget_mode="exact" | "estimated")` distinguishes strict post-render enforcement (default `"exact"`) from fast content-only estimation (`"estimated"`), while `ProvenanceReceipt` records `rendered_tokens`, `content_tokens`, `tokenizer_name`, and `tokenizer_mode` (`DefaultTokenizer` = `"estimated"`; `TiktokenTokenizer` / `CallableTokenizer` = `"exact"`).
5. **Adversarial boundary verification (`tests/test_token_budget_and_explain.py`)**: Verified across English, Chinese/CJK, Python/TS code, minified JSON, multi-codepoint ZWJ Emoji, and non-additive adversarial tokenizers at budgets `0`–`512`.

## Consequences

- `bundle.used_tokens == bundle.rendered_tokens == tokenizer.count_tokens(bundle.text) <= max_tokens` is now an empirically verified hard invariant in default `budget_mode="exact"`.
- Callers needing exact model-specific BPE counting can opt into `TiktokenTokenizer` (`pip install 'episodag[tiktoken]'`) or pass any custom `Tokenizer` without adding mandatory core dependencies.
