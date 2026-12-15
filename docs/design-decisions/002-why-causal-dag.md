# ADR 002: Why a Cycle-Enforced Causal DAG Instead of a Flat Vector Store

- **Status:** Accepted
- **Date:** 2026-11-08 (revisited 2026-12-15)
- **Applies to:** `src/episodag/graph.py`, `src/episodag/models.py`, `src/episodag/compiler.py`

---

## Context

In real engineering workflows, isolated facts are rarely enough. Knowing *"the project uses SQLite"* without knowing *why* causes the next AI model to suggest *"let's migrate to PostgreSQL"* the moment it encounters a minor hurdle. Similarly, knowing *"eu-central-1 is primary"* without knowing the incident episode that triggered failover hides whether the change was temporary or intentional.

Flat vector stores retrieve text chunks by surface similarity alone. They cannot answer:
1. **Why** does the agent hold this belief? (What observation or constraint caused it?)
2. **Which prerequisite facts** must enter the context window together so the LLM does not misinterpret a conclusion?
3. **Which old nodes are safe to garbage-collect** without severing the provenance of still-active decisions?

## Decision

Model relationships between memory nodes as a **typed directed graph with strict acyclicity enforced on causal lineage edges**:

- **Lineage edges (strict DAG — `DAG_EDGE_TYPES`)**:
  - `caused_by`: Event/effect $A$ was caused by event/condition $B$.
  - `derived_from`: Semantic belief $A$ was inferred or decided from episode/constraint $B$.
  - `supersedes`: Newer belief $A$ replaced older belief $B$.
- **Epistemic edges (allowed outside the acyclic lineage constraint)**:
  - `supports`: Evidence $A$ corroborates belief $B$.
  - `contradicts`: Node $A$ conflicts with node $B$ (naturally symmetric in epistemic disputes).

Before inserting any edge in `DAG_EDGE_TYPES`, `CausalGraph._find_cycle_if_added()` performs a deterministic BFS from `target_id` over existing lineage edges. If `source_id` is reachable, `CycleError` is raised immediately with the exact offending path. The same check runs across the edge union before any branch `merge()`.

## Alternatives Considered

| Option | Why Not Chosen |
| --- | --- |
| **Flat vector/chunk store (no graph)** | Cannot pull non-overlapping causal prerequisites (e.g., an incident log whose wording doesn't match the query's architecture keywords), cannot trace `explain()`, and cannot distinguish safe GC targets from foundational causes. |
| **Timestamps / linear conversation log only** | Temporal proximity is not causation: two consecutive messages often belong to unrelated tasks, while a decision made today may depend on a constraint established three weeks ago. |
| **Unconstrained property graph (cycles allowed)** | Cycles break topological explanation ordering, complicate termination guarantees in ancestor traversal, and permit incoherent circular justifications ("belief A supersedes B which supersedes A"). |

## Consequences

### Positive
- **Deterministic minimal explanations (`explain()`)**: Topological root-to-target ordering over `caused_by` and `derived_from` yields a human-readable causal chain plus supporting, contradicting, and supersession evidence.
- **Causal context enrichment during compilation**: Both `HybridScorer` (via `causal_proximity` hop boosts) and `ContextCompiler._pull_causal_dependencies()` surface upstream causes even when their lexical overlap with the query is low.
- **Provenance-safe garbage collection (`gc()`)**: When pruning old `working` or superseded nodes, `preserve_causal_ancestors=True` walks lineage edges from all surviving active nodes so foundational root causes are never silently orphaned.
- **Sound branch merges**: `BranchManager.merge()` rejects cross-branch edge unions that would create circular causal lineage (`conflict.kind == "causal_cycle"`).

### Trade-Offs
- **Write-time cycle check cost**: Every lineage edge insert runs a BFS over reachable lineage edges (`O(V + E)` in the reachable component, typically tiny because causal chains are shallow, and skipped for bulk verified loads).
- **Explicit linking required today**: Without an automated extractor (planned as an optional plugin in `v0.7.0`), callers or MCP agents must supply `caused_by` / `derived_from` / `supports` links explicitly to unlock full DAG benefits. If no edges are provided, `episodag` gracefully degrades to bi-temporal lexical/vector retrieval.
