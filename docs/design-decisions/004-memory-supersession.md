# ADR 004: Bi-Temporal Belief Supersession & Scoped Preference Evolution

- **Status:** Accepted & Implemented (`v0.1.0` core + `v0.7.0` 4-Level Scopes & Trust Guardrails)
- **Date:** 2026-11-08 (completed 2026-12-17 in `v0.7.0`)
- **Applies to:** `src/episodag/graph.py`, `src/episodag/storage.py`, `src/episodag/models.py`, `src/episodag/compiler.py`, `src/episodag/extractors.py`

---

## Context

The hardest failure mode in long-term AI memory is not forgetting—it is **remembering stale or conflicting facts as if they were all simultaneously true**.

Consider a realistic developer timeline over nine months:

| Month | User Statement | Correct Memory Interpretation |
| --- | --- | --- |
| January | *"I mostly use Python."* | Historical default preference (`valid_from = Jan`). |
| March | *"I've been learning Go lately."* | Learning activity / episodic observation — **does not** overwrite the default backend language. |
| June | *"Default to Go for backend projects from now on."* | Supersedes the January global default (`valid_to = Jun` on old belief, `SUPERSEDES` edge to old node). |
| September | *"This specific project is an exception—use Python here."* | **Project-scoped override** — does **not** supersede the June global Go default. |

Naive memory systems fail this scenario in one of two ways:
- **Append-only vector stores** return all four chunks together, leaving the LLM confused about whether to write Go or Python.
- **Overwrite-in-place key-value stores** destroy history—losing *why* older decisions were made and conflating a project exception with a global preference flip.

## Decision

### 1. Non-Destructive Bi-Temporal Supersession (Implemented in `v0.1.0`–`v0.4.2`)

Semantic beliefs never silently overwrite prior records. When a new active semantic node is ingested with a `subject`, `CausalGraph.reconcile_belief()` queries active beliefs on the same branch and runs deterministic contradiction detection (`beliefs_contradict()`):

1. **Structured value conflict**: Same `(subject, predicate)` with distinct non-empty `value` (unless predicate is multi-valued such as `has`, `contains`, `tag`, `dependency`, or `metadata["multi_valued"] = True`).
2. **Polarity / negation flip**: Explicit antonym pairs (`enabled`/`disabled`, `allow`/`deny`, `read-only`/`read-write`, etc.) or English negation mismatch on the same subject.
3. **Functional predicate divergence**: Same single-valued `(subject, predicate)` with different content.

When a contradiction is detected and `auto_supersede=True` with `new.valid_from >= old.valid_from`:
- The old belief is **closed**, not deleted: `old.valid_to = new.valid_from`, `old.superseded_by = new.node_id`.
- Two edges are written atomically: `new --supersedes--> old` and `new --contradicts--> old`.
- Subsequent `compile(..., as_of=now)` excludes the old node and audits it in `ProvenanceReceipt.evicted` with `reason = "superseded"`, while `as_of=<earlier>` time-travel queries still reconstruct the historical state accurately.

### 2. Implemented `v0.7.0` Lifecycle, Scope & Trust Extensions

To handle the full Jan–Sep scenario natively without manual subject-naming conventions:

1. **Four first-class scopes** (additive Schema `v5` columns `scope` + `scope_id`):
   - `global`: Durable personal preferences and invariants (e.g., default backend language = Go).
   - `workspace`: Shared multi-repo / organization conventions.
   - `project`: Project-specific architecture, decisions, and overrides (e.g., `project:legacy-ml` overrides language = Python **without** closing the `global` Go belief).
   - `session`: Ephemeral task-level scratchpad isolated from long-term beliefs.
   Supersession reconciles within the **same `(scope, scope_id, subject, predicate)`**, while `ContextCompiler` resolves active context hierarchically (`session > project > workspace > global`) and audits shadowed defaults as `EvictionReason.SCOPE_OVERRIDDEN`.

2. **Source trust provenance & verification freshness**:
   ```yaml
   memory:
     content: Default to Go for backend projects
     scope: global
     type: preference
     confidence: 0.95
     source: explicit_user_statement   # vs. agent_inferred | external_document
     valid_from: 2026-06-01
     valid_to: null
     supersedes: sem_001
     last_verified: 2026-09-01
   ```
   Separating `explicit_user_statement` > `agent_inferred` > `external_document` prevents low-confidence model guesses or third-party READMEs from silently superseding explicit user preferences (auditing blocked writes via `CONTRADICTS` edges with `blocked_by="source_trust_guardrail"`, surfacing them via `conflicts()`, and evicting them in `compile()` as `EvictionReason.TRUST_BLOCKED` until explicitly promoted with `verify()`). See `examples/06_scoped_preferences_and_trust_guardrails.py`.

## Alternatives Considered

| Option | Why Not Chosen |
| --- | --- |
| **Delete-on-update** | Destroys auditability, breaks bi-temporal debugging (`as_of`), and makes accidental supersession unrecoverable. |
| **LLM-judge reconciliation on every write** | Introduces non-determinism, API latency, token cost, and offline breakage on the core write path. LLM extraction/reconciliation belongs in an *optional* plugin layer (`v0.7.0`), never as a hard requirement for core storage. |

## Consequences

### Positive
- Full audit trail of how beliefs evolved over time (`explain()` shows both `supersedes` and `superseded_by`).
- Stale beliefs never pollute current compiled context, yet remain verifiable for historical replay and post-mortems.
- Deterministic behavior: identical writes always produce identical supersession states.

### Trade-Offs
- Rule-based `beliefs_contradict()` is intentionally conservative on free-form text without structured `(subject, predicate, value)` keys to avoid false-positive supersession; optional LLM extractors can attach via `MemoryExtractor` / `CallableExtractor` without introducing core dependencies.
