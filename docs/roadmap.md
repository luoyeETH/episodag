# `episodag` Roadmap (`v0.5.0` → `v1.0.0`)

**Value Proposition:** *Switch models. Keep your memory.*
**Long-Term Vision:** *Git for AI Memory.*

---

## Core Architectural Guardrails

Every release from `v0.5.0` through `v1.0.0` adheres to three non-negotiable constraints:

1. **Zero-dependency pure Python stdlib core**: `pip install episodag` requires Python 3.11+ and nothing else—no external database, no mandatory LLM calls, no API keys.
2. **Optional adapters & extras only**: Exact tokenizers (`tiktoken`), local/remote `Embedder` providers, optional auto-extractors, and future UI dependencies remain opt-in extras or PEP 544 plugins.
3. **Local-first, model-agnostic continuity**: All state stays in a single portable SQLite file shared across Claude Code, Codex, Cursor, and any MCP or Python client.

---

## Release Overview

| Version | Status | Core Goal | Target Horizon |
| --- | --- | --- | --- |
| **`v0.5.0`** | **Shipped** | Core reliability, strict rendered token budgets, CJK support, query `explain` & retrieval evaluation suite | Completed |
| **`v0.6.0`** | **Shipped** | Cross-agent shared memory & structured `checkpoint` / `handoff` / `resume` + streamlined CLI/MCP workflows | Completed |
| **`v0.7.0`** | **Shipped** | Memory lifecycle, 4-level scopes (`global`/`workspace`/`project`/`session`), trust provenance & pluggable extractors | Completed |
| **`v0.8.0`** | **Next** | Local visual management UI (`episodag dashboard`) | 2–3 weeks |
| **`v0.9.0`** | Planned | Data migration, export/import, backup & portable sync | 3–4 weeks |
| **`v1.0.0`** | Planned | Stable Python/CLI/MCP APIs, adapter plugin ecosystem & GA release | Feedback-driven |

---

## Detailed Milestones

### `v0.5.0` — Core Reliability, Strict Token Budgets & Evaluation Suite

Harden the deterministic foundation so every technical claim is empirically verifiable:

1. **Truly Strict Rendered Token Budgets ([ADR 003](./design-decisions/003-token-budget-strategy.md))**
   - Inject active `Tokenizer` into `ContextCompiler` and account for rendered item framing (`[layer|node_id|...]`, `(subject predicate value)`) and `[edge]` lines during packing.
   - Perform a post-render token recount on `bundle.text` and deterministically re-trim if rendered tokens exceed `max_tokens`.
   - Explicitly distinguish **estimated mode** (`DefaultTokenizer`, recalibrated for CJK/code/JSON/Emoji) vs. **exact mode** (optional `tiktoken` adapter / custom `Tokenizer`).
   - Add boundary test suite covering Chinese/CJK, Python/TS code, JSON, Emoji/ZWJ, and extreme tight budgets (`0`, `1`, `16`, `32`, `64`).

2. **CJK & Multilingual Lexical Retrieval**
   - Fix ASCII-only regexes in `storage.py` and `scoring.py` and add zero-dep CJK tokenization so Chinese/Japanese/Korean queries match accurately in both FTS5 BM25 and TF-IDF cosine.

3. **Query-Level Memory Retrieval `explain`**
   - Extend `episodag explain` (and MCP `explain`) to accept natural-language queries in addition to `node_id`, producing a clean developer-facing audit of why each memory was selected or excluded:
     ```yaml
     query: "Why did the project choose SQLite?"
     budget: 2048
     used_tokens: 386

     selected:
       - memory: "Project must run offline with zero external daemons"
         score: 0.94
         reason: semantic_match
       - memory: "Rejected PostgreSQL to avoid Docker and setup friction"
         score: 0.89
         reason: causal_dependency
       - memory: "User requires all memory stored locally on disk"
         score: 0.86
         reason: pinned_preference

     excluded:
       - memory: "Early plan used MySQL"
         reason: superseded
     ```

4. **Reproducible Memory Quality Evaluation Suite ([Benchmarks](./benchmarks/README.md))**
   - Measure `Recall@K`, `Precision@K`, `Temporal Accuracy`, `Contradiction Accuracy`, `Token Efficiency`, `Determinism`, `P95 Latency`, and `Memory Footprint`.
   - Benchmark against transparent baselines (direct history concatenation, raw SQLite FTS5, flat vector retrieval, plus adapters for public sets like LongMemEval / LoCoMo and a coding-agent scenario suite).

---

### `v0.6.0` — Cross-Agent Memory Sharing & Handoff (Flagship Feature)

Turn the built-in MCP server into a zero-friction continuity layer across Claude Code, Codex, Cursor, and other MCP clients:

1. **Streamlined Cross-Agent MCP & CLI Interface**
   Keep existing `memory_*` tools backward-compatible while introducing concise, high-level workflow tools:

   | Tool / Command | Purpose |
   | --- | --- |
   | `remember` | Save a memory with scope, layer, causal links, and provenance |
   | `recall` | Retrieve and compile token-bounded context for a query |
   | `forget` | Soft-close or prune a targeted memory safely |
   | `checkpoint` | Snapshot current working goal, progress, open bugs, and next steps |
   | `resume` | Restore the latest checkpoint + relevant durable project/global context |
   | `handoff` | Generate a structured cross-agent handoff packet for another model/tool |
   | `explain` | Explain why memories were selected/excluded for a query or trace a node's causal chain |
   | `history` | Inspect bi-temporal belief evolution and supersession history for a subject |

2. **First-Class Cross-Agent Handoff (`episodag handoff --project my-app` → `episodag resume --project my-app`)**
   Automatically compile a deterministic, token-bounded handoff dossier containing:
   - `Current Goal`
   - `Completed Tasks`
   - `Pending Tasks`
   - `Architecture Decisions` (with causal rationales)
   - `Known Issues`
   - `Failed Attempts`
   - `Relevant Files`
   - `Next Steps`

3. **Real-World Demo & Reproducible Script**
   - End-to-end Claude Code → Codex switch walkthrough proving zero re-explanation continuity (previewed in [docs/case-studies/claude-code-to-codex-handoff.md](./case-studies/claude-code-to-codex-handoff.md)).

---

### `v0.7.0` — Memory Lifecycle, 4-Level Scopes & Trust Provenance

Solve long-term forgetting, preference drift, scoped exceptions, and memory poisoning ([ADR 004](./design-decisions/004-memory-supersession.md)):

1. **Four First-Class Scopes (Schema `v5` Migration)**
   - `global`: Durable personal preferences and invariants.
   - `workspace`: Shared multi-repo / workspace conventions.
   - `project`: Project-specific architecture, constraints, exceptions, and progress.
   - `session`: Ephemeral task-level scratchpad.
   - Hierarchical resolution (`session > project > workspace > global`) so project exceptions override global defaults without overwriting them.

2. **Provenance & Verification Fields**
   - Track `source` (`explicit_user_statement`, `agent_inferred`, `external_document`), `last_verified`, and `memory_type` (`preference`, `decision`, `fact`, `episode`, `failure`, `task`).
   - Guardrails preventing inferred or external-doc memories from silently superseding explicit user statements.

3. **Optional Memory Extraction Plugins**
   - Clean plugin hook for rule-based or optional LLM-assisted extraction from transcripts, while preserving 100% offline/no-LLM core operation.

---

### `v0.8.0` — Local Visual Management UI (`episodag dashboard`)

Give developers a 10-second visual window into what their agents remember via a local-only web UI (`episodag dashboard --db memory.db`):

| View | Capability |
| --- | --- |
| **Overview** | Total memories by scope/layer, growth trends, and token budget analytics |
| **Memory Explorer** | Search, filter, inspect metadata, edit, pin, or forget memories |
| **Knowledge Graph** | Interactive causal DAG explorer (`caused_by`, `derived_from`, `supersedes`, `supports`, `contradicts`) |
| **Timeline** | Bi-temporal belief evolution timeline with `as_of` scrubber |
| **Branches** | Branch tree, visual `diff`, conflict-aware `merge`, and `snapshot` rollback |
| **Playground** | Interactive query simulator showing compiled bundle, token usage, and `ProvenanceReceipt` evictions |
| **Conflicts** | Contradiction queue for reviewing and resolving ambiguous belief conflicts manually |

---

### `v0.9.0` — Data Migration, Backup & Portable Sync

- Deterministic JSONL / Markdown / SQLite bundle export & import (`episodag export` / `episodag import`).
- Safe schema upgrade verification & integrity checks (`episodag doctor`).
- Portable local-first sync recipes (Git-tracked deterministic dumps, encrypted local backups, multi-machine merge workflows without mandatory cloud lock-in).

---

### `v1.0.0` — Stable API, Plugin Ecosystem & GA

- Frozen Python SDK, CLI flags, SQLite schema compatibility guarantees, and MCP tool contracts.
- Documented adapter ecosystem (`Tokenizer`, `Embedder`, `Extractor`, `Exporter` entry points).
- Production release after community feedback and benchmark validation.

---

## Immediate Execution Checklist

- [x] Enforce strict post-render token budgets in `ContextCompiler` (plus CJK/code/JSON/Emoji calibration & tests) — *shipped in `v0.5.0`*.
- [x] Build the reproducible memory quality evaluation benchmark (`Recall@K`, temporal/contradiction accuracy, baselines) — *shipped in `v0.5.0`*.
- [x] Implement `checkpoint`, `handoff`, `resume`, `remember`, `recall`, `forget`, and `history` across CLI, SDK, and MCP Server (Schema `v4`) — *shipped in `v0.6.0`*.
- [x] Publish an end-to-end Claude Code → Codex handoff demo showing live session continuity (`examples/05_claude_to_codex_handoff.py`) — *shipped in `v0.6.0`*.
- [x] Add first-class `global`, `workspace`, `project`, and `session` hierarchical scope precedence, source-trust supersession guardrails, `verify()` / `conflicts()`, and pluggable `MemoryExtractor` plugins (Schema `v5`) — *shipped in `v0.7.0`*.
- [ ] Build the local-only visual management UI (`episodag dashboard` — `v0.8.0`).

---

## Out of Scope

See [docs/limitations.md](./limitations.md#2-explicit-non-goals-what-we-will-not-build) for the explicit list of features `episodag` intentionally will not build (mobile apps, hosted SaaS, custom LLMs, custom vector DBs, multi-tenant RBAC, distributed clusters, or full chat clients).
