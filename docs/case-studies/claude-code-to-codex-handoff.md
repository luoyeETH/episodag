# Case Study: Switching from Claude Code to Codex Without Losing Memory

> **Core Promise:** *Switch models. Keep your memory.*

---

## Scenario

You are building an offline-first CLI service (`my-app`) over two days:

- **Day 1 (Claude Code):**
  - You establish a hard constraint: *all application state must run locally offline with zero external daemons*.
  - You initially consider PostgreSQL, hit Docker and migration setup friction, and pivot to **single-file SQLite WAL**.
  - You try two retry/caching approaches; the Redis-backed cache fails offline requirements and is rejected.
  - You fix a WAL locking bug on concurrent reads, leave an open issue around CJK query tokenization, and plan the next step: *write regression tests for FTS5 query sanitization*.
- **Day 2 (Claude quota exhausted → switch to Codex):**
  - You open **Codex** in the same repository and ask:
    > *"Continue yesterday's work."*

Without shared memory, Codex knows only what is committed to Git—it does **not** know why PostgreSQL and Redis were rejected, which bug is next, what your coding preferences are, or which approaches already failed.

With `episodag`, both Claude Code and Codex connect to the **exact same local SQLite file** (`~/.episodag/my-app.db` or `.episodag/memory.db`) via the built-in zero-dependency MCP server.

---

## Shared MCP Configuration (Works Today in `v0.4.2`)

Point both **Claude Code** and **Codex** (and **Cursor**) at the same database path:

```json
{
  "mcpServers": {
    "episodag": {
      "command": "episodag",
      "args": ["serve-mcp", "--db", "/path/to/my-app-memory.db"]
    }
  }
}
```

---

## Part A: How It Works Today (`v0.4.2`)

### Day 1 — Claude Code Records Decisions, Failures, and Working State

Through MCP (`memory_ingest`) or CLI (`episodag ingest`), Day 1 records durable invariants, episodes, and causal links:

```bash
DB=/path/to/my-app-memory.db
episodag init --db "$DB"

# 1. Pin durable constraints & developer preferences
episodag ingest "All app data must stay local on disk with zero external DB daemons." \
  --db "$DB" --layer semantic \
  --subject my-app.constraint --predicate storage_mode --value local-only --pin

episodag ingest "Prefer pure stdlib Python 3.11+ with strict mypy typing and small focused modules." \
  --db "$DB" --layer semantic \
  --subject user.style --predicate python_conventions --value stdlib-strict-typing --pin

# 2. Record initial plan, friction episode, and superseded decision with causal link
episodag ingest "Initial plan considered PostgreSQL for storage." \
  --db "$DB" --layer semantic \
  --subject my-app.storage --predicate engine --value postgresql \
  --valid-from 2026-12-14T09:00:00Z --recorded-at 2026-12-14T09:00:00Z

# Capture the episode node ID returned by ingest (e.g. epi_...)
episodag ingest "PostgreSQL required Docker setup and broke single-command offline CLI onboarding." \
  --db "$DB" --layer episodic --tag decision --tag sqlite \
  --valid-from 2026-12-14T10:15:00Z --recorded-at 2026-12-14T10:15:00Z

# Supersedes the PostgreSQL belief automatically while linking causal lineage (--derived-from <epi_id>)
episodag ingest "Chose single-file SQLite WAL + FTS5 instead of PostgreSQL for zero-setup offline portability." \
  --db "$DB" --layer semantic \
  --subject my-app.storage --predicate engine --value sqlite \
  --derived-from <epi_id> --tag decision --tag sqlite \
  --valid-from 2026-12-14T10:30:00Z --recorded-at 2026-12-14T10:30:00Z

# 3. Record a rejected attempt and current next steps in working memory
episodag ingest "Failed attempt: Redis cache sidecar rejected because it violates offline zero-daemon constraint." \
  --db "$DB" --layer episodic --tag failed-attempt --tag cache

episodag ingest "Open bug: CJK queries are stripped by ASCII regex in FTS5 sanitizer. Next step: add CJK tokenization + regression tests." \
  --db "$DB" --layer working --tag next-step --tag bug
```

### Day 2 — Codex Resumes with Zero Re-Explanation

When you tell Codex *"Continue yesterday's work"*, Codex calls `memory_compile` over MCP (or you inspect via CLI):

```bash
episodag compile "my-app sqlite storage architecture failed attempts open bug next step" \
  --db "$DB" --max-tokens 256 --receipt
```

What Codex receives deterministically:
1. **Pinned invariants & style preferences** (`local-only` constraint, `stdlib-strict-typing` style).
2. **Active architecture decision** (`engine = sqlite`) **plus** its causal prerequisite episode (`Docker setup broke offline onboarding`) and the `[edge] sem_... --derived_from--> epi_...` lineage.
3. **Failed attempts** (Redis cache sidecar rejected) so Codex does not propose Redis again.
4. **Current working scratchpad** (open CJK bug + exact next step).
5. **Superseded PostgreSQL plan automatically excluded**—and audited in `ProvenanceReceipt.evicted` as `reason: "superseded"`, never confusing Codex about which database is active.

If Codex wants deeper rationale on why SQLite was chosen, it calls `memory_explain` on the decision node and receives the complete topological causal chain (`Docker friction episode -> SQLite decision`), plus `supersedes: [PostgreSQL belief]`.

---

## Part B: Target Seamless UX in `v0.6.0` (`checkpoint` / `handoff` / `resume`)

In `v0.4.2`, the agent (or developer) still chooses `layer`, `subject`/`predicate`/`value`, and `query` manually. `v0.6.0` layers first-class cross-agent continuity commands directly over the same SQLite + causal DAG engine:

```bash
# End of Day 1 (triggered by Claude Code via MCP `handoff` or CLI):
episodag handoff --project my-app
```

Produces a deterministic, structured, token-bounded handoff dossier:

```yaml
project: my-app
branch: main
checkpoint_id: chk_9f2a1b4c
generated_at: 2026-12-14T18:30:00Z

current_goal: "Ship deterministic local-first search with full CJK support"
completed_tasks:
  - "Migrated storage plan from PostgreSQL to single-file SQLite WAL + FTS5"
  - "Fixed concurrent WAL reader timeout (busy_timeout=5000)"
pending_tasks:
  - "Add CJK bigram tokenization to FTS5 sanitizer and TF-IDF scorer"
  - "Write boundary tests for Chinese, JSON, code, and Emoji inputs"
architecture_decisions:
  - "Use SQLite WAL + FTS5 instead of PostgreSQL (derived_from: offline zero-daemon constraint)"
known_issues:
  - "ASCII-only regex drops CJK tokens during search"
failed_attempts:
  - "Redis cache sidecar (rejected: breaks offline zero-daemon requirement)"
relevant_files:
  - "src/episodag/storage.py"
  - "src/episodag/scoring.py"
next_steps:
  - "Update _FTS_TOKEN_RE and _TERM_RE to preserve CJK tokens and add unit tests"
```

```bash
# Start of Day 2 (triggered automatically by Codex via MCP `resume`):
episodag resume --project my-app --max-tokens 1024
```

Codex loads the exact project handoff packet + active `global` user preferences + causal provenance receipts in one call—turning *"Switch models. Keep your memory."* from a manual workflow into a single command.
