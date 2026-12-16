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

## Shared MCP Configuration (Works Out of the Box)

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

## Part A: Seamless `v0.6.0` Workflow (`remember` / `checkpoint` / `handoff` / `resume`)

> **Runnable live MCP script:** Execute [`examples/05_claude_to_codex_handoff.py`](../../examples/05_claude_to_codex_handoff.py) to run this exact two-session Claude Code → Codex MCP handoff end-to-end against one shared SQLite file.

### Day 1 — Claude Code Records Decisions, Failures, Issues, and a Checkpoint

```bash
DB=/path/to/my-app-memory.db

# 1. Pin global style preference & project constraint
episodag remember "Prefer pure stdlib Python 3.11+ with strict mypy typing and focused modules." \
  --db "$DB" --scope global --kind preference \
  --subject user.style --predicate python_conventions --value stdlib-strict-typing --pin --agent claude-code

episodag remember "All app state must stay local on disk with zero external DB daemons." \
  --db "$DB" --project my-app --kind constraint \
  --subject my-app.constraint --predicate storage_mode --value local-only --pin --agent claude-code

# 2. Record initial plan, friction episode, and superseded SQLite decision
episodag remember "Initial plan considered PostgreSQL for storage." \
  --db "$DB" --project my-app --kind decision \
  --subject my-app.storage --predicate engine --value postgresql --agent claude-code

# Capture episode node ID (e.g. epi_...)
episodag remember "PostgreSQL required Docker setup and broke offline single-command CLI onboarding." \
  --db "$DB" --project my-app --kind episode --agent claude-code

episodag remember "Use single-file SQLite WAL + FTS5 instead of PostgreSQL for offline portability." \
  --db "$DB" --project my-app --kind decision \
  --subject my-app.storage --predicate engine --value sqlite \
  --derived-from <epi_id> --file src/episodag/storage.py --agent claude-code

# 3. Record failed attempt, open bug, and structured working checkpoint
episodag remember "Redis cache sidecar rejected: violates offline zero-daemon requirement." \
  --db "$DB" --project my-app --kind failed_attempt --agent claude-code

episodag remember "ASCII-only regex strips CJK tokens during FTS5 search." \
  --db "$DB" --project my-app --kind issue \
  --file src/episodag/storage.py --file src/episodag/scoring.py --agent claude-code

episodag checkpoint --db "$DB" --project my-app --agent claude-code \
  --goal "Ship deterministic local-first search with full CJK support" \
  --completed "Migrated storage plan from PostgreSQL to single-file SQLite WAL + FTS5" \
  --completed "Fixed concurrent WAL reader timeout (busy_timeout=5000)" \
  --pending "Add CJK bigram tokenization to FTS5 sanitizer and TF-IDF scorer" \
  --pending "Write boundary tests for Chinese, JSON, code, and Emoji inputs" \
  --file src/episodag/storage.py --file src/episodag/scoring.py \
  --next-step "Update FTS tokenizer and TF-IDF regex to preserve CJK tokens and add regression tests"

# Generate deterministic, strictly token-bounded handoff dossier (YAML or --format markdown)
episodag handoff --db "$DB" --project my-app --from-agent claude-code --to-agent codex --max-tokens 512
```

Produces a deterministic, strictly token-bounded handoff dossier (verified output from `examples/05_claude_to_codex_handoff.py`):

```yaml
project: my-app
branch: main
checkpoint_id: chk_948ac24a6cb1cce4
from_agent: claude-code
to_agent: codex
generated_at: 2026-12-14T18:35:00Z

current_goal: "Ship deterministic local-first search with full CJK support"
completed_tasks:
  - "Migrated storage plan from PostgreSQL to single-file SQLite WAL + FTS5"
  - "Fixed concurrent WAL reader timeout (busy_timeout=5000)"
pending_tasks:
  - "Add CJK bigram tokenization to FTS5 sanitizer and TF-IDF scorer"
  - "Write boundary tests for Chinese, JSON, code, and Emoji inputs"
architecture_decisions:
  - "Use single-file SQLite WAL + FTS5 instead of PostgreSQL for offline portability. (supersedes: postgresql | derived_from: PostgreSQL required Docker setup and broke offline single-command CLI onboarding.)"
known_issues:
  - "ASCII-only regex strips CJK tokens during FTS5 search."
failed_attempts:
  - "Redis cache sidecar rejected: violates offline zero-daemon requirement."
relevant_files:
  - "src/episodag/storage.py"
  - "src/episodag/scoring.py"
next_steps:
  - "Update FTS tokenizer and TF-IDF regex to preserve CJK tokens and add regression tests"
durable_preferences:
  - "All app state must stay local on disk with zero external DB daemons."
  - "Prefer pure stdlib Python 3.11+ with strict mypy typing and focused modules."
```

### Day 2 — Codex Resumes With One Command (Zero Re-Explanation)

```bash
# Single-call resume (via CLI or MCP `resume`):
episodag resume --db "$DB" --project my-app --agent codex --max-tokens 768 --receipt

# Inspect full belief evolution & supersession timeline for storage engine:
episodag history my-app.storage --db "$DB"

# Inspect why SQLite is selected and PostgreSQL is excluded:
episodag explain "why SQLite instead of PostgreSQL" --db "$DB" --project my-app
```

Codex receives the exact project handoff packet + compiled durable preferences + causal evidence strictly bounded by `max_tokens`, while superseded PostgreSQL beliefs and unrelated projects are automatically excluded and audited in `ProvenanceReceipt` (`superseded` / `scope_excluded`).

---

## Part B: Low-Level Primitives (`ingest` / `compile` / `explain`)

All original low-level commands (`ingest`, `link`, `compile`, `explain`) and `memory_*` MCP tools remain 100% backward-compatible:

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

If Codex wants deeper rationale on why SQLite was chosen, it calls `explain` (or `memory_explain`) on the decision node and receives the complete topological causal chain (`Docker friction episode -> SQLite decision`), plus `supersedes: [PostgreSQL belief]`.
