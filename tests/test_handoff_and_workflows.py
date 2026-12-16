"""Comprehensive v0.6.0 tests for cross-agent workflows: remember, recall, forget, checkpoint, handoff, resume, history."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from episodag import (
    SCHEMA_VERSION,
    DefaultTokenizer,
    Episodag,
    EvictionReason,
    MemoryLayer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return env


def _rpc(
    proc: subprocess.Popen[bytes],
    payload: dict[str, object],
) -> dict[str, object] | None:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()
    if "id" not in payload:
        return None
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"MCP server closed unexpectedly: {stderr}")
    return json.loads(line.decode("utf-8"))


class TestHandoffAndCrossAgentWorkflows(unittest.TestCase):
    def _seed_claude_session(self, mem: Episodag) -> dict[str, str]:
        pref = mem.remember(
            "Prefer pure stdlib Python 3.11+ with strict mypy typing.",
            scope="global",
            kind="preference",
            subject="user.style",
            predicate="python",
            value="stdlib-strict",
            pinned=True,
            agent="claude-code",
            valid_from="2026-12-14T08:00:00Z",
            recorded_at="2026-12-14T08:00:00Z",
        )
        constraint = mem.remember(
            "All state must stay local on disk with zero external DB daemons.",
            project="my-app",
            kind="constraint",
            subject="my-app.constraint",
            predicate="storage_mode",
            value="local-only",
            pinned=True,
            agent="claude-code",
            valid_from="2026-12-14T08:30:00Z",
            recorded_at="2026-12-14T08:30:00Z",
        )
        old_pg = mem.remember(
            "Initial plan considered PostgreSQL for storage.",
            project="my-app",
            kind="decision",
            subject="my-app.storage",
            predicate="engine",
            value="postgresql",
            agent="claude-code",
            valid_from="2026-12-14T09:00:00Z",
            recorded_at="2026-12-14T09:00:00Z",
        )
        friction = mem.remember(
            "PostgreSQL required Docker setup and broke offline CLI onboarding.",
            project="my-app",
            kind="episode",
            agent="claude-code",
            valid_from="2026-12-14T10:15:00Z",
            recorded_at="2026-12-14T10:15:00Z",
        )
        sqlite_dec = mem.remember(
            "Chose single-file SQLite WAL + FTS5 for zero-setup offline portability.",
            project="my-app",
            kind="decision",
            subject="my-app.storage",
            predicate="engine",
            value="sqlite",
            derived_from=[friction.node_id],
            files=["src/episodag/storage.py"],
            agent="claude-code",
            valid_from="2026-12-14T10:30:00Z",
            recorded_at="2026-12-14T10:30:00Z",
        )
        failed_redis = mem.remember(
            "Redis cache sidecar rejected because it breaks offline zero-daemon constraint.",
            project="my-app",
            kind="failed_attempt",
            agent="claude-code",
            valid_from="2026-12-14T11:00:00Z",
            recorded_at="2026-12-14T11:00:00Z",
        )
        cjk_bug = mem.remember(
            "Open bug: ASCII-only regex drops CJK 中文 tokens during FTS5 search 🚀.",
            project="my-app",
            kind="issue",
            files=["src/episodag/scoring.py"],
            agent="claude-code",
            valid_from="2026-12-14T15:00:00Z",
            recorded_at="2026-12-14T15:00:00Z",
        )
        other_proj = mem.remember(
            "Other project uses ClickHouse for telemetry analytics.",
            project="other-app",
            kind="decision",
            subject="other-app.storage",
            predicate="engine",
            value="clickhouse",
            agent="claude-code",
            valid_from="2026-12-14T12:00:00Z",
            recorded_at="2026-12-14T12:00:00Z",
        )
        chk = mem.checkpoint(
            project="my-app",
            agent="claude-code",
            goal="Ship deterministic local-first search with full CJK support",
            completed_tasks=[
                "Migrated storage plan from PostgreSQL to SQLite WAL + FTS5",
                "Fixed WAL busy_timeout concurrency contention",
            ],
            pending_tasks=[
                "Add CJK bigram tokenization to FTS5 sanitizer and TF-IDF scorer",
                "Write boundary tests for CJK, JSON, code, and Emoji inputs",
            ],
            relevant_files=["src/episodag/storage.py", "src/episodag/scoring.py"],
            next_steps=[
                "Update FTS sanitizer and TF-IDF regex to preserve CJK tokens",
            ],
            created_at="2026-12-14T18:30:00Z",
        )
        return {
            "pref": pref.node_id,
            "constraint": constraint.node_id,
            "old_pg": old_pg.node_id,
            "friction": friction.node_id,
            "sqlite_dec": sqlite_dec.node_id,
            "failed_redis": failed_redis.node_id,
            "cjk_bug": cjk_bug.node_id,
            "other_proj": other_proj.node_id,
            "checkpoint_id": chk.checkpoint_id,
        }

    def test_remember_smart_layer_inference_and_project_isolation_in_recall(self) -> None:
        with Episodag(":memory:") as mem:
            ids = self._seed_claude_session(mem)

            self.assertEqual(mem.get(ids["sqlite_dec"]).layer, MemoryLayer.SEMANTIC)  # type: ignore[union-attr]
            self.assertEqual(mem.get(ids["failed_redis"]).layer, MemoryLayer.EPISODIC)  # type: ignore[union-attr]

            nxt = mem.remember(
                "Add regression test for CJK tokenization",
                project="my-app",
                kind="next_step",
                valid_from="2026-12-14T18:40:00Z",
                recorded_at="2026-12-14T18:40:00Z",
            )
            self.assertEqual(nxt.layer, MemoryLayer.WORKING)
            self.assertEqual(nxt.metadata["project"], "my-app")
            self.assertEqual(nxt.metadata["scope"], "project")
            self.assertIn("project:my-app", nxt.tags)

            with self.assertRaises(ValueError):
                mem.remember("Bad scope", scope="invalid-scope")

            # Recall scoped to my-app excludes other-app with SCOPE_EXCLUDED while keeping global pref.
            bundle = mem.recall(
                "storage engine ClickHouse SQLite Python",
                project="my-app",
                max_tokens=512,
                as_of="2026-12-15T09:00:00Z",
            )
            inc_ids = {i.node.node_id for i in bundle.items}
            ev_map = {e.node_id: e.reason for e in bundle.receipt.evicted}

            self.assertIn(ids["sqlite_dec"], inc_ids)
            self.assertIn(ids["pref"], inc_ids)
            self.assertNotIn(ids["other_proj"], inc_ids)
            self.assertEqual(ev_map.get(ids["other_proj"]), EvictionReason.SCOPE_EXCLUDED)
            self.assertEqual(ev_map.get(ids["old_pg"]), EvictionReason.SUPERSEDED)

    def test_forget_soft_and_hard_safety_guards_and_bitemporal_history(self) -> None:
        with Episodag(":memory:") as mem:
            pin = mem.remember(
                "Never disable foreign keys",
                scope="global",
                kind="preference",
                subject="db.fk",
                predicate="enabled",
                value="true",
                pinned=True,
                valid_from="2026-12-01T00:00:00Z",
                recorded_at="2026-12-01T00:00:00Z",
            )
            cause = mem.remember(
                "Observed orphaned rows during dry run",
                project="my-app",
                valid_from="2026-12-02T00:00:00Z",
                recorded_at="2026-12-02T00:00:00Z",
            )
            active_dec = mem.remember(
                "Enforce cascade deletes on branch tables",
                project="my-app",
                subject="my-app.fk_policy",
                predicate="mode",
                value="cascade",
                derived_from=[cause.node_id],
                valid_from="2026-12-03T00:00:00Z",
                recorded_at="2026-12-03T00:00:00Z",
            )
            temp_note = mem.remember(
                "Temporary note: try disabling WAL for benchmarks",
                project="my-app",
                subject="my-app.bench_note",
                predicate="status",
                value="trial",
                valid_from="2026-12-04T00:00:00Z",
                recorded_at="2026-12-04T00:00:00Z",
            )

            # Pinned node is protected unless force=True.
            res_pin = mem.forget(pin.node_id, as_of="2026-12-05T00:00:00Z")
            self.assertEqual(res_pin.affected_nodes, ())
            self.assertEqual(res_pin.preserved_nodes, (pin.node_id,))

            # Soft-forgetting temp_note closes valid_to while preserving bi-temporal history.
            res_soft = mem.forget(
                temp_note.node_id,
                reason="no longer relevant",
                as_of="2026-12-05T00:00:00Z",
            )
            self.assertEqual(res_soft.mode, "soft")
            self.assertEqual(res_soft.affected_nodes, (temp_note.node_id,))
            self.assertEqual(res_soft.deleted_edges, 0)

            after_forget = mem.recall(
                "disabling WAL benchmarks",
                project="my-app",
                max_tokens=256,
                as_of="2026-12-06T00:00:00Z",
            )
            self.assertNotIn(temp_note.node_id, [i.node.node_id for i in after_forget.items])

            # Bi-temporal history at Dec 4 still sees temp_note active; Dec 6 shows forgotten.
            hist_before = mem.history("my-app.bench_note", as_of="2026-12-04T12:00:00Z")
            hist_after = mem.history("my-app.bench_note", as_of="2026-12-06T00:00:00Z")
            self.assertEqual(hist_before.entries[0].status, "active")
            self.assertEqual(hist_after.entries[0].status, "forgotten")

            # Hard forget protects causal ancestors of active nodes unless force=True.
            res_anc = mem.forget(cause.node_id, hard=True)
            self.assertEqual(res_anc.affected_nodes, ())
            self.assertEqual(res_anc.preserved_nodes, (cause.node_id,))
            self.assertIsNotNone(mem.get(cause.node_id))

            # Force hard-delete removes target and cascading incident edges cleanly.
            res_force = mem.forget(cause.node_id, hard=True, force=True)
            self.assertEqual(res_force.affected_nodes, (cause.node_id,))
            self.assertGreaterEqual(res_force.deleted_edges, 1)
            self.assertIsNone(mem.get(cause.node_id))
            self.assertIsNotNone(mem.get(active_dec.node_id))

            # Subject-based forget works and missing args raise ValueError.
            res_subj = mem.forget(subject="my-app.fk_policy", as_of="2026-12-06T00:00:00Z")
            self.assertEqual(res_subj.affected_nodes, (active_dec.node_id,))
            with self.assertRaises(ValueError):
                mem.forget()

    def test_checkpoint_branch_isolation_snapshot_rollback_and_merge(self) -> None:
        with Episodag(":memory:") as mem:
            c1 = mem.checkpoint(
                project="my-app",
                agent="claude-code",
                goal="Initial goal on main",
                next_steps=["Step 1"],
                created_at="2026-12-14T10:00:00Z",
            )
            self.assertIsNotNone(mem.get_checkpoint(c1.checkpoint_id))
            self.assertIsNotNone(c1.node_id)
            self.assertEqual(mem.stats().checkpoint_count, 1)

            snap = mem.snapshot(branch="main", label="before-c2", created_at="2026-12-14T10:05:00Z")
            mem.fork("exp", from_branch="main", forked_at="2026-12-14T10:06:00Z")
            c_exp = mem.checkpoint(
                project="my-app",
                agent="codex",
                goal="Experimental branch goal",
                next_steps=["Try alternative parser"],
                branch="exp",
                created_at="2026-12-14T11:00:00Z",
            )

            # Isolation: exp sees c1 & c_exp, main sees only c1.
            self.assertEqual(len(mem.list_checkpoints(project="my-app", branch="main")), 1)
            self.assertEqual(len(mem.list_checkpoints(project="my-app", branch="exp")), 2)

            # Rollback restores checkpoints to snapshot state cleanly.
            c_main2 = mem.checkpoint(
                project="my-app",
                goal="Temporary main checkpoint",
                created_at="2026-12-14T10:30:00Z",
            )
            self.assertIsNotNone(mem.get_checkpoint(c_main2.checkpoint_id, branch="main"))
            mem.rollback(snap.snapshot_id)
            self.assertIsNone(mem.get_checkpoint(c_main2.checkpoint_id, branch="main"))
            self.assertIsNotNone(mem.get_checkpoint(c1.checkpoint_id, branch="main"))

            # Merging exp into main brings over c_exp cleanly.
            mem.merge("exp", target="main")
            self.assertIsNotNone(mem.get_checkpoint(c_exp.checkpoint_id, branch="main"))

    def test_handoff_packet_structure_causal_rationales_and_strict_token_budgets(self) -> None:
        tok = DefaultTokenizer()
        with Episodag(":memory:", tokenizer=tok) as mem:
            ids = self._seed_claude_session(mem)

            pkt = mem.handoff(
                project="my-app",
                from_agent="claude-code",
                to_agent="codex",
                max_tokens=1024,
                as_of="2026-12-14T18:35:00Z",
                output_format="yaml",
            )
            pkt_repeat = mem.handoff(
                project="my-app",
                from_agent="claude-code",
                to_agent="codex",
                max_tokens=1024,
                as_of="2026-12-14T18:35:00Z",
                output_format="yaml",
            )
            self.assertEqual(pkt.determinism_hash, pkt_repeat.determinism_hash)
            self.assertEqual(pkt.text, pkt_repeat.text)
            self.assertEqual(pkt.checkpoint_id, ids["checkpoint_id"])
            self.assertEqual(pkt.current_goal, "Ship deterministic local-first search with full CJK support")
            self.assertEqual(len(pkt.completed_tasks), 2)
            self.assertEqual(len(pkt.pending_tasks), 2)
            self.assertEqual(len(pkt.architecture_decisions), 1)
            dec = pkt.architecture_decisions[0]
            self.assertEqual(dec.node_id, ids["sqlite_dec"])
            self.assertIn("postgresql", dec.supersedes)
            self.assertTrue(any("Docker" in r for r in dec.rationales))
            self.assertTrue(any("CJK" in i for i in pkt.known_issues))
            self.assertTrue(any("Redis" in f for f in pkt.failed_attempts))
            self.assertIn("src/episodag/storage.py", pkt.relevant_files)
            self.assertEqual(len(pkt.next_steps), 1)
            self.assertTrue(any("strict mypy" in p for p in pkt.durable_preferences))
            # Must never leak ClickHouse from other-app!
            self.assertNotIn("ClickHouse", pkt.text)

            # Strict post-render token budget invariant across tight & roomy budgets and both formats.
            for fmt in ("yaml", "markdown"):
                for budget in (0, 1, 8, 16, 32, 64, 96, 128, 256, 512, 1024):
                    h = mem.handoff(
                        project="my-app",
                        max_tokens=budget,
                        as_of="2026-12-14T18:35:00Z",
                        budget_mode="exact",
                        output_format=fmt,  # type: ignore[arg-type]
                    )
                    actual = tok.count_tokens(h.text) if h.text else 0
                    self.assertLessEqual(
                        actual,
                        budget,
                        f"Handoff exceeded budget={budget} fmt={fmt}: actual={actual}\n{h.text}",
                    )
                    self.assertEqual(h.used_tokens, actual)

    def test_resume_combines_handoff_and_compiled_context_under_strict_budget(self) -> None:
        tok = DefaultTokenizer()
        with Episodag(":memory:", tokenizer=tok) as mem:
            ids = self._seed_claude_session(mem)

            rpkt = mem.resume(
                project="my-app",
                agent="codex",
                max_tokens=1024,
                as_of="2026-12-15T09:00:00Z",
            )
            rpkt_repeat = mem.resume(
                project="my-app",
                agent="codex",
                max_tokens=1024,
                as_of="2026-12-15T09:00:00Z",
            )
            self.assertEqual(rpkt.determinism_hash, rpkt_repeat.determinism_hash)
            self.assertEqual(rpkt.text, rpkt_repeat.text)
            self.assertIsNotNone(rpkt.checkpoint)
            assert rpkt.checkpoint is not None
            self.assertEqual(rpkt.checkpoint.checkpoint_id, ids["checkpoint_id"])
            self.assertIn("SQLite WAL + FTS5", rpkt.text)
            self.assertIn("Redis cache sidecar", rpkt.text)
            self.assertNotIn("ClickHouse", rpkt.text)
            self.assertLessEqual(rpkt.used_tokens, 1024)

            for budget in (0, 16, 32, 64, 128, 256, 512, 1024):
                r = mem.resume(
                    project="my-app",
                    query="SQLite CJK search bug",
                    agent="codex",
                    max_tokens=budget,
                    as_of="2026-12-15T09:00:00Z",
                    budget_mode="exact",
                )
                actual = tok.count_tokens(r.text) if r.text else 0
                self.assertLessEqual(
                    actual,
                    budget,
                    f"Resume exceeded budget={budget}: actual={actual}\n{r.text}",
                )
                self.assertEqual(r.used_tokens, actual)

    def test_history_chronological_bitemporal_evolution(self) -> None:
        with Episodag(":memory:") as mem:
            b1 = mem.remember(
                "Storage engine is MySQL",
                project="my-app",
                subject="my-app.storage",
                predicate="engine",
                value="mysql",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            b2 = mem.remember(
                "Storage engine is SQLite WAL",
                project="my-app",
                subject="my-app.storage",
                predicate="engine",
                value="sqlite",
                valid_from="2026-02-01T00:00:00Z",
                recorded_at="2026-02-01T00:00:00Z",
            )
            b3 = mem.remember(
                "Future planned engine is DuckDB",
                project="my-app",
                subject="my-app.storage",
                predicate="engine",
                value="duckdb",
                valid_from="2026-06-01T00:00:00Z",
                recorded_at="2026-03-01T00:00:00Z",
                auto_supersede=False,
            )

            h_mar = mem.history("my-app.storage", as_of="2026-03-15T00:00:00Z")
            self.assertEqual(
                [(e.node.node_id, e.status) for e in h_mar.entries],
                [
                    (b1.node_id, "superseded"),
                    (b2.node_id, "active"),
                    (b3.node_id, "not_yet_valid"),
                ],
            )
            self.assertEqual(h_mar.active_node_ids, (b2.node_id,))
            self.assertEqual(h_mar.entries[1].supersedes, (b1.node_id,))
            self.assertEqual(h_mar.entries[0].superseded_by, b2.node_id)

            text = h_mar.format_text()
            self.assertIn("history: my-app.storage", text)
            self.assertIn("[SUPERSEDED]", text)
            self.assertIn("[ACTIVE]", text)
            self.assertIn("[NOT_YET_VALID]", text)

    def test_v3_to_v4_migration_preserves_existing_data_and_enables_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v3.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL NOT NULL, description TEXT NOT NULL);
                CREATE TABLE branches (name TEXT PRIMARY KEY, parent_branch TEXT, forked_at REAL NOT NULL, description TEXT NOT NULL DEFAULT '');
                CREATE TABLE nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    branch TEXT NOT NULL REFERENCES branches(name) ON DELETE CASCADE,
                    node_id TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    content TEXT NOT NULL,
                    subject TEXT NOT NULL DEFAULT '',
                    predicate TEXT NOT NULL DEFAULT '',
                    value TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    token_count INTEGER NOT NULL DEFAULT 1,
                    valid_from REAL NOT NULL,
                    valid_to REAL,
                    recorded_at REAL NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    tags_text TEXT NOT NULL DEFAULT '',
                    search_terms TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    content_hash TEXT NOT NULL,
                    superseded_by TEXT,
                    UNIQUE(branch, node_id)
                );
                CREATE TABLE edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    branch TEXT NOT NULL,
                    edge_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    recorded_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE(branch, edge_id)
                );
                CREATE TABLE kv_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE snapshots (snapshot_id TEXT PRIMARY KEY, branch TEXT NOT NULL, created_at REAL NOT NULL, label TEXT NOT NULL DEFAULT '');
                CREATE TABLE snapshot_nodes (
                    snapshot_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    content TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    pinned INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    valid_from REAL NOT NULL,
                    valid_to REAL,
                    recorded_at REAL NOT NULL,
                    tags_json TEXT NOT NULL,
                    tags_text TEXT NOT NULL,
                    search_terms TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    superseded_by TEXT,
                    PRIMARY KEY (snapshot_id, node_id)
                );
                CREATE TABLE snapshot_edges (
                    snapshot_id TEXT NOT NULL,
                    edge_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    weight REAL NOT NULL,
                    recorded_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (snapshot_id, edge_id)
                );
                CREATE TABLE node_embeddings (
                    branch TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (branch, node_id, model)
                );
                CREATE VIRTUAL TABLE nodes_fts USING fts5(
                    content, subject, predicate, value, tags_text, search_terms,
                    content='nodes', content_rowid='id', tokenize='porter unicode61'
                );
                INSERT INTO branches VALUES ('main', NULL, 100.0, 'main');
                INSERT INTO kv_state VALUES ('current_branch', 'main');
                INSERT INTO schema_migrations VALUES (1, 100.0, 'v1');
                INSERT INTO schema_migrations VALUES (2, 100.0, 'v2');
                INSERT INTO schema_migrations VALUES (3, 100.0, 'v3');
                INSERT INTO nodes(branch, node_id, layer, content, valid_from, recorded_at, content_hash)
                VALUES ('main', 'sem_v3_keep', 'semantic', 'Legacy v3 SQLite invariant', 100.0, 100.0, 'h1');
                INSERT INTO nodes_fts(nodes_fts) VALUES ('rebuild');
                """
            )
            conn.commit()
            conn.close()

            with Episodag(db_path) as mem:
                self.assertEqual(mem.storage.schema_version(), SCHEMA_VERSION)
                self.assertIsNotNone(mem.get("sem_v3_keep"))
                chk = mem.checkpoint(project="legacy", goal="Migrated cleanly", created_at=200.0)
                pkt = mem.handoff(project="legacy", as_of=250.0)
                self.assertEqual(pkt.checkpoint_id, chk.checkpoint_id)
                self.assertEqual(pkt.current_goal, "Migrated cleanly")

    def test_cli_v060_cross_agent_workflow_end_to_end(self) -> None:
        def _cli(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "episodag", *args],
                capture_output=True,
                text=True,
                env=_sub_env(),
                check=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli_v060.db")

            r1 = _cli(
                "remember",
                "Initial storage plan used PostgreSQL",
                "--db",
                db,
                "--project",
                "my-app",
                "--kind",
                "decision",
                "--subject",
                "my-app.storage",
                "--predicate",
                "engine",
                "--value",
                "postgresql",
                "--valid-from",
                "2026-12-14T09:00:00Z",
                "--recorded-at",
                "2026-12-14T09:00:00Z",
                "--json",
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)

            r2 = _cli(
                "remember",
                "Switched to SQLite WAL + FTS5 for zero-daemon portability",
                "--db",
                db,
                "--project",
                "my-app",
                "--kind",
                "decision",
                "--subject",
                "my-app.storage",
                "--predicate",
                "engine",
                "--value",
                "sqlite",
                "--file",
                "src/episodag/storage.py",
                "--agent",
                "claude-code",
                "--valid-from",
                "2026-12-14T10:30:00Z",
                "--recorded-at",
                "2026-12-14T10:30:00Z",
                "--json",
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            sqlite_id = json.loads(r2.stdout)["node_id"]

            r_chk = _cli(
                "checkpoint",
                "--db",
                db,
                "--project",
                "my-app",
                "--agent",
                "claude-code",
                "--goal",
                "Finish cross-agent handoff CLI",
                "--completed",
                "Selected SQLite WAL",
                "--pending",
                "Run regression tests",
                "--issue",
                "Need CJK coverage",
                "--failed",
                "Redis sidecar rejected",
                "--file",
                "src/episodag/handoff.py",
                "--next-step",
                "Execute unittest suite",
                "--created-at",
                "2026-12-14T18:00:00Z",
                "--json",
            )
            self.assertEqual(r_chk.returncode, 0, r_chk.stderr)
            chk_id = json.loads(r_chk.stdout)["checkpoint_id"]

            r_list = _cli("checkpoint", "--list", "--project", "my-app", "--db", db)
            self.assertEqual(r_list.returncode, 0, r_list.stderr)
            self.assertIn(chk_id, r_list.stdout)

            r_hnd = _cli(
                "handoff",
                "--db",
                db,
                "--project",
                "my-app",
                "--from-agent",
                "claude-code",
                "--to-agent",
                "codex",
                "--max-tokens",
                "512",
                "--as-of",
                "2026-12-14T18:05:00Z",
            )
            self.assertEqual(r_hnd.returncode, 0, r_hnd.stderr)
            self.assertIn("project: my-app", r_hnd.stdout)
            self.assertIn("Finish cross-agent handoff CLI", r_hnd.stdout)
            self.assertIn("SQLite WAL + FTS5", r_hnd.stdout)

            r_hnd_md = _cli(
                "handoff",
                "--db",
                db,
                "--project",
                "my-app",
                "--format",
                "markdown",
                "--as-of",
                "2026-12-14T18:05:00Z",
            )
            self.assertEqual(r_hnd_md.returncode, 0, r_hnd_md.stderr)
            self.assertIn("# Handoff Packet: my-app", r_hnd_md.stdout)
            self.assertIn("## Architecture Decisions", r_hnd_md.stdout)

            r_res = _cli(
                "resume",
                "--db",
                db,
                "--project",
                "my-app",
                "--agent",
                "codex",
                "--max-tokens",
                "512",
                "--as-of",
                "2026-12-15T09:00:00Z",
                "--receipt",
            )
            self.assertEqual(r_res.returncode, 0, r_res.stderr)
            self.assertIn("Resume Budget & Context Receipt", r_res.stdout)
            self.assertIn("Finish cross-agent handoff CLI", r_res.stdout)

            r_rec = _cli(
                "recall",
                "SQLite WAL",
                "--db",
                db,
                "--project",
                "my-app",
                "--max-tokens",
                "256",
                "--as-of",
                "2026-12-15T09:00:00Z",
                "--json",
            )
            self.assertEqual(r_rec.returncode, 0, r_rec.stderr)
            self.assertIn(sqlite_id, [i["node_id"] for i in json.loads(r_rec.stdout)["items"]])

            r_hist = _cli(
                "history",
                "my-app.storage",
                "--db",
                db,
                "--as-of",
                "2026-12-15T09:00:00Z",
            )
            self.assertEqual(r_hist.returncode, 0, r_hist.stderr)
            self.assertIn("[SUPERSEDED]", r_hist.stdout)
            self.assertIn("[ACTIVE]", r_hist.stdout)

            r_fgt = _cli(
                "forget",
                sqlite_id,
                "--db",
                db,
                "--reason",
                "archived",
                "--as-of",
                "2026-12-16T00:00:00Z",
                "--json",
            )
            self.assertEqual(r_fgt.returncode, 0, r_fgt.stderr)
            self.assertEqual(json.loads(r_fgt.stdout)["affected_nodes"], [sqlite_id])

    def test_mcp_two_session_claude_to_codex_handoff_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "shared_mcp.db"

            # Session 1: Claude Code saves memories + checkpoint + handoff.
            p1 = subprocess.Popen(
                [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_sub_env(),
            )
            try:
                _rpc(p1, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                _rpc(p1, {"jsonrpc": "2.0", "method": "notifications/initialized"})

                r_rem = _rpc(
                    p1,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "remember",
                            "arguments": {
                                "content": "Use SQLite WAL + FTS5 for zero-dependency offline persistence.",
                                "project": "my-app",
                                "kind": "decision",
                                "subject": "my-app.storage",
                                "predicate": "engine",
                                "value": "sqlite",
                                "agent": "claude-code",
                                "valid_from": "2026-12-14T10:00:00Z",
                                "recorded_at": "2026-12-14T10:00:00Z",
                            },
                        },
                    },
                )
                assert r_rem is not None
                node_id = r_rem["result"]["structuredContent"]["node"]["node_id"]  # type: ignore[index]

                r_chk = _rpc(
                    p1,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "checkpoint",
                            "arguments": {
                                "project": "my-app",
                                "agent": "claude-code",
                                "goal": "Ship v0.6.0 cross-agent handoff",
                                "pending_tasks": ["Verify Codex MCP resume"],
                                "next_steps": ["Run MCP resume tool"],
                                "created_at": "2026-12-14T18:00:00Z",
                            },
                        },
                    },
                )
                assert r_chk is not None
                self.assertFalse(r_chk["result"]["isError"])  # type: ignore[index]
                chk_id = r_chk["result"]["structuredContent"]["checkpoint"]["checkpoint_id"]  # type: ignore[index]

                r_hnd = _rpc(
                    p1,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "handoff",
                            "arguments": {
                                "project": "my-app",
                                "from_agent": "claude-code",
                                "to_agent": "codex",
                                "max_tokens": 512,
                                "as_of": "2026-12-14T18:05:00Z",
                            },
                        },
                    },
                )
                assert r_hnd is not None
                self.assertEqual(r_hnd["result"]["structuredContent"]["checkpoint_id"], chk_id)  # type: ignore[index]
            finally:
                if p1.stdin:
                    p1.stdin.close()
                if p1.stdout:
                    p1.stdout.close()
                if p1.stderr:
                    p1.stderr.close()
                p1.wait(timeout=5)
            self.assertEqual(p1.returncode, 0)

            # Session 2: Fresh Codex MCP process connects to the same DB and calls resume/recall/explain/history/forget.
            p2 = subprocess.Popen(
                [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_sub_env(),
            )
            try:
                _rpc(p2, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                _rpc(p2, {"jsonrpc": "2.0", "method": "notifications/initialized"})

                r_res = _rpc(
                    p2,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "resume",
                            "arguments": {
                                "project": "my-app",
                                "agent": "codex",
                                "max_tokens": 512,
                                "as_of": "2026-12-15T09:00:00Z",
                            },
                        },
                    },
                )
                assert r_res is not None
                res_sc = r_res["result"]["structuredContent"]  # type: ignore[index]
                self.assertLessEqual(res_sc["used_tokens"], 512)
                self.assertIn("Ship v0.6.0 cross-agent handoff", res_sc["text"])
                self.assertIn("SQLite WAL + FTS5", res_sc["text"])

                r_rec = _rpc(
                    p2,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "recall",
                            "arguments": {
                                "query": "SQLite offline persistence",
                                "project": "my-app",
                                "max_tokens": 256,
                                "as_of": "2026-12-15T09:00:00Z",
                            },
                        },
                    },
                )
                assert r_rec is not None
                self.assertIn(node_id, [i["node_id"] for i in r_rec["result"]["structuredContent"]["items"]])  # type: ignore[index]

                r_exp = _rpc(
                    p2,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "explain",
                            "arguments": {
                                "query": "SQLite offline",
                                "project": "my-app",
                                "as_of": "2026-12-15T09:00:00Z",
                            },
                        },
                    },
                )
                assert r_exp is not None
                self.assertIn(node_id, [s["node_id"] for s in r_exp["result"]["structuredContent"]["selected"]])  # type: ignore[index]

                r_hist = _rpc(
                    p2,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "history",
                            "arguments": {"subject": "my-app.storage", "as_of": "2026-12-15T09:00:00Z"},
                        },
                    },
                )
                assert r_hist is not None
                self.assertEqual(r_hist["result"]["structuredContent"]["active_node_ids"], [node_id])  # type: ignore[index]

                r_fgt = _rpc(
                    p2,
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "forget",
                            "arguments": {
                                "node_id": node_id,
                                "reason": "migrated",
                                "as_of": "2026-12-15T10:00:00Z",
                            },
                        },
                    },
                )
                assert r_fgt is not None
                self.assertEqual(r_fgt["result"]["structuredContent"]["affected_nodes"], [node_id])  # type: ignore[index]
            finally:
                if p2.stdin:
                    p2.stdin.close()
                if p2.stdout:
                    p2.stdout.close()
                if p2.stderr:
                    p2.stderr.close()
                p2.wait(timeout=5)
            self.assertEqual(p2.returncode, 0)


if __name__ == "__main__":
    unittest.main()
