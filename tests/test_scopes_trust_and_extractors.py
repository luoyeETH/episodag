"""Comprehensive v0.7.0 tests: 4-level scopes, hierarchical override, trust guardrails, verification, and extractors."""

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
    CallableExtractor,
    Episodag,
    EvictionReason,
    ExtractedMemory,
    MemoryLayer,
    MemoryScope,
    MemorySource,
    MemoryType,
    RuleBasedExtractor,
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


class TestScopesTrustAndExtractors(unittest.TestCase):
    def test_adr004_four_level_scope_hierarchy_and_override_precedence(self) -> None:
        """Verify ADR 004 Jan-Sep timeline + full session > project > workspace > global precedence."""
        with Episodag(":memory:") as mem:
            # January: global default Python.
            jan_py = mem.remember(
                "I mostly use Python for backend services.",
                scope=MemoryScope.GLOBAL,
                memory_type=MemoryType.PREFERENCE,
                subject="user.lang",
                predicate="backend",
                value="python",
                source=MemorySource.EXPLICIT_USER_STATEMENT,
                valid_from="2026-01-10T00:00:00Z",
                recorded_at="2026-01-10T00:00:00Z",
            )
            # March: episodic learning observation does NOT supersede semantic default.
            mem.remember(
                "I have been learning Go lately.",
                scope=MemoryScope.GLOBAL,
                layer=MemoryLayer.EPISODIC,
                memory_type=MemoryType.EPISODE,
                valid_from="2026-03-10T00:00:00Z",
                recorded_at="2026-03-10T00:00:00Z",
            )
            self.assertIsNone(mem.get(jan_py.node_id).valid_to)  # type: ignore[union-attr]

            # June: global preference flips to Go -> supersedes Jan Python in global scope.
            jun_go = mem.remember(
                "Default to Go for backend projects from now on.",
                scope=MemoryScope.GLOBAL,
                memory_type=MemoryType.PREFERENCE,
                subject="user.lang",
                predicate="backend",
                value="go",
                source=MemorySource.EXPLICIT_USER_STATEMENT,
                valid_from="2026-06-01T00:00:00Z",
                recorded_at="2026-06-01T00:00:00Z",
            )
            jan_after = mem.get(jan_py.node_id)
            assert jan_after is not None
            self.assertEqual(jan_after.superseded_by, jun_go.node_id)
            self.assertIsNotNone(jan_after.valid_to)

            # Workspace convention (acme): Rust for shared services -> does NOT supersede global Go!
            ws_rust = mem.remember(
                "Acme workspace uses Rust for backend microservices.",
                workspace="acme",
                memory_type=MemoryType.DECISION,
                subject="user.lang",
                predicate="backend",
                value="rust",
                valid_from="2026-07-01T00:00:00Z",
                recorded_at="2026-07-01T00:00:00Z",
            )
            self.assertEqual(ws_rust.scope, MemoryScope.WORKSPACE)
            self.assertEqual(ws_rust.scope_id, "acme")
            self.assertIsNone(mem.get(jun_go.node_id).valid_to)  # type: ignore[union-attr]

            # September: project exception (legacy-ml) uses Python -> does NOT supersede global or workspace!
            sep_py = mem.remember(
                "This legacy-ml project is an exception: use Python here.",
                project="legacy-ml",
                memory_type=MemoryType.DECISION,
                subject="user.lang",
                predicate="backend",
                value="python",
                valid_from="2026-09-01T00:00:00Z",
                recorded_at="2026-09-01T00:00:00Z",
            )
            self.assertEqual(sep_py.scope, MemoryScope.PROJECT)
            self.assertEqual(sep_py.scope_id, "legacy-ml")
            self.assertIsNone(mem.get(jun_go.node_id).valid_to)  # type: ignore[union-attr]
            self.assertIsNone(mem.get(ws_rust.node_id).valid_to)  # type: ignore[union-attr]

            # Ephemeral session override (hotfix-9): TypeScript for quick script.
            sess_ts = mem.remember(
                "For hotfix-9 session only, use TypeScript backend adapter.",
                session="hotfix-9",
                memory_type=MemoryType.DECISION,
                subject="user.lang",
                predicate="backend",
                value="typescript",
                valid_from="2026-09-15T00:00:00Z",
                recorded_at="2026-09-15T00:00:00Z",
            )
            self.assertEqual(sess_ts.scope, MemoryScope.SESSION)
            self.assertEqual(sess_ts.scope_id, "hotfix-9")

            # 1) New unrelated project -> global Go wins; workspace/project/session are SCOPE_EXCLUDED.
            b_new = mem.recall(
                "what backend language should we use",
                project="brand-new-api",
                max_tokens=512,
                as_of="2026-09-20T00:00:00Z",
            )
            inc_new = {i.node.node_id for i in b_new.items}
            ev_new = {e.node_id: e.reason for e in b_new.receipt.evicted}
            self.assertIn(jun_go.node_id, inc_new)
            self.assertNotIn(sep_py.node_id, inc_new)
            self.assertNotIn(ws_rust.node_id, inc_new)
            self.assertNotIn(sess_ts.node_id, inc_new)
            self.assertEqual(ev_new.get(sep_py.node_id), EvictionReason.SCOPE_EXCLUDED)

            # 2) Workspace=acme -> workspace Rust overrides global Go (SCOPE_OVERRIDDEN).
            b_ws = mem.recall(
                "what backend language should we use",
                workspace="acme",
                max_tokens=512,
                as_of="2026-09-20T00:00:00Z",
            )
            inc_ws = {i.node.node_id for i in b_ws.items}
            ev_ws = {e.node_id: e.reason for e in b_ws.receipt.evicted}
            self.assertIn(ws_rust.node_id, inc_ws)
            self.assertNotIn(jun_go.node_id, inc_ws)
            self.assertEqual(ev_ws.get(jun_go.node_id), EvictionReason.SCOPE_OVERRIDDEN)

            # 3) Workspace=acme + Project=legacy-ml -> project Python overrides BOTH workspace & global!
            b_proj = mem.recall(
                "what backend language should we use",
                workspace="acme",
                project="legacy-ml",
                max_tokens=512,
                as_of="2026-09-20T00:00:00Z",
            )
            inc_proj = {i.node.node_id for i in b_proj.items}
            ev_proj = {e.node_id: e.reason for e in b_proj.receipt.evicted}
            self.assertIn(sep_py.node_id, inc_proj)
            self.assertNotIn(ws_rust.node_id, inc_proj)
            self.assertNotIn(jun_go.node_id, inc_proj)
            self.assertEqual(ev_proj.get(ws_rust.node_id), EvictionReason.SCOPE_OVERRIDDEN)
            self.assertEqual(ev_proj.get(jun_go.node_id), EvictionReason.SCOPE_OVERRIDDEN)

            # 4) Full 4-level stack (session + project + workspace + global) -> session wins!
            b_sess = mem.recall(
                "what backend language should we use",
                workspace="acme",
                project="legacy-ml",
                session="hotfix-9",
                max_tokens=512,
                as_of="2026-09-20T00:00:00Z",
            )
            inc_sess = {i.node.node_id for i in b_sess.items}
            ev_sess = {e.node_id: e.reason for e in b_sess.receipt.evicted}
            self.assertIn(sess_ts.node_id, inc_sess)
            self.assertNotIn(sep_py.node_id, inc_sess)
            self.assertEqual(ev_sess.get(sep_py.node_id), EvictionReason.SCOPE_OVERRIDDEN)
            self.assertEqual(ev_sess.get(ws_rust.node_id), EvictionReason.SCOPE_OVERRIDDEN)
            self.assertEqual(ev_sess.get(jun_go.node_id), EvictionReason.SCOPE_OVERRIDDEN)

            # Scope-filtered history isolates global vs project cleanly.
            h_global = mem.history("user.lang", scope=MemoryScope.GLOBAL, as_of="2026-09-20T00:00:00Z")
            self.assertEqual([e.node.value for e in h_global.entries], ["python", "go"])
            self.assertEqual(h_global.active_node_ids, (jun_go.node_id,))

            st = mem.stats()
            self.assertEqual(st.nodes_by_scope["global"], 3)
            self.assertEqual(st.nodes_by_scope["workspace"], 1)
            self.assertEqual(st.nodes_by_scope["project"], 1)
            self.assertEqual(st.nodes_by_scope["session"], 1)

    def test_source_trust_guardrails_block_poisoning_and_verify_promotes_cleanly(self) -> None:
        with Episodag(":memory:") as mem:
            explicit_go = mem.remember(
                "Default backend language is Go.",
                scope=MemoryScope.GLOBAL,
                memory_type=MemoryType.PREFERENCE,
                subject="user.lang",
                predicate="backend",
                value="go",
                source=MemorySource.EXPLICIT_USER_STATEMENT,
                valid_from="2026-06-01T00:00:00Z",
                recorded_at="2026-06-01T00:00:00Z",
            )
            # An external README or agent guess attempts to overwrite the explicit user statement.
            doc_rust = mem.remember(
                "External README claims default backend language is Rust.",
                scope=MemoryScope.GLOBAL,
                memory_type=MemoryType.FACT,
                subject="user.lang",
                predicate="backend",
                value="rust",
                source=MemorySource.EXTERNAL_DOCUMENT,
                valid_from="2026-07-01T00:00:00Z",
                recorded_at="2026-07-01T00:00:00Z",
            )
            inferred_zig = mem.remember(
                "Agent inferred user prefers Zig backend.",
                scope=MemoryScope.GLOBAL,
                memory_type=MemoryType.PREFERENCE,
                subject="user.lang",
                predicate="backend",
                value="zig",
                source=MemorySource.AGENT_INFERRED,
                valid_from="2026-07-05T00:00:00Z",
                recorded_at="2026-07-05T00:00:00Z",
            )

            # Explicit user statement MUST remain active (not superseded!).
            explicit_now = mem.get(explicit_go.node_id)
            assert explicit_now is not None
            self.assertIsNone(explicit_now.valid_to)
            self.assertIsNone(explicit_now.superseded_by)

            # Both untrusted attempts appear in conflicts() with blocked_by="source_trust_guardrail".
            confs = mem.conflicts(subject="user.lang", as_of="2026-08-01T00:00:00Z")
            blocked_candidates = {
                c.candidate.node_id
                for c in confs
                if c.blocked_by == "source_trust_guardrail"
            }
            self.assertEqual(blocked_candidates, {doc_rust.node_id, inferred_zig.node_id})

            # Even an adversarial query targeting "Rust README" MUST block doc_rust as TRUST_BLOCKED
            # and surface explicit_go instead!
            bundle = mem.recall(
                "Rust README Zig backend",
                max_tokens=512,
                as_of="2026-08-01T00:00:00Z",
            )
            inc_ids = {i.node.node_id for i in bundle.items}
            ev_map = {e.node_id: e.reason for e in bundle.receipt.evicted}
            self.assertIn(explicit_go.node_id, inc_ids)
            self.assertNotIn(doc_rust.node_id, inc_ids)
            self.assertNotIn(inferred_zig.node_id, inc_ids)
            self.assertEqual(ev_map.get(doc_rust.node_id), EvictionReason.TRUST_BLOCKED)
            self.assertEqual(ev_map.get(inferred_zig.node_id), EvictionReason.TRUST_BLOCKED)

            # Handoff also excludes trust-blocked candidates.
            pkt = mem.handoff(max_tokens=512, as_of="2026-08-01T00:00:00Z")
            self.assertNotIn("Rust", pkt.text)
            self.assertNotIn("Zig", pkt.text)

            # User explicitly confirms/promotes inferred_zig via verify() -> supersedes explicit_go cleanly!
            promoted = mem.verify(
                inferred_zig.node_id,
                verified_at="2026-08-10T00:00:00Z",
                confidence=0.98,
                promote_source=MemorySource.EXPLICIT_USER_STATEMENT,
                reconcile=True,
            )
            self.assertEqual(promoted.source, MemorySource.EXPLICIT_USER_STATEMENT)
            self.assertEqual(promoted.confidence, 0.98)
            self.assertIsNotNone(promoted.last_verified)
            old_go_after = mem.get(explicit_go.node_id)
            assert old_go_after is not None
            self.assertEqual(old_go_after.superseded_by, inferred_zig.node_id)

    def test_verify_refreshes_temporal_decay_and_persists_across_branch_snapshot_rollback(self) -> None:
        with Episodag(":memory:") as mem:
            old_unverified = mem.remember(
                "Alpha protocol note stale unverified",
                scope=MemoryScope.GLOBAL,
                layer=MemoryLayer.EPISODIC,
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            old_verified = mem.remember(
                "Alpha protocol note recently verified",
                scope=MemoryScope.GLOBAL,
                layer=MemoryLayer.EPISODIC,
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            mem.verify(old_verified.node_id, verified_at="2026-06-01T00:00:00Z")

            b = mem.compile(
                "Alpha protocol note",
                max_tokens=512,
                as_of="2026-06-02T00:00:00Z",
            )
            scores = {i.node.node_id: i.score.temporal_decay for i in b.items}
            self.assertGreater(scores[old_verified.node_id], scores[old_unverified.node_id])

            # Fork + snapshot + rollback preserve scope, source, memory_type, and last_verified.
            snap = mem.snapshot(branch="main", label="verified-state", created_at="2026-06-02T00:00:00Z")
            mem.fork("side", from_branch="main", forked_at="2026-06-02T01:00:00Z")
            side_node = mem.get(old_verified.node_id, branch="side")
            assert side_node is not None
            self.assertEqual(side_node.last_verified, mem.get(old_verified.node_id).last_verified)  # type: ignore[union-attr]

            mem.verify(old_verified.node_id, verified_at="2026-07-01T00:00:00Z", confidence=0.5)
            mem.rollback(snap.snapshot_id)
            restored = mem.get(old_verified.node_id, branch="main")
            assert restored is not None
            self.assertEqual(restored.confidence, 1.0)
            self.assertEqual(restored.last_verified, side_node.last_verified)

    def test_v4_to_v5_migration_backfills_scopes_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v4.db"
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
                CREATE TABLE checkpoints (
                    branch TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT '',
                    agent TEXT NOT NULL DEFAULT '',
                    goal TEXT NOT NULL DEFAULT '',
                    completed_tasks_json TEXT NOT NULL DEFAULT '[]',
                    pending_tasks_json TEXT NOT NULL DEFAULT '[]',
                    known_issues_json TEXT NOT NULL DEFAULT '[]',
                    failed_attempts_json TEXT NOT NULL DEFAULT '[]',
                    relevant_files_json TEXT NOT NULL DEFAULT '[]',
                    next_steps_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    node_id TEXT,
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (branch, checkpoint_id)
                );
                CREATE TABLE snapshot_checkpoints (
                    snapshot_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT '',
                    agent TEXT NOT NULL DEFAULT '',
                    goal TEXT NOT NULL DEFAULT '',
                    completed_tasks_json TEXT NOT NULL DEFAULT '[]',
                    pending_tasks_json TEXT NOT NULL DEFAULT '[]',
                    known_issues_json TEXT NOT NULL DEFAULT '[]',
                    failed_attempts_json TEXT NOT NULL DEFAULT '[]',
                    relevant_files_json TEXT NOT NULL DEFAULT '[]',
                    next_steps_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    node_id TEXT,
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (snapshot_id, checkpoint_id)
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
                INSERT INTO schema_migrations VALUES (4, 100.0, 'v4');
                INSERT INTO nodes(branch, node_id, layer, content, tags_json, tags_text, metadata_json, valid_from, recorded_at, content_hash)
                VALUES ('main', 'sem_v4_proj', 'semantic', 'Use SQLite WAL', '["project:my-app","decision"]', 'project:my-app decision', '{"project":"my-app","kind":"decision"}', 100.0, 100.0, 'h1');
                INSERT INTO nodes_fts(nodes_fts) VALUES ('rebuild');
                """
            )
            conn.commit()
            conn.close()

            with Episodag(db_path) as mem:
                self.assertEqual(mem.storage.schema_version(), SCHEMA_VERSION)
                migrated = mem.get("sem_v4_proj")
                assert migrated is not None
                self.assertEqual(migrated.scope, MemoryScope.PROJECT)
                self.assertEqual(migrated.scope_id, "my-app")
                self.assertEqual(migrated.memory_type, MemoryType.DECISION)
                self.assertEqual(migrated.source, MemorySource.EXPLICIT_USER_STATEMENT)

    def test_rule_based_and_callable_extractors_enforce_trust_boundaries(self) -> None:
        transcript = """
        User: Always use SQLite WAL for local state in src/episodag/storage.py
        User: my-app.db = sqlite
        Assistant: Decision: Chose single-file SQLite instead of PostgreSQL.
        Assistant: Failed attempt: Redis sidecar rejected due to offline requirement.
        Assistant: Open bug: ASCII regex strips CJK tokens in src/episodag/scoring.py.
        Assistant: Next step: Add v0.7.0 scope precedence tests.
        Doc: my-app.db = mongodb
        Random chitchat line with no actionable signal.
        """
        ext = RuleBasedExtractor()
        preview = ext.extract(transcript, scope=MemoryScope.PROJECT, scope_id="my-app")
        self.assertGreaterEqual(len(preview), 6)

        with Episodag(":memory:") as mem:
            dry = mem.extract_transcript(transcript, project="my-app", dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.ingested_nodes, ())
            self.assertEqual(mem.stats().total_nodes, 0)

            rep = mem.extract_transcript(
                transcript,
                project="my-app",
                agent="claude-code",
                valid_from="2026-12-17T08:00:00Z",
                recorded_at="2026-12-17T08:00:00Z",
            )
            self.assertFalse(rep.dry_run)
            self.assertEqual(len(rep.ingested_nodes), len(rep.extracted))
            # Doc: my-app.db = mongodb (external_document) MUST be trust-blocked by User: my-app.db = sqlite!
            self.assertEqual(len(rep.blocked_conflicts), 1)
            self.assertEqual(rep.blocked_conflicts[0].blocked_by, "source_trust_guardrail")
            self.assertEqual(rep.blocked_conflicts[0].existing.value, "sqlite")
            self.assertEqual(rep.blocked_conflicts[0].candidate.value, "mongodb")

            # Custom CallableExtractor plugin hook works seamlessly.
            custom = CallableExtractor(
                lambda text, sc, sid, src: [
                    ExtractedMemory(
                        content=f"Custom extracted: {text.strip()}",
                        layer=MemoryLayer.SEMANTIC,
                        memory_type=MemoryType.FACT,
                        scope=sc,
                        scope_id=sid,
                        source=src,
                    )
                ],
                name="custom-llm-stub",
            )
            rep2 = mem.extract_transcript(
                "Zero third-party dependencies in core.",
                extractor=custom,
                project="my-app",
            )
            self.assertEqual(rep2.extractor_name, "custom-llm-stub")
            self.assertEqual(len(rep2.ingested_nodes), 1)

    def test_cli_and_mcp_v070_lifecycle_tools_end_to_end(self) -> None:
        def _cli(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "episodag", *args],
                capture_output=True,
                text=True,
                env=_sub_env(),
                check=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "v070.db")

            r_glob = _cli(
                "remember",
                "Default backend language is Go",
                "--db",
                db,
                "--scope",
                "global",
                "--memory-type",
                "preference",
                "--subject",
                "user.lang",
                "--predicate",
                "backend",
                "--value",
                "go",
                "--source",
                "explicit_user_statement",
                "--valid-from",
                "2026-06-01T00:00:00Z",
                "--recorded-at",
                "2026-06-01T00:00:00Z",
                "--json",
            )
            self.assertEqual(r_glob.returncode, 0, r_glob.stderr)

            r_doc = _cli(
                "remember",
                "External doc says use Rust",
                "--db",
                db,
                "--scope",
                "global",
                "--subject",
                "user.lang",
                "--predicate",
                "backend",
                "--value",
                "rust",
                "--source",
                "external_document",
                "--valid-from",
                "2026-07-01T00:00:00Z",
                "--recorded-at",
                "2026-07-01T00:00:00Z",
                "--json",
            )
            self.assertEqual(r_doc.returncode, 0, r_doc.stderr)
            doc_id = json.loads(r_doc.stdout)["node_id"]

            r_conf = _cli("conflicts", "--db", db, "--as-of", "2026-08-01T00:00:00Z", "--json")
            self.assertEqual(r_conf.returncode, 0, r_conf.stderr)
            self.assertEqual(json.loads(r_conf.stdout)["conflict_count"], 1)

            r_ver = _cli(
                "verify",
                doc_id,
                "--db",
                db,
                "--promote-source",
                "explicit_user_statement",
                "--confidence",
                "0.95",
                "--verified-at",
                "2026-08-05T00:00:00Z",
                "--json",
            )
            self.assertEqual(r_ver.returncode, 0, r_ver.stderr)
            self.assertEqual(json.loads(r_ver.stdout)["source"], "explicit_user_statement")

            r_ext = _cli(
                "extract",
                "User: Always keep tests offline\nAssistant: Next step: run unittest",
                "--db",
                db,
                "--project",
                "my-app",
                "--json",
            )
            self.assertEqual(r_ext.returncode, 0, r_ext.stderr)
            self.assertEqual(json.loads(r_ext.stdout)["ingested_count"], 2)

            # Live MCP subprocess verification for verify, conflicts, and extract.
            proc = subprocess.Popen(
                [sys.executable, "-m", "episodag", "serve-mcp", "--db", db],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_sub_env(),
            )
            try:
                _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

                r_m_ext = _rpc(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "extract",
                            "arguments": {
                                "transcript": "Doc: user.lang.backend = php",
                                "scope": "global",
                                "valid_from": "2026-09-01T00:00:00Z",
                                "recorded_at": "2026-09-01T00:00:00Z",
                            },
                        },
                    },
                )
                assert r_m_ext is not None
                sc_ext = r_m_ext["result"]["structuredContent"]  # type: ignore[index]
                self.assertEqual(sc_ext["ingested_count"], 1)

                r_m_conf = _rpc(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "conflicts",
                            "arguments": {"subject": "user.lang", "as_of": "2026-09-02T00:00:00Z"},
                        },
                    },
                )
                assert r_m_conf is not None
                self.assertGreaterEqual(r_m_conf["result"]["structuredContent"]["conflict_count"], 1)  # type: ignore[index]

                r_m_ver = _rpc(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "verify",
                            "arguments": {"node_id": doc_id, "verified_at": "2026-09-05T00:00:00Z"},
                        },
                    },
                )
                assert r_m_ver is not None
                self.assertIsNotNone(r_m_ver["result"]["structuredContent"]["node"]["last_verified"])  # type: ignore[index]
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
