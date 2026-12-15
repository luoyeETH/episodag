"""Tests for v0.5.0 strict rendered token budgets, multilingual CJK search, query explain, and evals."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

from episodag import (
    SCHEMA_VERSION,
    CallableTokenizer,
    DefaultTokenizer,
    Episodag,
    EvictionReason,
    TiktokenTokenizer,
)
from episodag.storage import build_cjk_search_terms, sanitize_fts_query


class _NonAdditiveAdversarialTokenizer:
    """Adversarial tokenizer where joining multiple lines costs extra cross-boundary tokens."""

    name = "adversarial-bpe"
    mode = "exact"
    is_exact = True

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        lines = text.splitlines()
        base = sum(max(1, len(line.split())) for line in lines)
        # Non-linear multi-line penalty (0 for <= 2 lines, +12 for >= 3 lines) so
        # per-line + pairwise nl_overhead estimation underestimates 3+ line bundles.
        extra = 12 if len(lines) >= 3 else 0
        return base + extra


class TestStrictRenderedBudgetAndMultilingual(unittest.TestCase):
    def test_rendered_token_budget_boundary_cases_cjk_code_json_emoji(self) -> None:
        samples = [
            "项目要求离线运行，所有记忆数据必须保存在本地 SQLite 数据库中。",
            'def compile_bundle(query: str, max_tokens: int = 512) -> dict[str, int]:\n    return {"ok": 1, "limit": max_tokens}',
            '{"service":"edge-router","retries":[1,2,4,8],"tls":{"enabled":true,"alpn":["h2","http/1.1"]}}',
            "Release checklist 🚀🔥👨‍👩‍👧‍👦✅ verify rollback & zero-downtime migration 🧪📦",
            "Mixed 中英文 + JSON {\"engine\":\"sqlite\"} + emoji 🎯 + snake_case_identifier_v2",
        ]
        tok = DefaultTokenizer()
        with Episodag(":memory:", tokenizer=tok) as mem:
            prev_id: str | None = None
            for idx, text in enumerate(samples):
                node = mem.add_belief(
                    text,
                    subject=f"topic.{idx}",
                    predicate="note",
                    value=f"v{idx}",
                    pinned=(idx == 0),
                    valid_from=1000.0 + idx * 10.0,
                    recorded_at=1000.0 + idx * 10.0,
                    derived_from=[prev_id] if prev_id else (),
                )
                prev_id = node.node_id

            for budget in (0, 1, 5, 16, 32, 48, 64, 96, 128, 256, 512):
                for packing in ("knapsack", "greedy"):
                    bundle = mem.compile(
                        "SQLite 离线 JSON emoji",
                        max_tokens=budget,
                        as_of=2000.0,
                        packing=packing,  # type: ignore[arg-type]
                        budget_mode="exact",
                    )
                    actual = tok.count_tokens(bundle.text) if bundle.text else 0
                    self.assertLessEqual(
                        actual,
                        budget,
                        f"Exceeded budget={budget} packing={packing}: actual={actual}, text={bundle.text!r}",
                    )
                    self.assertEqual(bundle.used_tokens, actual)
                    self.assertEqual(bundle.rendered_tokens, actual)
                    self.assertEqual(bundle.budget_mode, "exact")
                    self.assertEqual(bundle.tokenizer_mode, "estimated")
                    self.assertEqual(bundle.tokenizer_name, "default-estimated")

    def test_post_render_second_pass_trim_enforces_budget_for_non_additive_tokenizer(self) -> None:
        tok = _NonAdditiveAdversarialTokenizer()
        with Episodag(":memory:", tokenizer=tok) as mem:
            for i in range(6):
                mem.add_episode(
                    f"sqlite storage decision note alpha_{i} beta_{i}",
                    valid_from=100.0 + i,
                    recorded_at=100.0 + i,
                )

            bundle = mem.compile(
                "sqlite storage decision",
                max_tokens=24,
                as_of=200.0,
                packing="knapsack",
                budget_mode="exact",
            )
            actual = tok.count_tokens(bundle.text) if bundle.text else 0
            self.assertLessEqual(actual, 24)
            self.assertEqual(bundle.used_tokens, actual)
            self.assertGreater(bundle.receipt.trimmed_items, 0)
            self.assertEqual(bundle.tokenizer_mode, "exact")
            self.assertEqual(bundle.tokenizer_name, "adversarial-bpe")

    def test_edge_lines_omitted_when_edges_would_overflow_rendered_budget(self) -> None:
        tok = CallableTokenizer(lambda s: len(s.split()), name="ws-exact", mode="exact")
        with Episodag(":memory:", tokenizer=tok) as mem:
            e1 = mem.add_episode(
                "root cause event",
                valid_from=100.0,
                recorded_at=100.0,
            )
            b1 = mem.add_belief(
                "final decision",
                subject="db",
                predicate="is",
                value="sqlite",
                valid_from=110.0,
                recorded_at=110.0,
                derived_from=[e1.node_id],
            )
            # Compute exact rendered size of the 2 items WITHOUT the [edge] line.
            # Item 1 (b1): "[semantic|sem_...] (db is sqlite) final decision" -> 6 words
            # Item 2 (e1): "[episodic|epi_...|cause_of:sem_...] root cause event" -> 4 words
            # Together = 10 words; adding "[edge] sem_... --derived_from--> epi_..." adds 4 words (= 14).
            tight_bundle = mem.compile(
                "sqlite decision",
                max_tokens=11,
                as_of=150.0,
                budget_mode="exact",
            )
            self.assertEqual(len(tight_bundle.items), 2)
            self.assertEqual(len(tight_bundle.edges), 0)
            self.assertGreaterEqual(tight_bundle.receipt.omitted_edges, 1)
            self.assertLessEqual(tok.count_tokens(tight_bundle.text), 11)

            roomy_bundle = mem.compile(
                "sqlite decision",
                max_tokens=20,
                as_of=150.0,
                budget_mode="exact",
            )
            self.assertEqual(len(roomy_bundle.items), 2)
            self.assertEqual(len(roomy_bundle.edges), 1)
            self.assertEqual(roomy_bundle.receipt.omitted_edges, 0)
            self.assertLessEqual(tok.count_tokens(roomy_bundle.text), 20)

    def test_estimated_vs_exact_budget_modes(self) -> None:
        tok = DefaultTokenizer()
        with Episodag(":memory:", tokenizer=tok) as mem:
            for i in range(4):
                mem.add_belief(
                    f"Short SQLite rule #{i}",
                    subject=f"rule.{i}",
                    predicate="mode",
                    value="strict",
                    valid_from=100.0 + i,
                    recorded_at=100.0 + i,
                )

            est = mem.compile("sqlite rule", max_tokens=20, as_of=200.0, budget_mode="estimated")
            exact = mem.compile("sqlite rule", max_tokens=20, as_of=200.0, budget_mode="exact")

            # Estimated packs on raw content tokens, so rendered_tokens exceeds max_tokens.
            self.assertLessEqual(est.content_tokens, 20)
            self.assertEqual(est.used_tokens, est.content_tokens)
            self.assertGreater(est.rendered_tokens, 20)
            self.assertEqual(est.budget_mode, "estimated")

            # Exact mode strictly bounds rendered_tokens <= max_tokens.
            self.assertLessEqual(exact.rendered_tokens, 20)
            self.assertEqual(exact.used_tokens, exact.rendered_tokens)
            self.assertEqual(exact.budget_mode, "exact")

    def test_default_tokenizer_calibration_and_optional_tiktoken_adapter(self) -> None:
        tok = DefaultTokenizer()
        self.assertEqual(tok.count_tokens(""), 0)
        self.assertEqual(tok.count_tokens("   "), 0)
        self.assertGreater(tok.count_tokens("为什么项目选择 SQLite?"), 8)
        self.assertGreater(tok.count_tokens("🚀🔥👨‍👩‍👧‍👦"), 6)
        self.assertGreater(tok.count_tokens("line1\nline2\nline3"), tok.count_tokens("line1 line2 line3"))

        if importlib.util.find_spec("tiktoken") is None:
            with self.assertRaises(ImportError) as ctx:
                TiktokenTokenizer()
            self.assertIn("episodag[tiktoken]", str(ctx.exception))
        else:
            tt = TiktokenTokenizer("cl100k_base")
            self.assertEqual(tt.mode, "exact")
            self.assertGreater(tt.count_tokens("为什么项目选择 SQLite?"), 0)

    def test_cjk_search_and_query_level_explain(self) -> None:
        self.assertIn('"项目"', sanitize_fts_query("为什么项目选择 SQLite?"))
        self.assertIn('"sqlite"', sanitize_fts_query("为什么项目选择 SQLite?"))
        self.assertEqual(build_cjk_search_terms("pure ascii english text"), "")
        self.assertIn("离线", build_cjk_search_terms("项目要求离线运行"))

        with Episodag(":memory:") as mem:
            pref = mem.add_belief(
                "用户要求所有数据本地保存",
                subject="user.preference",
                predicate="storage",
                value="local-only",
                pinned=True,
                tags=("preference",),
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            old_mysql = mem.add_belief(
                "早期计划使用 MySQL",
                subject="project.db",
                predicate="engine",
                value="mysql",
                valid_from="2026-01-05T00:00:00Z",
                recorded_at="2026-01-05T00:00:00Z",
            )
            pg_reason = mem.add_episode(
                "放弃 PostgreSQL 以降低部署成本",
                valid_from="2026-01-10T00:00:00Z",
                recorded_at="2026-01-10T00:00:00Z",
            )
            sqlite_dec = mem.add_belief(
                "项目要求离线运行，最终选择 SQLite",
                subject="project.db",
                predicate="engine",
                value="sqlite",
                derived_from=[pg_reason.node_id],
                valid_from="2026-01-10T01:00:00Z",
                recorded_at="2026-01-10T01:00:00Z",
            )

            qexp = mem.explain_query(
                "为什么项目选择 SQLite?",
                max_tokens=512,
                as_of="2026-01-15T00:00:00Z",
            )
            sel_by_id = {item.node_id: item for item in qexp.selected}
            self.assertIn(sqlite_dec.node_id, sel_by_id)
            self.assertIn(pg_reason.node_id, sel_by_id)
            self.assertIn(pref.node_id, sel_by_id)
            self.assertEqual(sel_by_id[pref.node_id].reason, "user_preference")
            self.assertEqual(sel_by_id[sqlite_dec.node_id].reason, "semantic_match")

            # Superseded MySQL belief must be excluded with explicit SUPERSEDED reason & content.
            ex_by_id = {ex.node_id: ex for ex in qexp.excluded}
            self.assertIn(old_mysql.node_id, ex_by_id)
            self.assertEqual(ex_by_id[old_mysql.node_id].reason, EvictionReason.SUPERSEDED)
            self.assertEqual(ex_by_id[old_mysql.node_id].memory, "早期计划使用 MySQL")

            rendered_yaml = qexp.format_text()
            self.assertIn("query: 为什么项目选择 SQLite?", rendered_yaml)
            self.assertIn("selected:", rendered_yaml)
            self.assertIn("excluded:", rendered_yaml)
            self.assertIn("早期计划使用 MySQL", rendered_yaml)

    def test_v2_to_v3_migration_backfills_cjk_fts_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v2.db"
            # Manually create a v2 schema database containing a Chinese memory node.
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
                    content, subject, predicate, value, tags_text,
                    content='nodes', content_rowid='id', tokenize='porter unicode61'
                );
                INSERT INTO branches VALUES ('main', NULL, 100.0, 'main');
                INSERT INTO kv_state VALUES ('current_branch', 'main');
                INSERT INTO schema_migrations VALUES (1, 100.0, 'v1');
                INSERT INTO schema_migrations VALUES (2, 100.0, 'v2');
                INSERT INTO nodes(branch, node_id, layer, content, valid_from, recorded_at, content_hash)
                VALUES ('main', 'sem_legacy_zh', 'semantic', '后端默认使用本地离线存储', 100.0, 100.0, 'hash1');
                """
            )
            conn.commit()
            conn.close()

            # Opening with Episodag upgrades v2 -> v3 and backfills CJK FTS5 search_terms.
            with Episodag(db_path) as mem:
                self.assertEqual(mem.storage.schema_version(), SCHEMA_VERSION)
                hits = mem.storage.fts_search("离线存储", branch="main")
                self.assertEqual([n.node_id for n, _ in hits], ["sem_legacy_zh"])

    def test_memory_quality_eval_harness_smoke(self) -> None:
        from benchmarks.eval_memory import load_coding_dataset, run_evaluation

        ds = load_coding_dataset(distractor_override=20, seed=42)
        report = run_evaluation(
            ds,
            methods=("concat_recent", "sqlite_fts5", "episodag_knapsack"),
        )
        by_method = {r["method"]: r for r in report["results"]}
        ep = by_method["episodag_knapsack"]
        fts = by_method["sqlite_fts5"]
        rec = by_method["concat_recent"]

        self.assertEqual(ep["budget_compliance"], f"{len(ds.queries)}/{len(ds.queries)}")
        self.assertEqual(ep["determinism"], f"{len(ds.queries)}/{len(ds.queries)}")
        self.assertEqual(ep["temporal_accuracy"], 1.0)
        self.assertGreater(ep["contradiction_accuracy"], fts["contradiction_accuracy"])
        self.assertGreater(ep["recall_at_k"], rec["recall_at_k"])


if __name__ == "__main__":
    unittest.main()
