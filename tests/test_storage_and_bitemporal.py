"""Tests for SQLite WAL + FTS5 storage, migrations, bi-temporal queries, and GC."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from episodag import (
    SCHEMA_VERSION,
    EdgeType,
    Episodag,
    MemoryLayer,
    Storage,
)
from episodag.storage import sanitize_fts_query


class TestStorageAndBitemporal(unittest.TestCase):
    def test_wal_mode_and_idempotent_migrations_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "nested" / "memory.db"
            with Storage(db_path) as store:
                self.assertEqual(store.schema_version(), SCHEMA_VERSION)
                mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
                self.assertTrue(store.branch_exists("main"))
                self.assertEqual(store.get_kv("current_branch"), "main")

            # Re-opening existing DB preserves schema version cleanly.
            with Storage(db_path) as store:
                self.assertEqual(store.schema_version(), SCHEMA_VERSION)
                migrations = store.conn.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                ).fetchall()
                self.assertEqual([int(r["version"]) for r in migrations], [1, 2, 3, 4, 5])

    def test_fts_query_sanitization_handles_hostile_punctuation(self) -> None:
        self.assertEqual(sanitize_fts_query(""), "")
        self.assertEqual(sanitize_fts_query("   !!! --- () * "), "")
        expr = sanitize_fts_query('db.region: "us-east-1" OR (NOT drop*table)')
        self.assertIn('"db"', expr)
        self.assertIn('"region"', expr)
        self.assertIn('"east"', expr)

        with Episodag(":memory:") as mem:
            mem.add_belief(
                "Primary db region is us-east-1",
                subject="db.region",
                predicate="is",
                value="us-east-1",
                valid_from=100.0,
                recorded_at=100.0,
            )
            # Hostile FTS5 punctuation must never raise sqlite3.OperationalError.
            bundle = mem.compile('db.region: "us-east-1" (NOT *** ::: ---)', max_tokens=128, as_of=150.0)
            self.assertEqual(len(bundle.items), 1)

    def test_bitemporal_valid_time_and_system_time_queries(self) -> None:
        with Episodag(":memory:") as mem:
            b1 = mem.add_belief(
                "Billing tier is starter",
                subject="acct.tier",
                predicate="is",
                value="starter",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            b2 = mem.add_belief(
                "Billing tier is enterprise",
                subject="acct.tier",
                predicate="is",
                value="enterprise",
                valid_from="2026-02-01T00:00:00Z",
                recorded_at="2026-02-05T00:00:00Z",
            )
            b3 = mem.add_belief(
                "Billing tier is scale",
                subject="acct.tier",
                predicate="is",
                value="scale",
                valid_from="2026-03-01T00:00:00Z",
                recorded_at="2026-03-01T00:00:00Z",
            )

            # Valid time travel across three epochs.
            jan = mem.list_nodes(subject="acct.tier", as_of="2026-01-15T00:00:00Z")
            feb = mem.list_nodes(subject="acct.tier", as_of="2026-02-15T00:00:00Z")
            mar = mem.list_nodes(subject="acct.tier", as_of="2026-03-15T00:00:00Z")
            self.assertEqual([n.node_id for n in jan], [b1.node_id])
            self.assertEqual([n.node_id for n in feb], [b2.node_id])
            self.assertEqual([n.node_id for n in mar], [b3.node_id])

            # System-time (recorded_as_of): b2 became valid Feb 1, but was recorded Feb 5.
            recorded_feb2 = mem.list_nodes(
                subject="acct.tier",
                as_of="2026-02-02T00:00:00Z",
                recorded_as_of="2026-02-02T00:00:00Z",
            )
            self.assertEqual(recorded_feb2, [])

            # Audit history keeps all three rows when include_superseded=True.
            all_hist = mem.list_nodes(subject="acct.tier", include_superseded=True)
            self.assertEqual(len(all_hist), 3)

    def test_deterministic_content_hash_and_node_id(self) -> None:
        with Episodag(":memory:") as m1, Episodag(":memory:") as m2:
            n1 = m1.add_belief(
                "Rate limit is 100 req/s",
                subject="api.rate_limit",
                predicate="is",
                value="100/s",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            n2 = m2.add_belief(
                "Rate limit is 100 req/s",
                subject="api.rate_limit",
                predicate="is",
                value="100/s",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            self.assertEqual(n1.node_id, n2.node_id)
            self.assertEqual(n1.content_hash, n2.content_hash)

    def test_gc_prunes_old_working_and_superseded_while_preserving_pinned_and_ancestors(self) -> None:
        with Episodag(":memory:") as mem:
            pinned_w = mem.add_working(
                "Pinned active task constraint",
                pinned=True,
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            old_w = mem.add_working(
                "Temporary scratch note",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            causal_w = mem.add_working(
                "Observation that led to permanent belief",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            old_b = mem.add_belief(
                "Timeout is 5s",
                subject="http.timeout",
                predicate="is",
                value="5s",
                valid_from="2026-01-01T00:00:00Z",
                recorded_at="2026-01-01T00:00:00Z",
            )
            new_b = mem.add_belief(
                "Timeout is 15s",
                subject="http.timeout",
                predicate="is",
                value="15s",
                valid_from="2026-01-02T00:00:00Z",
                recorded_at="2026-01-02T00:00:00Z",
                derived_from=[causal_w.node_id],
            )
            # Link explicit non-causal support to verify edge cleanup too.
            mem.link(old_w.node_id, old_b.node_id, EdgeType.SUPPORTS)

            dry = mem.gc(
                prune_superseded=True,
                prune_working=True,
                older_than_days=5.0,
                as_of="2026-01-20T00:00:00Z",
                dry_run=True,
            )
            self.assertTrue(dry.dry_run)
            self.assertEqual(set(dry.pruned_nodes), {old_w.node_id, old_b.node_id})
            self.assertEqual(dry.preserved_causal_ancestors, 1)
            self.assertIsNotNone(mem.get(old_w.node_id))

            real = mem.gc(
                prune_superseded=True,
                prune_working=True,
                older_than_days=5.0,
                as_of="2026-01-20T00:00:00Z",
                dry_run=False,
            )
            self.assertEqual(set(real.pruned_nodes), {old_w.node_id, old_b.node_id})
            self.assertIsNone(mem.get(old_w.node_id))
            self.assertIsNone(mem.get(old_b.node_id))
            self.assertIsNotNone(mem.get(pinned_w.node_id))
            self.assertIsNotNone(mem.get(causal_w.node_id))
            self.assertIsNotNone(mem.get(new_b.node_id))


if __name__ == "__main__":
    unittest.main()
