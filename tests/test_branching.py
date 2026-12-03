"""Tests for Git-like memory branching: fork, checkout, diff, merge, conflict detection, rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from episodag import (
    BranchError,
    EdgeType,
    Episodag,
    MergeConflictError,
    MergeStrategy,
)


class TestBranching(unittest.TestCase):
    def test_fork_isolation_checkout_persistence_and_delete_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "branches.db"
            with Episodag(db_path) as mem:
                base = mem.add_belief(
                    "Deploy target is staging",
                    subject="deploy.env",
                    predicate="is",
                    value="staging",
                    valid_from=100.0,
                    recorded_at=100.0,
                )
                mem.fork("feature/canary", from_branch="main", description="Canary test")
                mem.checkout("feature/canary")
                exp_node = mem.add_episode(
                    "Canary deployed to 5% traffic",
                    valid_from=120.0,
                    recorded_at=120.0,
                )

                # Isolation: main does not see exp_node; feature/canary sees both.
                self.assertIsNone(mem.get(exp_node.node_id, branch="main"))
                self.assertIsNotNone(mem.get(exp_node.node_id, branch="feature/canary"))
                self.assertIsNotNone(mem.get(base.node_id, branch="feature/canary"))

                # Guards: cannot delete main or currently checked-out branch.
                with self.assertRaises(BranchError):
                    mem.delete_branch("main")
                with self.assertRaises(BranchError):
                    mem.delete_branch("feature/canary")

            # Checkout persists across re-opening database.
            with Episodag(db_path) as mem:
                self.assertEqual(mem.current_branch(), "feature/canary")
                mem.checkout("main")
                mem.delete_branch("feature/canary")
                self.assertEqual([b.name for b in mem.list_branches()], ["main"])

    def test_clean_fast_forward_belief_revision_merge(self) -> None:
        with Episodag(":memory:") as mem:
            b1 = mem.add_belief(
                "Worker pool size is 4",
                subject="worker.pool_size",
                predicate="is",
                value="4",
                valid_from=100.0,
                recorded_at=100.0,
            )
            mem.fork("tune-workers", from_branch="main")
            b2 = mem.add_belief(
                "Worker pool size is 16",
                branch="tune-workers",
                subject="worker.pool_size",
                predicate="is",
                value="16",
                valid_from=200.0,
                recorded_at=200.0,
            )

            diff = mem.diff("main", "tune-workers")
            self.assertEqual([n.node_id for n in diff.added_nodes], [b2.node_id])
            self.assertEqual(len(diff.potential_conflicts), 0)

            res = mem.merge("tune-workers", target="main", strategy=MergeStrategy.FAIL_ON_CONFLICT)
            self.assertEqual(res.merged_nodes, 1)
            self.assertIn(b1.node_id, res.superseded_nodes)
            self.assertEqual(mem.get(b1.node_id, branch="main").superseded_by, b2.node_id)  # type: ignore[union-attr]
            self.assertIsNotNone(mem.get(b2.node_id, branch="main"))

    def test_divergent_contradicting_beliefs_merge_strategies_and_rollback(self) -> None:
        with Episodag(":memory:") as mem:
            mem.fork("plan-a", from_branch="main")
            mem.fork("plan-b", from_branch="main")

            m_node = mem.add_belief(
                "Vector index uses HNSW",
                branch="main",
                subject="search.index",
                predicate="is",
                value="hnsw",
                valid_from=100.0,
                recorded_at=100.0,
            )
            a_node = mem.add_belief(
                "Vector index uses IVF-PQ",
                branch="plan-a",
                subject="search.index",
                predicate="is",
                value="ivf-pq",
                valid_from=150.0,
                recorded_at=150.0,
            )
            b_node = mem.add_belief(
                "Vector index uses flat brute-force",
                branch="plan-b",
                subject="search.index",
                predicate="is",
                value="flat",
                valid_from=80.0,
                recorded_at=80.0,
            )

            # FAIL_ON_CONFLICT raises without mutating main.
            diff = mem.diff("main", "plan-a")
            self.assertEqual(len(diff.potential_conflicts), 1)
            self.assertEqual(diff.potential_conflicts[0].kind, "semantic_contradiction")
            with self.assertRaises(MergeConflictError) as ctx:
                mem.merge("plan-a", target="main", strategy=MergeStrategy.FAIL_ON_CONFLICT)
            self.assertEqual(len(ctx.exception.conflicts), 1)
            self.assertIsNone(mem.get(a_node.node_id, branch="main"))

            # THEIRS supersedes main's belief and produces a pre-merge rollback snapshot.
            res_theirs = mem.merge("plan-a", target="main", strategy=MergeStrategy.THEIRS, at_time=200.0)
            self.assertEqual(res_theirs.superseded_nodes, (m_node.node_id,))
            self.assertEqual(mem.get(m_node.node_id, branch="main").valid_to, 200.0)  # type: ignore[union-attr]
            self.assertIsNone(mem.get(a_node.node_id, branch="main").valid_to)  # type: ignore[union-attr]

            # Rollback restores exact pre-merge state (including FTS5 index!).
            mem.rollback(res_theirs.pre_merge_snapshot_id)
            self.assertIsNone(mem.get(a_node.node_id, branch="main"))
            self.assertIsNone(mem.get(m_node.node_id, branch="main").valid_to)  # type: ignore[union-attr]
            bundle_after_rb = mem.compile("IVF-PQ", max_tokens=128, branch="main", as_of=250.0)
            self.assertNotIn(a_node.node_id, [i.node.node_id for i in bundle_after_rb.items])

            # OURS keeps main's belief active and supersedes incoming conflicting belief.
            res_ours = mem.merge("plan-a", target="main", strategy=MergeStrategy.OURS, at_time=210.0)
            self.assertEqual(res_ours.superseded_nodes, (a_node.node_id,))
            self.assertIsNone(mem.get(m_node.node_id, branch="main").valid_to)  # type: ignore[union-attr]
            self.assertEqual(mem.get(a_node.node_id, branch="main").superseded_by, m_node.node_id)  # type: ignore[union-attr]

            # Rollback and test LATEST_TIMESTAMP with older plan-b (t=80 < main t=100 -> main wins).
            mem.rollback(res_ours.pre_merge_snapshot_id)
            res_latest = mem.merge(
                "plan-b", target="main", strategy=MergeStrategy.LATEST_TIMESTAMP, at_time=220.0
            )
            self.assertEqual(res_latest.superseded_nodes, (b_node.node_id,))
            self.assertIsNone(mem.get(m_node.node_id, branch="main").valid_to)  # type: ignore[union-attr]

    def test_merge_rejects_cross_branch_causal_cycle(self) -> None:
        with Episodag(":memory:") as mem:
            n1 = mem.add_episode("Event A", valid_from=10.0, recorded_at=10.0)
            n2 = mem.add_episode("Event B", valid_from=20.0, recorded_at=20.0)
            mem.fork("side", from_branch="main")

            mem.link(n1.node_id, n2.node_id, EdgeType.CAUSED_BY, branch="main")
            mem.link(n2.node_id, n1.node_id, EdgeType.CAUSED_BY, branch="side")

            with self.assertRaises(MergeConflictError) as ctx:
                mem.merge("side", target="main", strategy=MergeStrategy.THEIRS)
            self.assertTrue(any(c.kind == "causal_cycle" for c in ctx.exception.conflicts))


if __name__ == "__main__":
    unittest.main()
