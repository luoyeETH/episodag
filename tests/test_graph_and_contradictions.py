"""Tests for causal DAG cycle prevention, traversal, explain(), and contradiction supersession."""

from __future__ import annotations

import unittest

from episodag import (
    CycleError,
    EdgeType,
    Episodag,
    MemoryLayer,
    beliefs_contradict,
)


class TestCausalGraphAndContradictions(unittest.TestCase):
    def test_cycle_rejection_self_loop_and_multihop(self) -> None:
        with Episodag(":memory:") as mem:
            n1 = mem.add_episode("Step 1: alert fired", valid_from=10.0, recorded_at=10.0)
            n2 = mem.add_episode("Step 2: pod restarted", valid_from=20.0, recorded_at=20.0)
            n3 = mem.add_episode("Step 3: cache cold", valid_from=30.0, recorded_at=30.0)
            n4 = mem.add_episode("Step 4: p99 degraded", valid_from=40.0, recorded_at=40.0)

            # Self-loop must be rejected for any edge type.
            for et in EdgeType:
                with self.assertRaises(CycleError):
                    mem.link(n1.node_id, n1.node_id, et)

            mem.link(n2.node_id, n1.node_id, EdgeType.CAUSED_BY)
            mem.link(n3.node_id, n2.node_id, EdgeType.DERIVED_FROM)
            mem.link(n4.node_id, n3.node_id, EdgeType.CAUSED_BY)

            # Direct reverse cycle rejected.
            with self.assertRaises(CycleError) as ctx2:
                mem.link(n1.node_id, n2.node_id, EdgeType.CAUSED_BY)
            self.assertEqual(ctx2.exception.cycle_path[0], n1.node_id)
            self.assertEqual(ctx2.exception.cycle_path[-1], n1.node_id)

            # 4-hop transitive cycle across mixed DAG edge types rejected.
            with self.assertRaises(CycleError) as ctx4:
                mem.link(n1.node_id, n4.node_id, EdgeType.SUPERSEDES)
            self.assertEqual(
                ctx4.exception.cycle_path,
                [n1.node_id, n4.node_id, n3.node_id, n2.node_id, n1.node_id],
            )

            # Non-DAG epistemic edges (supports / contradicts) are allowed between distinct nodes.
            e_sup = mem.link(n1.node_id, n4.node_id, EdgeType.SUPPORTS)
            self.assertEqual(e_sup.edge_type, EdgeType.SUPPORTS)

    def test_ancestors_descendants_and_explain_lineage(self) -> None:
        with Episodag(":memory:") as mem:
            root = mem.add_episode(
                "Disk IOPS saturated on replica-2",
                valid_from=100.0,
                recorded_at=100.0,
            )
            mid = mem.add_episode(
                "Replication lag exceeded 30s threshold",
                valid_from=110.0,
                recorded_at=110.0,
                caused_by=[root.node_id],
            )
            old_belief = mem.add_belief(
                "Read traffic routes to replica-2",
                subject="db.read_routing",
                predicate="target",
                value="replica-2",
                valid_from=50.0,
                recorded_at=50.0,
            )
            new_belief = mem.add_belief(
                "Read traffic routes to replica-3",
                subject="db.read_routing",
                predicate="target",
                value="replica-3",
                valid_from=120.0,
                recorded_at=120.0,
                derived_from=[mid.node_id],
            )
            evidence = mem.add_episode(
                "Health probe confirmed replica-3 lag is 40ms",
                valid_from=125.0,
                recorded_at=125.0,
                supports=[new_belief.node_id],
            )

            anc = mem.ancestors(new_belief.node_id)
            anc_ids = [n.node_id for n in anc]
            self.assertIn(mid.node_id, anc_ids)
            self.assertIn(root.node_id, anc_ids)
            self.assertIn(old_belief.node_id, anc_ids)

            desc = mem.descendants(root.node_id)
            self.assertEqual([n.node_id for n in desc], [mid.node_id, new_belief.node_id])

            exp = mem.explain(new_belief.node_id)
            self.assertEqual(
                [n.node_id for n in exp.causal_chain],
                [root.node_id, mid.node_id, new_belief.node_id],
            )
            self.assertEqual([n.node_id for n in exp.supporting], [evidence.node_id])
            self.assertEqual([n.node_id for n in exp.contradicting], [old_belief.node_id])
            self.assertEqual([n.node_id for n in exp.supersedes], [old_belief.node_id])
            self.assertIsNone(exp.superseded_by)

            # Explaining the older belief surfaces superseded_by.
            old_exp = mem.explain(old_belief.node_id)
            self.assertIsNotNone(old_exp.superseded_by)
            assert old_exp.superseded_by is not None
            self.assertEqual(old_exp.superseded_by.node_id, new_belief.node_id)

            # Bi-temporal explain before supersession hides future replacement.
            old_exp_before = mem.explain(old_belief.node_id, as_of=80.0)
            self.assertIsNone(old_exp_before.superseded_by)

    def test_automatic_contradiction_detection_modes(self) -> None:
        with Episodag(":memory:") as mem:
            # 1. Antonym polarity conflict (no explicit value field).
            f1 = mem.add_belief(
                "Dark mode feature flag is enabled",
                subject="feature.dark_mode",
                valid_from=100.0,
                recorded_at=100.0,
            )
            f2 = mem.add_belief(
                "Dark mode feature flag is disabled",
                subject="feature.dark_mode",
                valid_from=200.0,
                recorded_at=200.0,
            )
            f1_after = mem.get(f1.node_id)
            assert f1_after is not None
            self.assertEqual(f1_after.valid_to, 200.0)
            self.assertEqual(f1_after.superseded_by, f2.node_id)

            # 2. Negation flip conflict.
            p1 = mem.add_belief(
                "Allow stale cache reads during failover",
                subject="cache.stale_reads",
                valid_from=100.0,
                recorded_at=100.0,
            )
            p2 = mem.add_belief(
                "Do not allow stale cache reads during failover",
                subject="cache.stale_reads",
                valid_from=210.0,
                recorded_at=210.0,
            )
            p1_after = mem.get(p1.node_id)
            assert p1_after is not None
            self.assertEqual(p1_after.superseded_by, p2.node_id)

            # 3. Multi-valued predicate must NOT trigger false contradiction.
            m1 = mem.add_belief(
                "Service depends on redis",
                subject="svc.gateway",
                predicate="dependency",
                value="redis",
                valid_from=100.0,
                recorded_at=100.0,
            )
            m2 = mem.add_belief(
                "Service depends on postgres",
                subject="svc.gateway",
                predicate="dependency",
                value="postgres",
                valid_from=200.0,
                recorded_at=200.0,
            )
            self.assertFalse(beliefs_contradict(m1, m2)[0])
            self.assertIsNone(mem.get(m1.node_id).valid_to)  # type: ignore[union-attr]

            # 4. auto_supersede=False records contradiction edge without closing old belief.
            k1 = mem.add_belief(
                "Default model is sonnet",
                subject="llm.default",
                predicate="is",
                value="sonnet",
                valid_from=100.0,
                recorded_at=100.0,
            )
            k2 = mem.add_belief(
                "Default model is opus",
                subject="llm.default",
                predicate="is",
                value="opus",
                valid_from=200.0,
                recorded_at=200.0,
                auto_supersede=False,
            )
            self.assertIsNone(mem.get(k1.node_id).valid_to)  # type: ignore[union-attr]
            exp_k2 = mem.explain(k2.node_id)
            self.assertEqual([n.node_id for n in exp_k2.contradicting], [k1.node_id])
            self.assertEqual(exp_k2.supersedes, ())


if __name__ == "__main__":
    unittest.main()
