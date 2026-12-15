"""Tests for hybrid scoring, pluggable hooks, strict token budget, and provenance receipts."""

from __future__ import annotations

from collections.abc import Sequence
import unittest

from episodag import (
    EdgeType,
    Episodag,
    EvictionReason,
    MemoryLayer,
    ScoringConfig,
)


class _CountingDeterministicEmbedder:
    """Simple bag-of-concept embedder to verify pluggable Embedder protocol + SQLite caching."""

    model_name = "test-concept-v1"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed(self, text: str) -> Sequence[float]:
        self.calls.append(text)
        low = text.lower()
        return [
            1.0 if any(k in low for k in ("database", "postgres", "sql", "storage")) else 0.0,
            1.0 if any(k in low for k in ("latency", "timeout", "failover", "incident")) else 0.0,
            1.0 if any(k in low for k in ("auth", "token", "oauth", "security")) else 0.0,
            0.25,
        ]


class _WordCountTokenizer:
    """Custom pluggable Tokenizer counting whitespace-separated words."""

    def count_tokens(self, text: str) -> int:
        words = text.split()
        return len(words) if words else 0


class TestScoringAndCompiler(unittest.TestCase):
    def test_strict_determinism_across_repeats_and_insertion_order(self) -> None:
        records = [
            {
                "node_id": "sem_alpha",
                "layer": "semantic",
                "content": "Primary database failover targets eu-central-1 replica",
                "subject": "db.failover",
                "predicate": "target",
                "value": "eu-central-1",
                "valid_from": 1000.0,
                "recorded_at": 1000.0,
            },
            {
                "node_id": "sem_beta",
                "layer": "semantic",
                "content": "Primary database failover targets eu-central-1 replica",
                "subject": "db.failover_backup",
                "predicate": "target",
                "value": "eu-central-1",
                "valid_from": 1000.0,
                "recorded_at": 1000.0,
            },
            {
                "node_id": "epi_gamma",
                "layer": "episodic",
                "content": "Failover runbook validated under synthetic load",
                "valid_from": 950.0,
                "recorded_at": 950.0,
            },
            {
                "node_id": "wrk_delta",
                "layer": "working",
                "content": "Checking replica quorum heartbeat metrics",
                "valid_from": 990.0,
                "recorded_at": 990.0,
            },
        ]

        with Episodag(":memory:") as m1, Episodag(":memory:") as m2:
            m1.ingest_batch(records)
            m2.ingest_batch(list(reversed(records)))

            hashes = set()
            texts = set()
            for _ in range(10):
                b1 = m1.compile("database failover replica", max_tokens=40, as_of=1100.0)
                b2 = m2.compile("database failover replica", max_tokens=40, as_of=1100.0)
                self.assertEqual(b1.receipt.determinism_hash, b2.receipt.determinism_hash)
                self.assertEqual(b1.text, b2.text)
                hashes.add(b1.receipt.determinism_hash)
                texts.add(b1.text)
            self.assertEqual(len(hashes), 1)
            self.assertEqual(len(texts), 1)

    def test_strict_max_tokens_invariant_across_budgets_and_oversized_pin(self) -> None:
        with Episodag(":memory:", tokenizer=_WordCountTokenizer()) as mem:
            big_pin = mem.add_belief(
                " ".join(f"invariant_{i}" for i in range(20)),
                pinned=True,
                valid_from=100.0,
                recorded_at=100.0,
            )
            for i in range(15):
                mem.add_episode(
                    " ".join(["database", "cache", f"event_{i}", *(f"tok{j}" for j in range(i + 2))]),
                    valid_from=100.0 + i,
                    recorded_at=100.0 + i,
                )

            big_pin_rendered_cost = mem.tokenizer.count_tokens(
                f"[semantic|{big_pin.node_id}|pinned] {big_pin.content}"
            )
            for budget in (0, 1, 5, 10, 17, 19, 20, 21, 35, 60, 150, 500):
                for mode in ("knapsack", "greedy"):
                    bundle = mem.compile(
                        "database cache event",
                        max_tokens=budget,
                        as_of=200.0,
                        packing=mode,  # type: ignore[arg-type]
                    )
                    actual_rendered = mem.tokenizer.count_tokens(bundle.text) if bundle.text else 0
                    self.assertLessEqual(bundle.used_tokens, budget)
                    self.assertLessEqual(actual_rendered, budget)
                    self.assertEqual(bundle.used_tokens, actual_rendered)
                    self.assertEqual(bundle.rendered_tokens, actual_rendered)
                    self.assertEqual(
                        len(bundle.receipt.included) + len(bundle.receipt.evicted),
                        bundle.receipt.total_candidates,
                    )
                    inc_ids = {i.node.node_id for i in bundle.receipt.included}
                    ev_main_ids = {
                        e.node_id for e in bundle.receipt.evicted if e.branch == "main"
                    }
                    self.assertTrue(inc_ids.isdisjoint(ev_main_ids))

                    if budget < big_pin_rendered_cost:
                        self.assertNotIn(big_pin.node_id, inc_ids)
                        ev_map = {e.node_id: e for e in bundle.receipt.evicted}
                        self.assertEqual(ev_map[big_pin.node_id].reason, EvictionReason.BUDGET_EXCEEDED)
                    else:
                        self.assertIn(big_pin.node_id, inc_ids)

    def test_knapsack_outperforms_greedy_on_tight_token_budget(self) -> None:
        with Episodag(":memory:", tokenizer=_WordCountTokenizer()) as mem:
            # Item A: 60 tokens, highest single score (confidence=1.0).
            n_a = mem.add_episode(
                "alpha signal " + " ".join(f"padA{i}" for i in range(58)),
                confidence=1.0,
                valid_from=1000.0,
                recorded_at=1000.0,
            )
            # Items B and C: 35 tokens each, lower confidence=0.62 -> individually < A, together > A.
            n_b = mem.add_episode(
                "alpha signal " + " ".join(f"padB{i}" for i in range(33)),
                confidence=0.62,
                valid_from=1000.0,
                recorded_at=1000.0,
            )
            n_c = mem.add_episode(
                "alpha signal " + " ".join(f"padC{i}" for i in range(33)),
                confidence=0.62,
                valid_from=1000.0,
                recorded_at=1000.0,
            )

            # Under _WordCountTokenizer, each rendered line adds 1 header word ([episodic|epi_...]):
            # n_a rendered = 61 tokens; n_b rendered = 36 tokens; n_c rendered = 36 tokens (sum=72).
            greedy_b = mem.compile(
                "alpha signal",
                max_tokens=72,
                as_of=1000.0,
                packing="greedy",
                include_causal_deps=False,
            )
            knap_b = mem.compile(
                "alpha signal",
                max_tokens=72,
                as_of=1000.0,
                packing="knapsack",
                include_causal_deps=False,
            )
            self.assertLessEqual(mem.tokenizer.count_tokens(greedy_b.text), 72)
            self.assertLessEqual(mem.tokenizer.count_tokens(knap_b.text), 72)
            self.assertEqual([i.node.node_id for i in greedy_b.items], [n_a.node_id])
            self.assertEqual({i.node.node_id for i in knap_b.items}, {n_b.node_id, n_c.node_id})
            greedy_val = sum(i.score.final_score for i in greedy_b.items)
            knap_val = sum(i.score.final_score for i in knap_b.items)
            self.assertGreater(knap_val, greedy_val)

    def test_provenance_receipt_accounts_all_eviction_reasons_and_causal_deps(self) -> None:
        with Episodag(":memory:", tokenizer=_WordCountTokenizer()) as mem:
            root = mem.add_episode(
                "Power substation tripped unexpectedly",
                valid_from=90.0,
                recorded_at=90.0,
            )
            old_b = mem.add_belief(
                "Datacenter cluster status is healthy",
                subject="dc.status",
                predicate="is",
                value="healthy",
                valid_from=50.0,
                recorded_at=50.0,
            )
            new_b = mem.add_belief(
                "Datacenter cluster status is degraded",
                subject="dc.status",
                predicate="is",
                value="degraded",
                valid_from=100.0,
                recorded_at=100.0,
                derived_from=[root.node_id],
            )
            future_b = mem.add_belief(
                "Datacenter cluster maintenance scheduled",
                subject="dc.maintenance",
                predicate="is",
                value="planned",
                valid_from=500.0,
                recorded_at=100.0,
            )
            low_conf = mem.add_episode(
                "Unrelated cafeteria menu note",
                confidence=0.05,
                valid_from=10.0,
                recorded_at=10.0,
            )
            oversized = mem.add_episode(
                "Datacenter cluster dump " + " ".join(f"w{i}" for i in range(100)),
                valid_from=95.0,
                recorded_at=95.0,
            )

            # Create a separate branch with a query-matching node to trigger BRANCH_EXCLUDED.
            mem.fork("alt-plan", from_branch="main", forked_at=105.0)
            alt_node = mem.add_episode(
                "Datacenter cluster recovery plan on alt branch",
                branch="alt-plan",
                valid_from=110.0,
                recorded_at=110.0,
            )

            bundle = mem.compile(
                "datacenter cluster status",
                max_tokens=20,
                branch="main",
                as_of=150.0,
                min_score=0.05,
                include_causal_deps=True,
            )

            inc_by_id = {i.node.node_id: i for i in bundle.items}
            self.assertIn(new_b.node_id, inc_by_id)
            self.assertIn(root.node_id, inc_by_id)
            self.assertEqual(inc_by_id[root.node_id].reason, "causal_dependency")
            self.assertEqual(inc_by_id[root.node_id].causal_anchor_id, new_b.node_id)

            ev_by_id = {(e.branch, e.node_id): e.reason for e in bundle.receipt.evicted}
            self.assertEqual(ev_by_id[("main", old_b.node_id)], EvictionReason.SUPERSEDED)
            self.assertEqual(ev_by_id[("main", future_b.node_id)], EvictionReason.NOT_YET_VALID)
            self.assertEqual(ev_by_id[("main", low_conf.node_id)], EvictionReason.LOW_SCORE)
            self.assertEqual(ev_by_id[("main", oversized.node_id)], EvictionReason.BUDGET_EXCEEDED)
            self.assertEqual(ev_by_id[("alt-plan", alt_node.node_id)], EvictionReason.BRANCH_EXCLUDED)

    def test_pluggable_embedder_protocol_and_sqlite_embedding_cache(self) -> None:
        embedder = _CountingDeterministicEmbedder()
        with Episodag(
            ":memory:",
            embedder=embedder,
            scoring_config=ScoringConfig(vector_weight=0.6),
        ) as mem:
            n_auth = mem.add_episode(
                "Rotate OAuth signing keys weekly",
                valid_from=100.0,
                recorded_at=100.0,
            )
            n_db = mem.add_episode(
                "Postgres vacuum runs nightly",
                valid_from=100.0,
                recorded_at=100.0,
            )

            b1 = mem.compile("security token rotation", max_tokens=128, as_of=110.0)
            first_call_count = len(embedder.calls)
            # 1 query + 2 node embeddings.
            self.assertEqual(first_call_count, 3)
            self.assertEqual(b1.items[0].node.node_id, n_auth.node_id)
            self.assertGreater(b1.items[0].score.vector_score, b1.items[1].score.vector_score)

            # Second compile reuses cached node embeddings (only 1 new call for query).
            b2 = mem.compile("security token rotation", max_tokens=128, as_of=110.0)
            self.assertEqual(len(embedder.calls), first_call_count + 1)
            self.assertEqual(b1.receipt.determinism_hash, b2.receipt.determinism_hash)
            self.assertEqual({i.node.node_id for i in b2.items}, {n_auth.node_id, n_db.node_id})


if __name__ == "__main__":
    unittest.main()
