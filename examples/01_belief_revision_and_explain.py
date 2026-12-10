#!/usr/bin/env python3
"""Example 1: Multi-turn incident memory with belief revision, time travel, and explain()."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodag import EdgeType, Episodag


def main() -> None:
    with Episodag(":memory:") as mem:
        # Pin a durable operational invariant that should always fit into compiled context.
        policy = mem.add_belief(
            "Never execute destructive DDL on primary during active incident mitigation.",
            subject="ops.policy",
            predicate="ddl_guard",
            value="read-only-schema",
            pinned=True,
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
        )

        # Turn 1: initial belief about primary write region.
        old_region = mem.add_belief(
            "Primary write database region is us-east-1.",
            subject="db.primary_region",
            predicate="is",
            value="us-east-1",
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
        )

        # Turn 2: incident observations connected in a causal chain.
        alert = mem.add_episode(
            "Alert triggered: us-east-1 primary write p99 crossed 1400ms.",
            valid_from="2026-02-14T12:00:00Z",
            recorded_at="2026-02-14T12:00:00Z",
            tags=("incident", "latency"),
        )
        failover = mem.add_episode(
            "Failover controller promoted eu-central-1 standby to primary.",
            valid_from="2026-02-14T12:04:00Z",
            recorded_at="2026-02-14T12:04:00Z",
            caused_by=[alert.node_id],
            tags=("incident", "failover"),
        )

        # Turn 3: belief revision automatically detects contradiction and supersedes old_region.
        new_region = mem.add_belief(
            "Primary write database region is eu-central-1.",
            subject="db.primary_region",
            predicate="is",
            value="eu-central-1",
            valid_from="2026-02-14T12:05:00Z",
            recorded_at="2026-02-14T12:05:00Z",
            derived_from=[failover.node_id],
        )
        probe = mem.add_episode(
            "Synthetic write probe confirmed 28ms p99 in eu-central-1.",
            valid_from="2026-02-14T12:07:00Z",
            recorded_at="2026-02-14T12:07:00Z",
            supports=[new_region.node_id],
        )

        # Bi-temporal time travel: what did we believe before vs after failover?
        before = mem.list_nodes(subject="db.primary_region", as_of="2026-02-14T11:30:00Z")
        after = mem.list_nodes(subject="db.primary_region", as_of="2026-02-14T12:30:00Z")
        print("As of 11:30Z ->", [n.value for n in before])
        print("As of 12:30Z ->", [n.value for n in after])

        # Causal explanation for the current belief.
        explanation = mem.explain(new_region.node_id)
        print("\nExplain:", explanation.summary)
        print("Causal chain:", " -> ".join(n.node_id for n in explanation.causal_chain))
        print("Supporting:", [n.node_id for n in explanation.supporting])
        print("Supersedes:", [n.node_id for n in explanation.supersedes])

        # Deterministic token-budget context compilation.
        bundle = mem.compile(
            "primary database region failover",
            max_tokens=80,
            as_of="2026-02-14T12:30:00Z",
        )
        print(f"\nCompiled ({bundle.used_tokens}/{bundle.max_tokens} tokens, hash={bundle.receipt.determinism_hash[:16]}):")
        print(bundle.text)
        print("Evicted by reason:", bundle.receipt.evicted_by_reason())
        assert policy.node_id in [i.node.node_id for i in bundle.items]
        assert old_region.node_id not in [i.node.node_id for i in bundle.items]
        assert probe.node_id in [n.node_id for n in explanation.supporting]
        assert any(e.edge_type == EdgeType.DERIVED_FROM for e in explanation.causal_edges)


if __name__ == "__main__":
    main()
