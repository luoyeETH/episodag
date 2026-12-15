#!/usr/bin/env python3
"""Reproducible 10,000-node ingestion & deterministic compilation latency benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time

# Allow running directly from repo root without editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodag import CausalEdge, EdgeType, Episodag, MemoryLayer
from episodag.models import compute_edge_id

SERVICES = (
    "auth-gateway",
    "billing-worker",
    "checkout-api",
    "edge-router",
    "search-indexer",
    "ledger-sync",
    "session-cache",
    "vector-store",
    "telemetry-ingest",
    "order-matcher",
)

REGIONS = ("us-east-1", "us-west-2", "eu-central-1", "ap-southeast-1", "ap-northeast-1")

ACTIONS = (
    "failover promoted healthy standby replica after quorum check",
    "p99 latency spiked above SLO threshold under burst traffic",
    "TLS certificate rotation completed across edge ingress nodes",
    "connection pool exhausted due to unindexed analytical query",
    "circuit breaker opened after upstream rate limit 429 burst",
    "cache eviction storm triggered after deployment key prefix drift",
    "schema migration dry-run verified zero table-lock regressions",
    "canary rollback restored baseline error rate within 30 seconds",
    "memory compaction reduced heap fragmentation by 41 percent",
    "audit checkpoint verified causal provenance hash continuity",
)

BENCH_QUERIES = (
    "auth-gateway failover replica quorum",
    "checkout-api p99 latency spike SLO",
    "edge-router TLS certificate rotation",
    "session-cache eviction storm key prefix",
    "billing-worker connection pool unindexed query",
    "order-matcher circuit breaker rate limit 429",
    "ledger-sync audit checkpoint provenance hash",
    "search-indexer schema migration dry-run",
    "vector-store canary rollback error rate",
    "telemetry-ingest memory compaction heap",
)


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def run_benchmark(
    *,
    num_nodes: int = 10_000,
    num_edges: int = 5_000,
    num_queries: int = 100,
    max_tokens: int = 512,
    seed: int = 42,
) -> dict[str, object]:
    rng = random.Random(seed)
    base_ts = 1_767_225_600.0  # 2026-01-01T00:00:00Z

    records: list[dict[str, object]] = []
    for i in range(num_nodes):
        svc = SERVICES[i % len(SERVICES)]
        region = REGIONS[(i // len(SERVICES)) % len(REGIONS)]
        action = ACTIONS[rng.randrange(len(ACTIONS))]
        ts = base_ts + i * 60.0

        if i < 8:
            layer = MemoryLayer.SEMANTIC.value
            pinned = True
            subject = f"policy.invariant_{i}"
            predicate = "rule"
            value = f"enforce-{svc}"
            content = f"Invariant {i}: {svc} in {region} must enforce strict budget and schema checks."
        elif i % 20 == 0:
            layer = MemoryLayer.WORKING.value
            pinned = False
            subject = ""
            predicate = ""
            value = ""
            content = f"Working scratchpad #{i}: investigating {svc} in {region} ({action})."
        elif i % 4 == 0:
            layer = MemoryLayer.SEMANTIC.value
            pinned = False
            subject = f"{svc}.config_{i % 250}"
            predicate = "region"
            value = region
            content = f"Belief #{i}: {svc} active region is {region}; last verified after {action}."
        else:
            layer = MemoryLayer.EPISODIC.value
            pinned = False
            subject = ""
            predicate = ""
            value = ""
            content = f"Episode #{i} on {svc} ({region}): {action} with trace token t_{i % 997}."

        records.append(
            {
                "node_id": f"{layer[:3]}_{i:06d}",
                "layer": layer,
                "content": content,
                "subject": subject,
                "predicate": predicate,
                "value": value,
                "confidence": round(0.6 + 0.4 * rng.random(), 3),
                "pinned": pinned,
                "valid_from": ts,
                "recorded_at": ts,
                "tags": (svc, region),
            }
        )

    as_of_ts = base_ts + num_nodes * 60.0 + 300.0

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench_10k.db"
        with Episodag(db_path) as mem:
            t_ingest_0 = time.perf_counter()
            mem.ingest_batch(records, auto_supersede=False)
            ingest_ms = (time.perf_counter() - t_ingest_0) * 1000.0

            # Build acyclic causal DAG edges (higher index -> lower index guarantees acyclicity).
            edge_objects: list[CausalEdge] = []
            seen_edges: set[tuple[str, str, EdgeType]] = set()
            edge_types = (EdgeType.CAUSED_BY, EdgeType.DERIVED_FROM, EdgeType.SUPPORTS)
            attempts = 0
            while len(edge_objects) < num_edges and attempts < num_edges * 4:
                attempts += 1
                src_idx = rng.randrange(10, num_nodes)
                span = min(src_idx, rng.randint(1, 32))
                dst_idx = src_idx - span
                et = edge_types[attempts % len(edge_types)]
                src_id = str(records[src_idx]["node_id"])
                dst_id = str(records[dst_idx]["node_id"])
                key = (src_id, dst_id, et)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edge_objects.append(
                    CausalEdge(
                        edge_id=compute_edge_id(src_id, dst_id, et),
                        source_id=src_id,
                        target_id=dst_id,
                        edge_type=et,
                        branch="main",
                        weight=1.0,
                        recorded_at=float(records[src_idx]["recorded_at"]),
                    )
                )

            t_edges_0 = time.perf_counter()
            mem.storage.insert_edges_batch(edge_objects)
            edges_ms = (time.perf_counter() - t_edges_0) * 1000.0

            # Warmup SQLite page cache and FTS5 index.
            for w in range(5):
                mem.compile(BENCH_QUERIES[w % len(BENCH_QUERIES)], max_tokens=max_tokens, as_of=as_of_ts)

            knapsack_latencies: list[float] = []
            greedy_latencies: list[float] = []
            determinism_checks = 0
            budget_checks = 0

            for q_idx in range(num_queries):
                query = BENCH_QUERIES[q_idx % len(BENCH_QUERIES)]

                t0 = time.perf_counter()
                b1 = mem.compile(query, max_tokens=max_tokens, as_of=as_of_ts, packing="knapsack")
                knapsack_latencies.append((time.perf_counter() - t0) * 1000.0)

                b2 = mem.compile(query, max_tokens=max_tokens, as_of=as_of_ts, packing="knapsack")
                if b1.receipt.determinism_hash != b2.receipt.determinism_hash or b1.text != b2.text:
                    raise AssertionError(f"Determinism violation on query {query!r}")
                determinism_checks += 1
                actual_k_tokens = mem.tokenizer.count_tokens(b1.text) if b1.text else 0
                if b1.used_tokens > max_tokens or actual_k_tokens > max_tokens:
                    raise AssertionError(
                        f"Rendered token ceiling violated: used={b1.used_tokens}, "
                        f"actual={actual_k_tokens}, max={max_tokens}"
                    )
                if b1.used_tokens != actual_k_tokens:
                    raise AssertionError(
                        f"Reported used_tokens mismatch: used={b1.used_tokens}, actual={actual_k_tokens}"
                    )
                budget_checks += 1

                tg0 = time.perf_counter()
                bg = mem.compile(query, max_tokens=max_tokens, as_of=as_of_ts, packing="greedy")
                greedy_latencies.append((time.perf_counter() - tg0) * 1000.0)
                actual_g_tokens = mem.tokenizer.count_tokens(bg.text) if bg.text else 0
                if bg.used_tokens > max_tokens or actual_g_tokens > max_tokens:
                    raise AssertionError(
                        f"Greedy rendered token ceiling violated: used={bg.used_tokens}, "
                        f"actual={actual_g_tokens}, max={max_tokens}"
                    )

            t_fork_0 = time.perf_counter()
            mem.fork("speculative-bench", from_branch="main")
            fork_ms = (time.perf_counter() - t_fork_0) * 1000.0

            db_size_bytes = os.path.getsize(db_path)

    knapsack_sorted = sorted(knapsack_latencies)
    greedy_sorted = sorted(greedy_latencies)

    return {
        "nodes": num_nodes,
        "edges": len(edge_objects),
        "queries": num_queries,
        "max_tokens": max_tokens,
        "seed": seed,
        "ingest_ms": round(ingest_ms, 2),
        "ingest_nodes_per_sec": round(num_nodes / (ingest_ms / 1000.0), 1),
        "edges_ingest_ms": round(edges_ms, 2),
        "fork_ms": round(fork_ms, 2),
        "db_size_mb": round(db_size_bytes / (1024 * 1024), 2),
        "knapsack_compile_ms": {
            "p50": round(percentile(knapsack_sorted, 50), 2),
            "p95": round(percentile(knapsack_sorted, 95), 2),
            "p99": round(percentile(knapsack_sorted, 99), 2),
            "mean": round(statistics.mean(knapsack_sorted), 2),
        },
        "greedy_compile_ms": {
            "p50": round(percentile(greedy_sorted, 50), 2),
            "p95": round(percentile(greedy_sorted, 95), 2),
            "p99": round(percentile(greedy_sorted, 99), 2),
            "mean": round(statistics.mean(greedy_sorted), 2),
        },
        "determinism_verified": f"{determinism_checks}/{num_queries}",
        "budget_invariant_verified": f"{budget_checks}/{num_queries}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="episodag 10k-node compilation latency benchmark.")
    parser.add_argument("--nodes", type=int, default=10_000, help="Number of memory nodes (default: 10000).")
    parser.add_argument("--edges", type=int, default=5_000, help="Number of causal edges (default: 5000).")
    parser.add_argument("--queries", type=int, default=100, help="Timed compile queries (default: 100).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Token budget per compile (default: 512).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    result = run_benchmark(
        num_nodes=args.nodes,
        num_edges=args.edges,
        num_queries=args.queries,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return

    knap = result["knapsack_compile_ms"]
    grdy = result["greedy_compile_ms"]
    print(f"episodag Benchmark ({result['nodes']:,} nodes, {result['edges']:,} causal edges, max_tokens={result['max_tokens']})")
    print("-" * 72)
    print(f"Batch ingest:       {result['ingest_ms']:>8.2f} ms  ({result['ingest_nodes_per_sec']:,.1f} nodes/sec)")
    print(f"Causal edges load:  {result['edges_ingest_ms']:>8.2f} ms")
    print(f"Branch fork (10k):  {result['fork_ms']:>8.2f} ms")
    print(f"SQLite DB size:     {result['db_size_mb']:>8.2f} MB")
    print(
        f"Compile (knapsack): p50={knap['p50']:.2f} ms | p95={knap['p95']:.2f} ms | "  # type: ignore[index]
        f"p99={knap['p99']:.2f} ms | mean={knap['mean']:.2f} ms"  # type: ignore[index]
    )
    print(
        f"Compile (greedy):   p50={grdy['p50']:.2f} ms | p95={grdy['p95']:.2f} ms | "  # type: ignore[index]
        f"p99={grdy['p99']:.2f} ms | mean={grdy['mean']:.2f} ms"  # type: ignore[index]
    )
    print(f"Determinism check:  {result['determinism_verified']} identical hashes")
    print(f"Budget invariant:   {result['budget_invariant_verified']} strictly <= {result['max_tokens']} tokens")


if __name__ == "__main__":
    main()
