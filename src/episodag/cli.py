"""Command-line interface for episodag."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys
from typing import Any

from episodag import __version__
from episodag.mcp_server import MCPServer
from episodag.memory import Episodag
from episodag.models import (
    CycleError,
    EdgeType,
    EpisodagError,
    MemoryLayer,
    MergeConflictError,
    MergeStrategy,
    format_timestamp,
)


def _add_common_flags(parser: argparse.ArgumentParser, *, is_root: bool = False) -> None:
    parser.add_argument(
        "--db",
        default="episodag.db" if is_root else argparse.SUPPRESS,
        help="Path to SQLite database file (default: episodag.db, or ':memory:' for demo).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False if is_root else argparse.SUPPRESS,
        help="Emit machine-readable JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="episodag",
        description="Deterministic SQLite causal-episodic memory and token-budget context compiler.",
    )
    parser.add_argument("--version", action="version", version=f"episodag {__version__}")
    _add_common_flags(parser, is_root=True)

    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Initialize an episodag SQLite database.")
    _add_common_flags(p_init)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest a memory node into working, episodic, or semantic layer.")
    _add_common_flags(p_ingest)
    p_ingest.add_argument("content", help="Memory text content.")
    p_ingest.add_argument(
        "--layer",
        choices=[m.value for m in MemoryLayer],
        default=MemoryLayer.EPISODIC.value,
        help="Memory layer (default: episodic).",
    )
    p_ingest.add_argument("--branch", default=None, help="Target branch (default: checked-out branch).")
    p_ingest.add_argument("--subject", default="", help="Belief subject key.")
    p_ingest.add_argument("--predicate", default="", help="Belief predicate/relation key.")
    p_ingest.add_argument("--value", default="", help="Canonical belief value for contradiction checks.")
    p_ingest.add_argument("--confidence", type=float, default=1.0, help="Confidence score in [0.0, 1.0].")
    p_ingest.add_argument("--pin", action="store_true", help="Pin node as high-priority invariant.")
    p_ingest.add_argument("--valid-from", default=None, help="Bi-temporal valid_from (ISO-8601 UTC or epoch).")
    p_ingest.add_argument("--recorded-at", default=None, help="System recorded_at (ISO-8601 UTC or epoch).")
    p_ingest.add_argument("--node-id", default=None, help="Optional explicit node ID.")
    p_ingest.add_argument("--tag", action="append", default=[], help="Tag (repeatable).")
    p_ingest.add_argument("--caused-by", action="append", default=[], help="Causal predecessor ID (repeatable).")
    p_ingest.add_argument("--derived-from", action="append", default=[], help="Source lineage ID (repeatable).")
    p_ingest.add_argument("--supports", action="append", default=[], help="Supported belief ID (repeatable).")
    p_ingest.add_argument(
        "--no-supersede",
        action="store_true",
        help="Record contradictions without automatically superseding older active beliefs.",
    )

    # link
    p_link = sub.add_parser("link", help="Create a typed causal DAG edge between two memory nodes.")
    _add_common_flags(p_link)
    p_link.add_argument("source_id", help="Source node ID (e.g., effect or newer belief).")
    p_link.add_argument("target_id", help="Target node ID (e.g., root cause or superseded belief).")
    p_link.add_argument(
        "--type",
        dest="edge_type",
        required=True,
        choices=[e.value for e in EdgeType],
        help="Typed causal/epistemic relation.",
    )
    p_link.add_argument("--branch", default=None, help="Target branch.")
    p_link.add_argument("--weight", type=float, default=1.0, help="Edge weight (default: 1.0).")

    # compile
    p_compile = sub.add_parser("compile", help="Compile a deterministic token-bounded context bundle.")
    _add_common_flags(p_compile)
    p_compile.add_argument("query", nargs="?", default="", help="Retrieval query.")
    p_compile.add_argument("--max-tokens", type=int, default=512, help="Strict token budget ceiling.")
    p_compile.add_argument("--branch", default=None, help="Branch to compile from.")
    p_compile.add_argument("--as-of", default=None, help="Bi-temporal valid-time instant (ISO-8601 or epoch).")
    p_compile.add_argument("--recorded-as-of", default=None, help="System-time instant (ISO-8601 or epoch).")
    p_compile.add_argument(
        "--packing",
        choices=["knapsack", "greedy"],
        default="knapsack",
        help="Packing algorithm (default: knapsack).",
    )
    p_compile.add_argument(
        "--budget-mode",
        choices=["exact", "estimated"],
        default="exact",
        help="Token budget enforcement mode: exact rendered-text ceiling (default) or fast content estimate.",
    )
    p_compile.add_argument("--min-score", type=float, default=0.0, help="Minimum score cutoff.")
    p_compile.add_argument(
        "--layer",
        action="append",
        choices=[m.value for m in MemoryLayer],
        default=None,
        help="Restrict to specific memory layer(s) (repeatable).",
    )
    p_compile.add_argument("--no-causal-deps", action="store_true", help="Disable causal ancestor inclusion.")
    p_compile.add_argument("--receipt", action="store_true", help="Print full provenance receipt breakdown.")

    # explain
    p_explain = sub.add_parser(
        "explain",
        help="Explain why memories were selected/excluded for a query, or trace a node's causal lineage.",
    )
    _add_common_flags(p_explain)
    p_explain.add_argument(
        "target",
        help="Natural-language retrieval query or memory node ID (auto-detected unless --query/--node is set).",
    )
    p_explain.add_argument("--query", dest="force_query", action="store_true", help="Force query-level retrieval explanation.")
    p_explain.add_argument("--node", dest="force_node", action="store_true", help="Force node-level causal lineage explanation.")
    p_explain.add_argument("--branch", default=None, help="Branch to inspect.")
    p_explain.add_argument("--as-of", default=None, help="Optional bi-temporal valid-time cutoff.")
    p_explain.add_argument("--recorded-as-of", default=None, help="Optional system-time cutoff (query mode).")
    p_explain.add_argument("--max-tokens", type=int, default=2048, help="Token budget for query explanation (default: 2048).")
    p_explain.add_argument(
        "--packing",
        choices=["knapsack", "greedy"],
        default="knapsack",
        help="Packing algorithm for query explanation (default: knapsack).",
    )
    p_explain.add_argument(
        "--budget-mode",
        choices=["exact", "estimated"],
        default="exact",
        help="Token budget enforcement mode for query explanation (default: exact).",
    )
    p_explain.add_argument("--min-score", type=float, default=0.0, help="Minimum score cutoff (query mode).")
    p_explain.add_argument(
        "--layer",
        action="append",
        choices=[m.value for m in MemoryLayer],
        default=None,
        help="Restrict query explanation to specific memory layer(s).",
    )
    p_explain.add_argument("--no-causal-deps", action="store_true", help="Disable causal ancestor inclusion (query mode).")
    p_explain.add_argument("--max-depth", type=int, default=12, help="Maximum causal traversal depth (node mode).")

    # branch
    p_branch = sub.add_parser("branch", help="Git-like memory branching: list, fork, checkout, snapshot, rollback.")
    _add_common_flags(p_branch)
    bsub = p_branch.add_subparsers(dest="branch_action")

    p_b_list = bsub.add_parser("list", help="List branches.")
    _add_common_flags(p_b_list)

    p_b_fork = bsub.add_parser("fork", help="Fork a new memory branch.")
    _add_common_flags(p_b_fork)
    p_b_fork.add_argument("name", help="New branch name.")
    p_b_fork.add_argument("--from", dest="from_branch", default=None, help="Source branch to fork from.")
    p_b_fork.add_argument("--description", default="", help="Optional branch description.")

    p_b_co = bsub.add_parser("checkout", help="Switch active branch.")
    _add_common_flags(p_b_co)
    p_b_co.add_argument("name", help="Existing branch name.")

    p_b_snap = bsub.add_parser("snapshot", help="Create an immutable branch snapshot.")
    _add_common_flags(p_b_snap)
    p_b_snap.add_argument("--branch", default=None, help="Branch to snapshot.")
    p_b_snap.add_argument("--label", default="", help="Optional snapshot label.")

    p_b_snaps = bsub.add_parser("snapshots", help="List snapshots.")
    _add_common_flags(p_b_snaps)
    p_b_snaps.add_argument("--branch", default=None, help="Filter by branch.")

    p_b_rb = bsub.add_parser("rollback", help="Restore a branch to a saved snapshot.")
    _add_common_flags(p_b_rb)
    p_b_rb.add_argument("snapshot_id", help="Snapshot ID to restore.")

    p_b_del = bsub.add_parser("delete", help="Delete an inactive non-main branch.")
    _add_common_flags(p_b_del)
    p_b_del.add_argument("name", help="Branch name to delete.")

    # diff
    p_diff = sub.add_parser("diff", help="Diff two memory branches including semantic conflicts.")
    _add_common_flags(p_diff)
    p_diff.add_argument("branch_a", help="Base branch.")
    p_diff.add_argument("branch_b", help="Candidate branch.")

    # merge
    p_merge = sub.add_parser("merge", help="Merge source branch into target branch.")
    _add_common_flags(p_merge)
    p_merge.add_argument("source", help="Source branch to merge.")
    p_merge.add_argument("--into", dest="target", default=None, help="Target branch (default: checked-out branch).")
    p_merge.add_argument(
        "--strategy",
        choices=[s.value for s in MergeStrategy],
        default=MergeStrategy.FAIL_ON_CONFLICT.value,
        help="Conflict resolution strategy (default: fail_on_conflict).",
    )

    # gc
    p_gc = sub.add_parser("gc", help="Garbage-collect expired working notes or superseded beliefs.")
    _add_common_flags(p_gc)
    p_gc.add_argument("--branch", default=None, help="Branch to clean.")
    p_gc.add_argument("--prune-superseded", action="store_true", help="Prune superseded historical nodes.")
    p_gc.add_argument("--prune-working", action="store_true", help="Prune working scratchpad nodes.")
    p_gc.add_argument("--older-than-days", type=float, default=None, help="Age cutoff in days.")
    p_gc.add_argument("--dry-run", action="store_true", help="Report candidates without deleting.")
    p_gc.add_argument("--vacuum", action="store_true", help="Run SQLite VACUUM after pruning.")

    # stats
    p_stats = sub.add_parser("stats", help="Display store, branch, and graph statistics.")
    _add_common_flags(p_stats)
    p_stats.add_argument("--branch", default=None, help="Branch to inspect.")

    # serve-mcp
    p_mcp = sub.add_parser("serve-mcp", help="Run the built-in stdio JSON-RPC 2.0 MCP server.")
    _add_common_flags(p_mcp)
    p_mcp.add_argument("--default-branch", default=None, help="Optional default branch for MCP calls.")

    # demo
    p_demo = sub.add_parser("demo", help="Run a self-contained end-to-end showcase.")
    _add_common_flags(p_demo)
    p_demo.add_argument(
        "--persist",
        action="store_true",
        help="Persist demo database at --db instead of running in-memory.",
    )

    return parser


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _run_demo(args: argparse.Namespace) -> dict[str, Any]:
    db_target = args.db if getattr(args, "persist", False) else ":memory:"
    with Episodag(db_target) as mem:
        pin = mem.add_belief(
            "Production failover requires zero unverified schema migrations.",
            subject="ops.policy",
            predicate="migration_rule",
            value="zero-unverified",
            pinned=True,
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
            tags=("policy", "production"),
        )
        ep1 = mem.add_episode(
            "Observed 950ms p99 write latency spike on primary database in us-east-1.",
            valid_from="2026-01-10T09:00:00Z",
            recorded_at="2026-01-10T09:00:00Z",
            tags=("incident", "latency", "database"),
        )
        b_old = mem.add_belief(
            "Primary database write region is us-east-1.",
            subject="db.primary_region",
            predicate="is",
            value="us-east-1",
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
            tags=("database", "region"),
        )
        ep2 = mem.add_episode(
            "Automated failover promoted eu-central-1 replica to primary after quorum health check.",
            valid_from="2026-01-10T09:05:00Z",
            recorded_at="2026-01-10T09:05:00Z",
            caused_by=[ep1.node_id],
            tags=("incident", "failover", "database"),
        )
        b_new = mem.add_belief(
            "Primary database write region is eu-central-1.",
            subject="db.primary_region",
            predicate="is",
            value="eu-central-1",
            valid_from="2026-01-10T09:06:00Z",
            recorded_at="2026-01-10T09:06:00Z",
            derived_from=[ep2.node_id],
            tags=("database", "region"),
        )
        mem.add_working(
            "Drafting post-incident verification checklist for eu-central-1 write throughput.",
            valid_from="2026-01-10T09:10:00Z",
            recorded_at="2026-01-10T09:10:00Z",
            tags=("working", "incident"),
        )

        # Speculative branch with conflicting belief + safe rollback demonstration.
        snap_before = mem.snapshot(branch="main", label="pre-speculation", created_at="2026-01-10T09:15:00Z")
        mem.fork("speculative-ap", from_branch="main", forked_at="2026-01-10T09:16:00Z")
        mem.add_belief(
            "Primary database write region is ap-southeast-1.",
            branch="speculative-ap",
            subject="db.primary_region",
            predicate="is",
            value="ap-southeast-1",
            valid_from="2026-01-10T09:17:00Z",
            recorded_at="2026-01-10T09:17:00Z",
        )
        branch_diff = mem.diff("main", "speculative-ap")

        # Bi-temporal queries: before vs after failover.
        before_nodes = mem.list_nodes(
            subject="db.primary_region",
            as_of="2026-01-10T08:00:00Z",
        )
        after_nodes = mem.list_nodes(
            subject="db.primary_region",
            as_of="2026-01-10T09:30:00Z",
        )

        explanation = mem.explain(b_new.node_id)
        bundle = mem.compile(
            "primary database region failover",
            max_tokens=160,
            as_of="2026-01-10T09:30:00Z",
        )
        bundle_repeat = mem.compile(
            "primary database region failover",
            max_tokens=160,
            as_of="2026-01-10T09:30:00Z",
        )
        deterministic = bundle.receipt.determinism_hash == bundle_repeat.receipt.determinism_hash

        payload = {
            "db": db_target,
            "pinned_node": pin.node_id,
            "bitemporal": {
                "as_of_08_00": [n.value for n in before_nodes],
                "as_of_09_30": [n.value for n in after_nodes],
                "superseded_node": b_old.node_id,
                "active_node": b_new.node_id,
            },
            "explain": {
                "target": explanation.target.node_id,
                "causal_chain": [n.node_id for n in explanation.causal_chain],
                "supersedes": [n.node_id for n in explanation.supersedes],
                "summary": explanation.summary,
            },
            "branching": {
                "snapshot_id": snap_before.snapshot_id,
                "diff_summary": branch_diff.to_dict()["summary"],
                "branch_excluded_audit": [
                    e.to_dict()
                    for e in bundle.receipt.evicted
                    if e.reason.value == "branch_excluded"
                ],
            },
            "compile": {
                "used_tokens": bundle.used_tokens,
                "max_tokens": bundle.max_tokens,
                "determinism_hash": bundle.receipt.determinism_hash,
                "deterministic_verified": deterministic,
                "evicted_by_reason": bundle.receipt.evicted_by_reason(),
                "text": bundle.text,
            },
        }
        return payload


def _format_demo_human(payload: dict[str, Any]) -> str:
    lines = [
        "=== episodag End-to-End Demo ===",
        "",
        "1. Bi-Temporal Belief Revision:",
        f"   as_of 2026-01-10T08:00:00Z -> db.primary_region = {payload['bitemporal']['as_of_08_00']}",
        f"   as_of 2026-01-10T09:30:00Z -> db.primary_region = {payload['bitemporal']['as_of_09_30']}",
        f"   superseded: {payload['bitemporal']['superseded_node']} -> active: {payload['bitemporal']['active_node']}",
        "",
        "2. Causal Provenance Explanation:",
        f"   chain: {' -> '.join(payload['explain']['causal_chain'])}",
        f"   supersedes: {payload['explain']['supersedes']}",
        "",
        "3. Speculative Branch Diff (main vs speculative-ap):",
        f"   snapshot: {payload['branching']['snapshot_id']}",
        f"   diff: {payload['branching']['diff_summary']}",
        "",
        "4. Deterministic Context Compilation:",
        f"   budget: {payload['compile']['used_tokens']} / {payload['compile']['max_tokens']} tokens",
        f"   determinism_hash: {payload['compile']['determinism_hash'][:24]}... (verified={payload['compile']['deterministic_verified']})",
        f"   evicted_by_reason: {payload['compile']['evicted_by_reason']}",
        "",
        "Compiled Context Bundle:",
        payload["compile"]["text"],
    ]
    return "\n".join(lines)


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            payload = _run_demo(args)
            if args.json:
                _print_json(payload)
            else:
                print(_format_demo_human(payload))
            return 0

        if args.command == "serve-mcp":
            with Episodag(args.db) as mem:
                server = MCPServer(mem, default_branch=args.default_branch)
                server.serve_stdio()
            return 0

        with Episodag(args.db) as mem:
            if args.command == "init":
                stats = mem.stats()
                if args.json:
                    _print_json(stats.to_dict())
                else:
                    print(
                        f"Initialized episodag store at {stats.db_path} "
                        f"(schema v{stats.schema_version}, branch={stats.current_branch})"
                    )
                return 0

            if args.command == "ingest":
                node = mem.ingest(
                    args.content,
                    layer=args.layer,
                    branch=args.branch,
                    subject=args.subject,
                    predicate=args.predicate,
                    value=args.value,
                    confidence=args.confidence,
                    pinned=args.pin,
                    valid_from=args.valid_from,
                    recorded_at=args.recorded_at,
                    tags=args.tag,
                    node_id=args.node_id,
                    caused_by=args.caused_by,
                    derived_from=args.derived_from,
                    supports=args.supports,
                    auto_supersede=not args.no_supersede,
                )
                if args.json:
                    _print_json(node.to_dict())
                else:
                    print(
                        f"Ingested {node.node_id} [{node.layer.value}] "
                        f"branch={node.branch} tokens={node.token_count}"
                    )
                return 0

            if args.command == "link":
                edge = mem.link(
                    args.source_id,
                    args.target_id,
                    args.edge_type,
                    branch=args.branch,
                    weight=args.weight,
                )
                if args.json:
                    _print_json(edge.to_dict())
                else:
                    print(
                        f"Linked {edge.source_id} --{edge.edge_type.value}--> {edge.target_id} "
                        f"({edge.edge_id}, branch={edge.branch})"
                    )
                return 0

            if args.command == "compile":
                bundle = mem.compile(
                    args.query,
                    max_tokens=args.max_tokens,
                    branch=args.branch,
                    as_of=args.as_of,
                    recorded_as_of=args.recorded_as_of,
                    include_causal_deps=not args.no_causal_deps,
                    min_score=args.min_score,
                    layers=args.layer,
                    packing=args.packing,
                    budget_mode=args.budget_mode,
                )
                if args.json:
                    _print_json(bundle.to_dict())
                else:
                    if bundle.text:
                        print(bundle.text)
                    else:
                        print("(empty context bundle)")
                    if args.receipt:
                        r = bundle.receipt
                        print("\n--- Provenance Receipt ---")
                        print(
                            f"branch={r.branch} tokens={r.used_tokens}/{r.max_tokens} "
                            f"(rendered={r.rendered_tokens}, content={r.content_tokens}, "
                            f"budget_mode={r.budget_mode}, tokenizer={r.tokenizer_name}/{r.tokenizer_mode}) "
                            f"included={len(r.included)} evicted={len(r.evicted)} "
                            f"packing={r.packing} compile_ms={r.compile_ms:.2f}"
                        )
                        if r.omitted_edges or r.trimmed_items:
                            print(
                                f"post_render_adjustments: trimmed_items={r.trimmed_items} "
                                f"omitted_edges={r.omitted_edges}"
                            )
                        print(f"determinism_hash={r.determinism_hash}")
                        if r.evicted:
                            print(f"evicted_by_reason={r.evicted_by_reason()}")
                            for ev in r.evicted:
                                preview = f' "{ev.content}"' if ev.content else ""
                                print(
                                    f"  - {ev.node_id} ({ev.branch}) [{ev.reason.value}] "
                                    f"cost={ev.token_cost} score={ev.score:.4f} {ev.detail}{preview}"
                                )
                return 0

            if args.command == "explain":
                if args.force_node and args.force_query:
                    raise ValueError("Cannot specify both --node and --query")

                use_node_mode = args.force_node or (
                    not args.force_query
                    and mem.get(args.target, branch=args.branch) is not None
                )
                if use_node_mode:
                    exp = mem.explain(
                        args.target,
                        branch=args.branch,
                        as_of=args.as_of,
                        max_depth=args.max_depth,
                    )
                    if args.json:
                        _print_json(exp.to_dict())
                    else:
                        print(exp.summary)
                        print("\nCausal Chain:")
                        for idx, node in enumerate(exp.causal_chain, start=1):
                            marker = " (target)" if node.node_id == exp.target.node_id else ""
                            print(f"  {idx}. [{node.layer.value}|{node.node_id}]{marker} {node.content}")
                        if exp.supporting:
                            print("\nSupporting Evidence:")
                            for node in exp.supporting:
                                print(f"  + [{node.node_id}] {node.content}")
                        if exp.contradicting:
                            print("\nContradicting Evidence:")
                            for node in exp.contradicting:
                                print(f"  ! [{node.node_id}] {node.content}")
                        if exp.supersedes:
                            print("\nSupersedes:")
                            for node in exp.supersedes:
                                print(f"  ~ [{node.node_id}] {node.content}")
                        if exp.superseded_by:
                            print(
                                f"\nSuperseded By: [{exp.superseded_by.node_id}] {exp.superseded_by.content}"
                            )
                    return 0

                qexp = mem.explain_query(
                    args.target,
                    max_tokens=args.max_tokens,
                    branch=args.branch,
                    as_of=args.as_of,
                    recorded_as_of=args.recorded_as_of,
                    include_causal_deps=not args.no_causal_deps,
                    min_score=args.min_score,
                    layers=args.layer,
                    packing=args.packing,
                    budget_mode=args.budget_mode,
                )
                if args.json:
                    _print_json(qexp.to_dict())
                else:
                    print(qexp.format_text())
                return 0

            if args.command == "branch":
                action = args.branch_action or "list"
                if action == "list":
                    branches = mem.list_branches()
                    if args.json:
                        _print_json([b.to_dict() for b in branches])
                    else:
                        for b in branches:
                            star = "*" if b.is_current else " "
                            parent = f" <- {b.parent_branch}" if b.parent_branch else ""
                            print(
                                f"{star} {b.name}{parent}  "
                                f"(nodes={b.node_count}, edges={b.edge_count})"
                            )
                    return 0
                if action == "fork":
                    info = mem.fork(
                        args.name,
                        from_branch=args.from_branch,
                        description=args.description,
                    )
                    if args.json:
                        _print_json(info.to_dict())
                    else:
                        print(
                            f"Forked branch '{info.name}' from '{info.parent_branch}' "
                            f"(nodes={info.node_count}, edges={info.edge_count})"
                        )
                    return 0
                if action == "checkout":
                    info = mem.checkout(args.name)
                    if args.json:
                        _print_json(info.to_dict())
                    else:
                        print(f"Switched to branch '{info.name}'")
                    return 0
                if action == "snapshot":
                    snap = mem.snapshot(branch=args.branch, label=args.label)
                    if args.json:
                        _print_json(snap.to_dict())
                    else:
                        print(
                            f"Created snapshot {snap.snapshot_id} on '{snap.branch}' "
                            f"(nodes={snap.node_count}, edges={snap.edge_count})"
                        )
                    return 0
                if action == "snapshots":
                    snaps = mem.list_snapshots(branch=args.branch)
                    if args.json:
                        _print_json([s.to_dict() for s in snaps])
                    else:
                        if not snaps:
                            print("(no snapshots)")
                        for s in snaps:
                            lbl = f" [{s.label}]" if s.label else ""
                            print(
                                f"{s.snapshot_id}  branch={s.branch}  "
                                f"at={format_timestamp(s.created_at)}  "
                                f"nodes={s.node_count}{lbl}"
                            )
                    return 0
                if action == "rollback":
                    snap = mem.rollback(args.snapshot_id)
                    if args.json:
                        _print_json(snap.to_dict())
                    else:
                        print(
                            f"Rolled back '{snap.branch}' to snapshot {snap.snapshot_id} "
                            f"(nodes={snap.node_count}, edges={snap.edge_count})"
                        )
                    return 0
                if action == "delete":
                    mem.delete_branch(args.name)
                    if args.json:
                        _print_json({"deleted": args.name})
                    else:
                        print(f"Deleted branch '{args.name}'")
                    return 0

            if args.command == "diff":
                diff = mem.diff(args.branch_a, args.branch_b)
                if args.json:
                    _print_json(diff.to_dict())
                else:
                    s = diff.to_dict()["summary"]
                    print(f"Diff {diff.branch_a} -> {diff.branch_b}: {s}")
                    for n in diff.added_nodes:
                        print(f"  + [{n.layer.value}|{n.node_id}] {n.content}")
                    for n in diff.removed_nodes:
                        print(f"  - [{n.layer.value}|{n.node_id}] {n.content}")
                    for m in diff.modified_nodes:
                        print(f"  ~ [{m.node_id}] changed={','.join(m.changed_fields)}")
                    for c in diff.potential_conflicts:
                        print(f"  ! CONFLICT [{c.kind}] {c.detail}")
                return 0

            if args.command == "merge":
                res = mem.merge(
                    args.source,
                    target=args.target,
                    strategy=args.strategy,
                )
                if args.json:
                    _print_json(res.to_dict())
                else:
                    print(
                        f"Merged '{res.source}' into '{res.target}' "
                        f"(strategy={res.strategy.value}, nodes={res.merged_nodes}, "
                        f"edges={res.merged_edges}, snapshot={res.pre_merge_snapshot_id})"
                    )
                return 0

            if args.command == "gc":
                rep = mem.gc(
                    branch=args.branch,
                    prune_superseded=args.prune_superseded,
                    prune_working=args.prune_working,
                    older_than_days=args.older_than_days,
                    dry_run=args.dry_run,
                    vacuum=args.vacuum,
                )
                if args.json:
                    _print_json(rep.to_dict())
                else:
                    mode = "DRY-RUN " if rep.dry_run else ""
                    print(
                        f"{mode}GC on '{rep.branch}': pruned_nodes={len(rep.pruned_nodes)} "
                        f"pruned_edges={rep.pruned_edges} "
                        f"preserved_ancestors={rep.preserved_causal_ancestors}"
                    )
                return 0

            if args.command == "stats":
                st = mem.stats(branch=args.branch)
                if args.json:
                    _print_json(st.to_dict())
                else:
                    print(
                        f"db={st.db_path} schema=v{st.schema_version} branch={st.current_branch} "
                        f"branches={st.branch_count} snapshots={st.snapshot_count}"
                    )
                    print(
                        f"nodes={st.total_nodes} (active={st.active_nodes}, "
                        f"superseded={st.superseded_nodes}, pinned={st.pinned_nodes}) "
                        f"edges={st.total_edges}"
                    )
                    print(f"by_layer={st.nodes_by_layer} by_edge_type={st.edges_by_type}")
                return 0

    except MergeConflictError as exc:
        if getattr(args, "json", False):
            _print_json(
                {
                    "error": "MergeConflictError",
                    "message": str(exc),
                    "conflicts": [c.to_dict() for c in exc.conflicts],
                }
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    except CycleError as exc:
        if getattr(args, "json", False):
            _print_json(
                {
                    "error": "CycleError",
                    "message": str(exc),
                    "cycle_path": exc.cycle_path,
                }
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    except (EpisodagError, ValueError) as exc:
        if getattr(args, "json", False):
            _print_json({"error": type(exc).__name__, "message": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


def main() -> None:
    raise SystemExit(run_cli())
