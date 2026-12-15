#!/usr/bin/env python3
"""Reproducible memory quality evaluation suite for episodag vs local baselines.

Evaluates 8 metrics under identical strict rendered token budgets:
  1. Recall@K (gold memories recovered inside the compiled token budget)
  2. Precision@K (fraction of returned memories that are gold-relevant)
  3. Temporal Accuracy (historical & current as_of correctness with zero stale/future bleed)
  4. Contradiction Accuracy (active belief selected AND superseded beliefs excluded)
  5. Token Efficiency (gold memories recovered per 1,000 rendered tokens)
  6. Determinism (repeat-run exact match rate)
  7. P95 Latency (milliseconds per query)
  8. Memory Footprint (peak Python heap delta + on-disk SQLite DB size)

Supports:
  - Bundled deterministic dataset: ``--dataset coding`` (default, zero downloads)
  - External public datasets: ``--dataset locomo --data-path <file>`` and
    ``--dataset longmemeval --data-path <file>``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
import tracemalloc
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodag import DefaultTokenizer, Episodag, MemoryNode, TfidfCosineScorer
from episodag.models import parse_timestamp
from episodag.storage import sanitize_fts_query

DEFAULT_DATASET = REPO_ROOT / "benchmarks" / "datasets" / "coding_continuity.json"

_DISTRACTOR_SERVICES = (
    "billing-cron",
    "metrics-shipper",
    "email-dispatcher",
    "avatar-resizer",
    "webhook-relay",
    "docs-builder",
    "lint-runner",
    "asset-cdn",
)
_DISTRACTOR_EVENTS = (
    "completed routine nightly cleanup of expired temporary artifacts",
    "rotated debug log file and compressed historical archive",
    "verified static asset hashes after dependency patch bump",
    "restarted idle worker container after scheduled kernel update",
    "synchronized staging fixture checksums with CI cache",
    "refreshed healthcheck probe dashboard with nominal latencies",
)


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    category: str
    query: str
    max_tokens: int
    as_of: float
    gold_ids: tuple[str, ...]
    forbidden_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvalDataset:
    name: str
    nodes: list[dict[str, Any]]
    queries: list[EvalQuery]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _generate_distractors(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    base_ts = parse_timestamp("2026-01-05T00:00:00Z")
    assert base_ts is not None
    records: list[dict[str, Any]] = []
    for i in range(count):
        svc = _DISTRACTOR_SERVICES[i % len(_DISTRACTOR_SERVICES)]
        ev = _DISTRACTOR_EVENTS[rng.randrange(len(_DISTRACTOR_EVENTS))]
        ts = base_ts + i * 36_000.0  # spread over ~75 days
        records.append(
            {
                "node_id": f"dist_{i:04d}",
                "layer": "episodic",
                "content": f"Routine note #{i} ({svc}): {ev} (batch_ref=b{i % 97}).",
                "confidence": 0.6,
                "pinned": False,
                "valid_from": ts,
                "recorded_at": ts,
                "tags": (svc, "routine"),
            }
        )
    return records


def load_coding_dataset(
    path: Path = DEFAULT_DATASET,
    *,
    distractor_override: int | None = None,
    seed: int = 42,
) -> EvalDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    default_as_of = parse_timestamp(raw["default_as_of"])
    assert default_as_of is not None
    distractor_n = (
        distractor_override if distractor_override is not None else int(raw.get("distractor_count", 0))
    )
    nodes = list(raw["nodes"]) + _generate_distractors(distractor_n, seed=seed)

    queries: list[EvalQuery] = []
    for q in raw["queries"]:
        q_as_of = parse_timestamp(q.get("as_of")) if q.get("as_of") else default_as_of
        assert q_as_of is not None
        queries.append(
            EvalQuery(
                query_id=str(q["id"]),
                category=str(q.get("category", "general")),
                query=str(q["query"]),
                max_tokens=int(q.get("max_tokens", 256)),
                as_of=q_as_of,
                gold_ids=tuple(str(x) for x in q["gold_ids"]),
                forbidden_ids=tuple(str(x) for x in q.get("forbidden_ids", ())),
            )
        )
    return EvalDataset(name=str(raw.get("name", path.stem)), nodes=nodes, queries=queries)


def load_longmemeval_dataset(path: Path, *, max_queries: int = 50) -> EvalDataset:
    """Adapter for standard LongMemEval JSON files (haystack_sessions + answer_session_ids)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("LongMemEval dataset JSON must be a list of instances")
    nodes: list[dict[str, Any]] = []
    queries: list[EvalQuery] = []
    seen_ids: set[str] = set()
    base_ts = 1_767_225_600.0

    for inst_idx, inst in enumerate(raw[:max_queries]):
        q_id = str(inst.get("question_id", f"lme_{inst_idx}"))
        question = str(inst.get("question", "")).strip()
        answer_sessions = {str(s) for s in inst.get("answer_session_ids", ())}
        sessions = inst.get("haystack_sessions", [])
        session_ids = inst.get("haystack_session_ids", [])
        gold_ids: list[str] = []

        for s_idx, turns in enumerate(sessions):
            sid = str(session_ids[s_idx]) if s_idx < len(session_ids) else f"{q_id}_s{s_idx}"
            for t_idx, turn in enumerate(turns):
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                nid = f"lme_{inst_idx}_{sid}_{t_idx}"
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                ts = base_ts + inst_idx * 100_000.0 + s_idx * 3600.0 + t_idx * 30.0
                nodes.append(
                    {
                        "node_id": nid,
                        "layer": "episodic",
                        "content": content,
                        "valid_from": ts,
                        "recorded_at": ts,
                        "tags": (sid,),
                    }
                )
                if sid in answer_sessions or turn.get("has_answer"):
                    gold_ids.append(nid)

        if question and gold_ids:
            queries.append(
                EvalQuery(
                    query_id=q_id,
                    category=str(inst.get("question_type", "longmemeval")),
                    query=question,
                    max_tokens=512,
                    as_of=base_ts + (inst_idx + 1) * 100_000.0,
                    gold_ids=tuple(gold_ids[:8]),
                    forbidden_ids=(),
                )
            )
    return EvalDataset(name=f"longmemeval:{path.name}", nodes=nodes, queries=queries)


def load_locomo_dataset(path: Path, *, max_queries: int = 50) -> EvalDataset:
    """Adapter for standard LoCoMo JSON files (conversation sessions + qa evidence dia_id)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("LoCoMo dataset JSON must be a list of conversations")
    nodes: list[dict[str, Any]] = []
    queries: list[EvalQuery] = []
    seen_ids: set[str] = set()
    base_ts = 1_767_225_600.0

    for conv_idx, item in enumerate(raw):
        conv = item.get("conversation", {})
        dia_to_nid: dict[str, str] = {}
        turn_counter = 0
        for key in sorted(conv.keys()):
            if not key.startswith("session_") or key.endswith("_date_time"):
                continue
            turns = conv[key]
            if not isinstance(turns, list):
                continue
            for turn in turns:
                text = str(turn.get("text", "")).strip()
                if not text:
                    continue
                dia_id = str(turn.get("dia_id", f"{key}_{turn_counter}"))
                speaker = str(turn.get("speaker", "speaker"))
                nid = f"loc_{conv_idx}_{dia_id}"
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                dia_to_nid[dia_id] = nid
                ts = base_ts + conv_idx * 1_000_000.0 + turn_counter * 60.0
                turn_counter += 1
                nodes.append(
                    {
                        "node_id": nid,
                        "layer": "episodic",
                        "content": f"{speaker}: {text}",
                        "valid_from": ts,
                        "recorded_at": ts,
                        "tags": (key,),
                    }
                )

        for qa_idx, qa in enumerate(item.get("qa", [])):
            if len(queries) >= max_queries:
                break
            question = str(qa.get("question", "")).strip()
            ev_ids = [
                dia_to_nid[str(e)]
                for e in qa.get("evidence", [])
                if str(e) in dia_to_nid
            ]
            if question and ev_ids:
                queries.append(
                    EvalQuery(
                        query_id=f"loc_{conv_idx}_qa_{qa_idx}",
                        category=str(qa.get("category", "locomo")),
                        query=question,
                        max_tokens=512,
                        as_of=base_ts + (conv_idx + 1) * 1_000_000.0,
                        gold_ids=tuple(dict.fromkeys(ev_ids)),
                        forbidden_ids=(),
                    )
                )
    return EvalDataset(name=f"locomo:{path.name}", nodes=nodes, queries=queries)


def _pack_baseline_lines(
    ordered_nodes: list[MemoryNode],
    *,
    max_tokens: int,
    tokenizer: DefaultTokenizer,
) -> tuple[list[str], str, int]:
    """Pack baseline nodes strictly within ``max_tokens`` rendered tokens."""
    kept_ids: list[str] = []
    current_text = ""
    for node in ordered_nodes:
        line = f"[{node.layer.value}|{node.node_id}] {node.content}"
        trial = f"{current_text}\n{line}" if current_text else line
        if tokenizer.count_tokens(trial) <= max_tokens:
            current_text = trial
            kept_ids.append(node.node_id)
    tokens = tokenizer.count_tokens(current_text) if current_text else 0
    return (kept_ids, current_text, tokens)


def _run_method(
    method_name: str,
    mem: Episodag,
    all_nodes_desc: list[MemoryNode],
    queries: list[EvalQuery],
    tokenizer: DefaultTokenizer,
) -> dict[str, Any]:
    tfidf = TfidfCosineScorer()

    def _execute_one(eq: EvalQuery) -> tuple[list[str], str, int]:
        if method_name == "concat_recent":
            return _pack_baseline_lines(all_nodes_desc, max_tokens=eq.max_tokens, tokenizer=tokenizer)

        if method_name == "sqlite_fts5":
            fts_expr = sanitize_fts_query(eq.query)
            if not fts_expr:
                return _pack_baseline_lines(all_nodes_desc[:32], max_tokens=eq.max_tokens, tokenizer=tokenizer)
            hits = mem.storage.fts_search(eq.query, branch="main", limit=128)
            return _pack_baseline_lines([n for n, _ in hits], max_tokens=eq.max_tokens, tokenizer=tokenizer)

        if method_name == "flat_vector":
            scores = tfidf.score_batch(eq.query, all_nodes_desc)
            ranked = sorted(all_nodes_desc, key=lambda n: (-scores.get(n.node_id, 0.0), n.node_id))
            return _pack_baseline_lines(ranked, max_tokens=eq.max_tokens, tokenizer=tokenizer)

        if method_name == "episodag_greedy":
            b = mem.compile(
                eq.query,
                max_tokens=eq.max_tokens,
                as_of=eq.as_of,
                packing="greedy",
                budget_mode="exact",
            )
            return ([it.node.node_id for it in b.items], b.text, b.rendered_tokens)

        if method_name == "episodag_knapsack":
            b = mem.compile(
                eq.query,
                max_tokens=eq.max_tokens,
                as_of=eq.as_of,
                packing="knapsack",
                budget_mode="exact",
            )
            return ([it.node.node_id for it in b.items], b.text, b.rendered_tokens)

        raise ValueError(f"Unknown method: {method_name}")

    recalls: list[float] = []
    precisions: list[float] = []
    temporal_scores: list[float] = []
    contradiction_scores: list[float] = []
    multilingual_recalls: list[float] = []
    causal_recalls: list[float] = []
    total_gold_hits = 0
    total_rendered_tokens = 0
    determinism_ok = 0
    budget_ok = 0
    latencies_ms: list[float] = []

    for eq in queries:
        t0 = time.perf_counter()
        selected_ids, rendered_text, reported_tokens = _execute_one(eq)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Determinism check (repeat run must match identically).
        selected_ids_2, rendered_text_2, _ = _execute_one(eq)
        if selected_ids == selected_ids_2 and rendered_text == rendered_text_2:
            determinism_ok += 1

        # Independent strict rendered-text budget check.
        actual_tokens = tokenizer.count_tokens(rendered_text) if rendered_text else 0
        if actual_tokens <= eq.max_tokens and reported_tokens <= eq.max_tokens:
            budget_ok += 1

        sel_set = set(selected_ids)
        gold_set = set(eq.gold_ids)
        forbid_set = set(eq.forbidden_ids)

        hits = len(sel_set & gold_set)
        rec = hits / len(gold_set) if gold_set else 1.0
        prec = hits / len(sel_set) if sel_set else 0.0
        recalls.append(rec)
        precisions.append(prec)

        total_gold_hits += hits
        total_rendered_tokens += actual_tokens

        no_forbidden = sel_set.isdisjoint(forbid_set)
        if eq.category == "temporal":
            temporal_scores.append(1.0 if (gold_set.issubset(sel_set) and no_forbidden) else 0.0)
        if eq.forbidden_ids and eq.category in ("contradiction", "causal", "multilingual", "budget"):
            contradiction_scores.append(1.0 if (gold_set.issubset(sel_set) and no_forbidden) else 0.0)
        if eq.category == "multilingual":
            multilingual_recalls.append(rec)
        if eq.category == "causal":
            causal_recalls.append(rec)

    sorted_lat = sorted(latencies_ms)
    token_efficiency = (
        (total_gold_hits / (total_rendered_tokens / 1000.0))
        if total_rendered_tokens > 0
        else 0.0
    )

    return {
        "method": method_name,
        "recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "precision_at_k": round(statistics.mean(precisions), 4) if precisions else 0.0,
        "temporal_accuracy": (
            round(statistics.mean(temporal_scores), 4) if temporal_scores else None
        ),
        "contradiction_accuracy": (
            round(statistics.mean(contradiction_scores), 4) if contradiction_scores else None
        ),
        "causal_recall": (
            round(statistics.mean(causal_recalls), 4) if causal_recalls else None
        ),
        "multilingual_recall": (
            round(statistics.mean(multilingual_recalls), 4) if multilingual_recalls else None
        ),
        "token_efficiency_per_1k": round(token_efficiency, 2),
        "avg_rendered_tokens": round(total_rendered_tokens / max(1, len(queries)), 1),
        "determinism": f"{determinism_ok}/{len(queries)}",
        "budget_compliance": f"{budget_ok}/{len(queries)}",
        "p50_latency_ms": round(_percentile(sorted_lat, 50), 2),
        "p95_latency_ms": round(_percentile(sorted_lat, 95), 2),
    }


def run_evaluation(
    dataset: EvalDataset,
    *,
    methods: tuple[str, ...] = (
        "concat_recent",
        "sqlite_fts5",
        "flat_vector",
        "episodag_greedy",
        "episodag_knapsack",
    ),
) -> dict[str, Any]:
    tokenizer = DefaultTokenizer()
    tracemalloc.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "eval_memory.db"
            with Episodag(db_path, tokenizer=tokenizer) as mem:
                t_ing = time.perf_counter()
                for rec in dataset.nodes:
                    mem.ingest(
                        str(rec["content"]),
                        layer=rec.get("layer", "episodic"),
                        subject=str(rec.get("subject", "")),
                        predicate=str(rec.get("predicate", "")),
                        value=str(rec.get("value", "")),
                        confidence=float(rec.get("confidence", 1.0)),
                        pinned=bool(rec.get("pinned", False)),
                        valid_from=rec.get("valid_from"),
                        recorded_at=rec.get("recorded_at"),
                        tags=tuple(rec.get("tags", ())),
                        node_id=rec.get("node_id"),
                        caused_by=tuple(rec.get("caused_by", ())),
                        derived_from=tuple(rec.get("derived_from", ())),
                        supports=tuple(rec.get("supports", ())),
                        auto_supersede=True,
                    )
                ingest_ms = (time.perf_counter() - t_ing) * 1000.0
                all_nodes_desc = mem.list_nodes(include_superseded=True)

                results = [
                    _run_method(m, mem, all_nodes_desc, dataset.queries, tokenizer)
                    for m in methods
                ]
                db_size_kb = round(os.path.getsize(db_path) / 1024.0, 1)
                _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "dataset": dataset.name,
        "total_nodes": len(dataset.nodes),
        "total_queries": len(dataset.queries),
        "ingest_ms": round(ingest_ms, 2),
        "db_size_kb": db_size_kb,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "results": results,
    }


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:5.1f}%"


def _format_table(report: dict[str, Any]) -> str:
    lines = [
        f"episodag Memory Quality Evaluation — dataset={report['dataset']}",
        f"nodes={report['total_nodes']} | queries={report['total_queries']} | "
        f"ingest={report['ingest_ms']:.1f}ms | db={report['db_size_kb']:.1f}KB | "
        f"peak_heap={report['peak_memory_mb']:.2f}MB",
        "-" * 118,
        (
            f"{'Method':<19} {'Recall@K':>8} {'Prec@K':>8} {'Temporal':>9} "
            f"{'Contra':>8} {'Causal':>8} {'CJK':>7} {'Gold/1kT':>9} "
            f"{'Determ':>8} {'Budget':>8} {'P95(ms)':>8}"
        ),
        "-" * 118,
    ]
    for r in report["results"]:
        lines.append(
            f"{r['method']:<19} "
            f"{_fmt_pct(r['recall_at_k']):>8} "
            f"{_fmt_pct(r['precision_at_k']):>8} "
            f"{_fmt_pct(r['temporal_accuracy']):>9} "
            f"{_fmt_pct(r['contradiction_accuracy']):>8} "
            f"{_fmt_pct(r['causal_recall']):>8} "
            f"{_fmt_pct(r['multilingual_recall']):>7} "
            f"{r['token_efficiency_per_1k']:>9.2f} "
            f"{r['determinism']:>8} "
            f"{r['budget_compliance']:>8} "
            f"{r['p95_latency_ms']:>8.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible memory quality evaluation suite.")
    parser.add_argument(
        "--dataset",
        choices=["coding", "locomo", "longmemeval"],
        default="coding",
        help="Evaluation dataset to run (default: coding).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to dataset JSON file (required for locomo / longmemeval).",
    )
    parser.add_argument(
        "--distractors",
        type=int,
        default=None,
        help="Override distractor node count for the bundled coding dataset.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=50,
        help="Maximum queries to evaluate for external datasets (default: 50).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    if args.dataset == "coding":
        ds_path = args.data_path or DEFAULT_DATASET
        dataset = load_coding_dataset(
            ds_path, distractor_override=args.distractors, seed=args.seed
        )
    elif args.dataset == "longmemeval":
        if args.data_path is None:
            parser.error("--data-path is required for --dataset longmemeval")
        dataset = load_longmemeval_dataset(args.data_path, max_queries=args.max_queries)
    else:
        if args.data_path is None:
            parser.error("--data-path is required for --dataset locomo")
        dataset = load_locomo_dataset(args.data_path, max_queries=args.max_queries)

    report = run_evaluation(dataset)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))


if __name__ == "__main__":
    main()
