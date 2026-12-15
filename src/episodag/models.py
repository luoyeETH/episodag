"""Core data models, protocols, and exceptions for episodag."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from episodag.tokenizers import (
    BudgetMode,
    CallableTokenizer,
    DefaultTokenizer,
    TiktokenTokenizer,
    Tokenizer,
    TokenizerMode,
    resolve_tokenizer_info,
)


class MemoryLayer(str, Enum):
    """Memory layers representing distinct retention and temporal semantics."""

    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class EdgeType(str, Enum):
    """Typed causal and epistemic edges connecting memory nodes."""

    CAUSED_BY = "caused_by"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    DERIVED_FROM = "derived_from"


DAG_EDGE_TYPES: frozenset[EdgeType] = frozenset(
    {
        EdgeType.CAUSED_BY,
        EdgeType.SUPERSEDES,
        EdgeType.DERIVED_FROM,
    }
)


class EvictionReason(str, Enum):
    """Deterministic explanation codes for why a candidate node was not included."""

    BUDGET_EXCEEDED = "budget_exceeded"
    SUPERSEDED = "superseded"
    LOW_SCORE = "low_score"
    BRANCH_EXCLUDED = "branch_excluded"
    NOT_YET_VALID = "not_yet_valid"
    LAYER_EXCLUDED = "layer_excluded"


class MergeStrategy(str, Enum):
    """Conflict-resolution strategies when merging memory branches."""

    FAIL_ON_CONFLICT = "fail_on_conflict"
    OURS = "ours"
    THEIRS = "theirs"
    LATEST_TIMESTAMP = "latest_timestamp"


class EpisodagError(Exception):
    """Base exception for all episodag errors."""


class CycleError(EpisodagError):
    """Raised when adding a causal edge would introduce a cycle in the DAG."""

    def __init__(self, source_id: str, target_id: str, cycle_path: Sequence[str]) -> None:
        self.source_id = source_id
        self.target_id = target_id
        self.cycle_path = list(cycle_path)
        chain = " -> ".join(self.cycle_path)
        super().__init__(
            f"Causal edge {source_id} -> {target_id} would introduce a cycle: {chain}"
        )


class NodeNotFoundError(EpisodagError):
    """Raised when a referenced node does not exist on the target branch."""


class BranchError(EpisodagError):
    """Raised for invalid branch or snapshot operations."""


class MergeConflictError(EpisodagError):
    """Raised when merging branches encounters unresolved conflicts."""

    def __init__(self, conflicts: Sequence[MergeConflict]) -> None:
        self.conflicts = list(conflicts)
        summary = "; ".join(c.detail for c in self.conflicts[:3])
        if len(self.conflicts) > 3:
            summary += f" (+{len(self.conflicts) - 3} more)"
        super().__init__(f"Merge conflict ({len(self.conflicts)}): {summary}")


class SchemaMigrationError(EpisodagError):
    """Raised when SQLite schema migration fails or encounters an unknown version."""


@runtime_checkable
class Embedder(Protocol):
    """Optional pluggable embedding provider for hybrid semantic scoring."""

    def embed(self, text: str) -> Sequence[float]:
        """Return a fixed-length numeric embedding vector for ``text``."""
        ...


def now_utc() -> float:
    """Return current UTC timestamp in seconds with microsecond precision."""
    return round(datetime.now(timezone.utc).timestamp(), 6)


def parse_timestamp(value: float | int | str | datetime | None) -> float | None:
    """Parse a float, int, datetime, or ISO-8601 string into a UTC epoch float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return round(dt.astimezone(timezone.utc).timestamp(), 6)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            return round(float(raw), 6)
        except ValueError:
            pass
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp format: {value!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round(dt.astimezone(timezone.utc).timestamp(), 6)
    raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")


def format_timestamp(ts: float | None) -> str | None:
    """Format a UTC epoch float as canonical ISO-8601 UTC string."""
    if ts is None:
        return None
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    if dt.microsecond == 0:
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f").rstrip("0") + "Z"


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible value into canonical sorted compact JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_content_hash(
    layer: MemoryLayer | str,
    content: str,
    subject: str = "",
    predicate: str = "",
    value: str = "",
) -> str:
    """Compute a deterministic SHA-256 content hash for a memory node."""
    layer_val = layer.value if isinstance(layer, MemoryLayer) else str(layer)
    payload = canonical_json(
        {
            "layer": layer_val,
            "content": content.strip(),
            "subject": subject.strip().lower(),
            "predicate": predicate.strip().lower(),
            "value": value.strip(),
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_node_id(
    layer: MemoryLayer | str,
    content: str,
    subject: str = "",
    predicate: str = "",
    value: str = "",
    valid_from: float = 0.0,
    recorded_at: float = 0.0,
    salt: str = "",
) -> str:
    """Compute a deterministic human-prefixed node identifier."""
    layer_val = layer.value if isinstance(layer, MemoryLayer) else str(layer)
    prefix = {
        "working": "wrk",
        "episodic": "epi",
        "semantic": "sem",
    }.get(layer_val, "mem")
    payload = canonical_json(
        {
            "layer": layer_val,
            "content": content.strip(),
            "subject": subject.strip().lower(),
            "predicate": predicate.strip().lower(),
            "value": value.strip(),
            "valid_from": round(valid_from, 6),
            "recorded_at": round(recorded_at, 6),
            "salt": salt,
        }
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def compute_edge_id(source_id: str, target_id: str, edge_type: EdgeType | str) -> str:
    """Compute a deterministic identifier for a directed typed edge."""
    et = edge_type.value if isinstance(edge_type, EdgeType) else str(edge_type)
    payload = f"{source_id}|{et}|{target_id}".encode("utf-8")
    return f"edg_{hashlib.sha256(payload).hexdigest()[:16]}"


@dataclass(frozen=True)
class MemoryNode:
    """A single memory record across working, episodic, or bi-temporal semantic layers."""

    node_id: str
    layer: MemoryLayer
    content: str
    branch: str = "main"
    subject: str = ""
    predicate: str = ""
    value: str = ""
    confidence: float = 1.0
    pinned: bool = False
    token_count: int = 1
    valid_from: float = 0.0
    valid_to: float | None = None
    recorded_at: float = 0.0
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    superseded_by: str | None = None

    def is_valid_at(self, as_of: float) -> bool:
        """Return True if this node is active and valid at bi-temporal instant ``as_of``."""
        if self.valid_from > as_of:
            return False
        if self.valid_to is not None and self.valid_to <= as_of:
            return False
        return True

    def is_superseded_at(self, as_of: float) -> bool:
        """Return True if this node was superseded or ended at or before ``as_of``."""
        return self.valid_to is not None and self.valid_to <= as_of

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "layer": self.layer.value,
            "content": self.content,
            "branch": self.branch,
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "confidence": self.confidence,
            "pinned": self.pinned,
            "token_count": self.token_count,
            "valid_from": self.valid_from,
            "valid_from_iso": format_timestamp(self.valid_from),
            "valid_to": self.valid_to,
            "valid_to_iso": format_timestamp(self.valid_to),
            "recorded_at": self.recorded_at,
            "recorded_at_iso": format_timestamp(self.recorded_at),
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
            "content_hash": self.content_hash,
            "superseded_by": self.superseded_by,
        }


@dataclass(frozen=True)
class CausalEdge:
    """Directed typed edge between two memory nodes on a branch."""

    edge_id: str
    source_id: str
    target_id: str
    edge_type: EdgeType
    branch: str = "main"
    weight: float = 1.0
    recorded_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "branch": self.branch,
            "weight": self.weight,
            "recorded_at": self.recorded_at,
            "recorded_at_iso": format_timestamp(self.recorded_at),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ScoreBreakdown:
    """Multiplicative score decomposition for full retrieval auditability."""

    bm25_score: float
    tfidf_score: float
    vector_score: float
    text_relevance: float
    causal_proximity: float
    temporal_decay: float
    confidence_factor: float
    pin_boost: float
    final_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "bm25_score": self.bm25_score,
            "tfidf_score": self.tfidf_score,
            "vector_score": self.vector_score,
            "text_relevance": self.text_relevance,
            "causal_proximity": self.causal_proximity,
            "temporal_decay": self.temporal_decay,
            "confidence_factor": self.confidence_factor,
            "pin_boost": self.pin_boost,
            "final_score": self.final_score,
        }


@dataclass(frozen=True)
class CompiledItem:
    """A memory node selected into a compiled context bundle."""

    node: MemoryNode
    token_cost: int
    score: ScoreBreakdown
    reason: str
    causal_anchor_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node.node_id,
            "layer": self.node.layer.value,
            "content": self.node.content,
            "token_cost": self.token_cost,
            "reason": self.reason,
            "causal_anchor_id": self.causal_anchor_id,
            "pinned": self.node.pinned,
            "score": self.score.to_dict(),
        }


@dataclass(frozen=True)
class EvictedItem:
    """A candidate memory node excluded from a compiled context bundle."""

    node_id: str
    layer: MemoryLayer
    token_cost: int
    score: float
    reason: EvictionReason
    detail: str = ""
    branch: str = "main"
    content: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "layer": self.layer.value,
            "branch": self.branch,
            "content": self.content,
            "token_cost": self.token_cost,
            "score": self.score,
            "reason": self.reason.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ProvenanceReceipt:
    """Exact inclusion/eviction audit record for a compiled context bundle."""

    query: str
    branch: str
    as_of: float
    max_tokens: int
    used_tokens: int
    total_candidates: int
    packing: str
    included: tuple[CompiledItem, ...]
    evicted: tuple[EvictedItem, ...]
    causal_edges: tuple[CausalEdge, ...]
    determinism_hash: str
    compile_ms: float
    rendered_tokens: int = 0
    content_tokens: int = 0
    budget_mode: BudgetMode = "exact"
    tokenizer_name: str = "default-estimated"
    tokenizer_mode: TokenizerMode = "estimated"
    omitted_edges: int = 0
    trimmed_items: int = 0

    def evicted_by_reason(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.evicted:
            key = item.reason.value
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "branch": self.branch,
            "as_of": self.as_of,
            "as_of_iso": format_timestamp(self.as_of),
            "max_tokens": self.max_tokens,
            "used_tokens": self.used_tokens,
            "rendered_tokens": self.rendered_tokens,
            "content_tokens": self.content_tokens,
            "remaining_tokens": max(0, self.max_tokens - self.used_tokens),
            "budget_mode": self.budget_mode,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_mode": self.tokenizer_mode,
            "total_candidates": self.total_candidates,
            "packing": self.packing,
            "included_count": len(self.included),
            "evicted_count": len(self.evicted),
            "omitted_edges": self.omitted_edges,
            "trimmed_items": self.trimmed_items,
            "evicted_by_reason": self.evicted_by_reason(),
            "included": [item.to_dict() for item in self.included],
            "evicted": [item.to_dict() for item in self.evicted],
            "causal_edges": [edge.to_dict() for edge in self.causal_edges],
            "determinism_hash": self.determinism_hash,
            "compile_ms": round(self.compile_ms, 3),
        }


@dataclass(frozen=True)
class ContextBundle:
    """Deterministic prompt-ready context bundle paired with its provenance receipt."""

    text: str
    items: tuple[CompiledItem, ...]
    edges: tuple[CausalEdge, ...]
    receipt: ProvenanceReceipt
    max_tokens: int
    used_tokens: int
    rendered_tokens: int = 0
    content_tokens: int = 0
    budget_mode: BudgetMode = "exact"
    tokenizer_name: str = "default-estimated"
    tokenizer_mode: TokenizerMode = "estimated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "max_tokens": self.max_tokens,
            "used_tokens": self.used_tokens,
            "rendered_tokens": self.rendered_tokens,
            "content_tokens": self.content_tokens,
            "budget_mode": self.budget_mode,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_mode": self.tokenizer_mode,
            "items": [item.to_dict() for item in self.items],
            "edges": [edge.to_dict() for edge in self.edges],
            "receipt": self.receipt.to_dict(),
        }


@dataclass(frozen=True)
class QueryExplainSelected:
    """Human-readable explanation entry for a memory selected by a query."""

    node_id: str
    memory: str
    layer: MemoryLayer
    score: float
    token_cost: int
    reason: str
    causal_anchor_id: str | None = None
    score_breakdown: ScoreBreakdown | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "node_id": self.node_id,
            "memory": self.memory,
            "layer": self.layer.value,
            "score": round(self.score, 4),
            "token_cost": self.token_cost,
            "reason": self.reason,
        }
        if self.causal_anchor_id is not None:
            data["causal_anchor_id"] = self.causal_anchor_id
        if self.score_breakdown is not None:
            data["score_breakdown"] = self.score_breakdown.to_dict()
        return data


@dataclass(frozen=True)
class QueryExplainExcluded:
    """Human-readable explanation entry for a candidate memory excluded from a query."""

    node_id: str
    memory: str
    layer: MemoryLayer
    branch: str
    score: float
    token_cost: int
    reason: EvictionReason
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "memory": self.memory,
            "layer": self.layer.value,
            "branch": self.branch,
            "score": round(self.score, 4),
            "token_cost": self.token_cost,
            "reason": self.reason.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class QueryExplanation:
    """Developer-facing explanation of why memories were selected or excluded for a query."""

    query: str
    branch: str
    as_of: float
    budget: int
    used_tokens: int
    rendered_tokens: int
    content_tokens: int
    budget_mode: BudgetMode
    tokenizer_name: str
    tokenizer_mode: TokenizerMode
    determinism_hash: str
    selected: tuple[QueryExplainSelected, ...]
    excluded: tuple[QueryExplainExcluded, ...]
    causal_edges: tuple[CausalEdge, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "branch": self.branch,
            "as_of": self.as_of,
            "as_of_iso": format_timestamp(self.as_of),
            "budget": self.budget,
            "used_tokens": self.used_tokens,
            "rendered_tokens": self.rendered_tokens,
            "content_tokens": self.content_tokens,
            "budget_mode": self.budget_mode,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_mode": self.tokenizer_mode,
            "determinism_hash": self.determinism_hash,
            "selected_count": len(self.selected),
            "excluded_count": len(self.excluded),
            "selected": [item.to_dict() for item in self.selected],
            "excluded": [item.to_dict() for item in self.excluded],
            "causal_edges": [edge.to_dict() for edge in self.causal_edges],
        }

    def format_text(self) -> str:
        """Render a clean, human-scannable YAML-style retrieval explanation."""
        lines = [
            f"query: {self.query}",
            f"branch: {self.branch}",
            f"budget: {self.budget}",
            f"used_tokens: {self.used_tokens} (rendered={self.rendered_tokens}, content={self.content_tokens}, mode={self.budget_mode}, tokenizer={self.tokenizer_name}/{self.tokenizer_mode})",
            "",
            "selected:",
        ]
        if not self.selected:
            lines.append("  []")
        else:
            for item in self.selected:
                lines.append(f"  - memory: {item.memory}")
                lines.append(f"    node_id: {item.node_id}")
                lines.append(f"    score: {item.score:.4f}")
                lines.append(f"    tokens: {item.token_cost}")
                lines.append(f"    reason: {item.reason}")
                if item.causal_anchor_id:
                    lines.append(f"    causal_anchor: {item.causal_anchor_id}")
        lines.append("")
        lines.append("excluded:")
        if not self.excluded:
            lines.append("  []")
        else:
            for ex in self.excluded:
                label = ex.memory if ex.memory else ex.node_id
                lines.append(f"  - memory: {label}")
                lines.append(f"    node_id: {ex.node_id}")
                lines.append(f"    reason: {ex.reason.value}")
                if ex.detail:
                    lines.append(f"    detail: {ex.detail}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Explanation:
    """Causal lineage and epistemic evidence summary for a memory node."""

    target: MemoryNode
    causal_chain: tuple[MemoryNode, ...]
    causal_edges: tuple[CausalEdge, ...]
    supporting: tuple[MemoryNode, ...]
    contradicting: tuple[MemoryNode, ...]
    supersedes: tuple[MemoryNode, ...]
    superseded_by: MemoryNode | None
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict(),
            "causal_chain": [n.to_dict() for n in self.causal_chain],
            "causal_edges": [e.to_dict() for e in self.causal_edges],
            "supporting": [n.to_dict() for n in self.supporting],
            "contradicting": [n.to_dict() for n in self.contradicting],
            "supersedes": [n.to_dict() for n in self.supersedes],
            "superseded_by": self.superseded_by.to_dict() if self.superseded_by else None,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class BranchInfo:
    """Metadata for a memory branch."""

    name: str
    parent_branch: str | None
    forked_at: float
    description: str = ""
    node_count: int = 0
    edge_count: int = 0
    is_current: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parent_branch": self.parent_branch,
            "forked_at": self.forked_at,
            "forked_at_iso": format_timestamp(self.forked_at),
            "description": self.description,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "is_current": self.is_current,
        }


@dataclass(frozen=True)
class SnapshotInfo:
    """Immutable branch snapshot identifier for safe rollback."""

    snapshot_id: str
    branch: str
    created_at: float
    label: str
    node_count: int
    edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "branch": self.branch,
            "created_at": self.created_at,
            "created_at_iso": format_timestamp(self.created_at),
            "label": self.label,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
        }


@dataclass(frozen=True)
class NodeModification:
    """Differences on the same node_id across two branches."""

    node_id: str
    changed_fields: tuple[str, ...]
    in_branch_a: MemoryNode
    in_branch_b: MemoryNode

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "changed_fields": list(self.changed_fields),
            "in_branch_a": self.in_branch_a.to_dict(),
            "in_branch_b": self.in_branch_b.to_dict(),
        }


@dataclass(frozen=True)
class MergeConflict:
    """Detected contradiction or divergent mutation between two memory branches."""

    kind: str  # "semantic_contradiction" | "node_divergence" | "causal_cycle"
    subject: str
    predicate: str
    source_node_id: str
    target_node_id: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "source_node_id": self.source_node_id,
            "target_node_id": self.target_node_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BranchDiff:
    """Structured diff comparing branch_a (base) against branch_b (candidate)."""

    branch_a: str
    branch_b: str
    added_nodes: tuple[MemoryNode, ...]
    removed_nodes: tuple[MemoryNode, ...]
    modified_nodes: tuple[NodeModification, ...]
    added_edges: tuple[CausalEdge, ...]
    removed_edges: tuple[CausalEdge, ...]
    potential_conflicts: tuple[MergeConflict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_a": self.branch_a,
            "branch_b": self.branch_b,
            "added_nodes": [n.to_dict() for n in self.added_nodes],
            "removed_nodes": [n.to_dict() for n in self.removed_nodes],
            "modified_nodes": [m.to_dict() for m in self.modified_nodes],
            "added_edges": [e.to_dict() for e in self.added_edges],
            "removed_edges": [e.to_dict() for e in self.removed_edges],
            "potential_conflicts": [c.to_dict() for c in self.potential_conflicts],
            "summary": {
                "added_nodes": len(self.added_nodes),
                "removed_nodes": len(self.removed_nodes),
                "modified_nodes": len(self.modified_nodes),
                "added_edges": len(self.added_edges),
                "removed_edges": len(self.removed_edges),
                "potential_conflicts": len(self.potential_conflicts),
            },
        }


@dataclass(frozen=True)
class MergeResult:
    """Outcome of merging a source branch into a target branch."""

    source: str
    target: str
    strategy: MergeStrategy
    pre_merge_snapshot_id: str
    merged_nodes: int
    merged_edges: int
    superseded_nodes: tuple[str, ...]
    resolved_conflicts: tuple[MergeConflict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "strategy": self.strategy.value,
            "pre_merge_snapshot_id": self.pre_merge_snapshot_id,
            "merged_nodes": self.merged_nodes,
            "merged_edges": self.merged_edges,
            "superseded_nodes": list(self.superseded_nodes),
            "resolved_conflicts": [c.to_dict() for c in self.resolved_conflicts],
        }


@dataclass(frozen=True)
class GCReport:
    """Report from memory garbage collection."""

    branch: str
    dry_run: bool
    pruned_nodes: tuple[str, ...]
    pruned_edges: int
    preserved_causal_ancestors: int
    vacuumed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "dry_run": self.dry_run,
            "pruned_node_count": len(self.pruned_nodes),
            "pruned_nodes": list(self.pruned_nodes),
            "pruned_edges": self.pruned_edges,
            "preserved_causal_ancestors": self.preserved_causal_ancestors,
            "vacuumed": self.vacuumed,
        }


@dataclass(frozen=True)
class StoreStats:
    """Aggregate telemetry for an episodag SQLite store."""

    db_path: str
    schema_version: int
    current_branch: str
    branch_count: int
    snapshot_count: int
    total_nodes: int
    active_nodes: int
    superseded_nodes: int
    pinned_nodes: int
    total_edges: int
    nodes_by_layer: dict[str, int]
    edges_by_type: dict[str, int]
    db_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "schema_version": self.schema_version,
            "current_branch": self.current_branch,
            "branch_count": self.branch_count,
            "snapshot_count": self.snapshot_count,
            "total_nodes": self.total_nodes,
            "active_nodes": self.active_nodes,
            "superseded_nodes": self.superseded_nodes,
            "pinned_nodes": self.pinned_nodes,
            "total_edges": self.total_edges,
            "nodes_by_layer": dict(self.nodes_by_layer),
            "edges_by_type": dict(self.edges_by_type),
            "db_size_bytes": self.db_size_bytes,
        }
