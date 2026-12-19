"""Core data models, protocols, and exceptions for episodag."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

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


class MemoryScope(str, Enum):
    """First-class 4-level scope hierarchy: session > project > workspace > global."""

    GLOBAL = "global"
    WORKSPACE = "workspace"
    PROJECT = "project"
    SESSION = "session"


SCOPE_PRECEDENCE: dict[MemoryScope, int] = {
    MemoryScope.GLOBAL: 0,
    MemoryScope.WORKSPACE: 1,
    MemoryScope.PROJECT: 2,
    MemoryScope.SESSION: 3,
}


class MemorySource(str, Enum):
    """Trust provenance tier preventing untrusted writes from silently superseding explicit user rules."""

    EXPLICIT_USER_STATEMENT = "explicit_user_statement"
    AGENT_INFERRED = "agent_inferred"
    EXTERNAL_DOCUMENT = "external_document"


SOURCE_TRUST_RANK: dict[MemorySource, int] = {
    MemorySource.EXTERNAL_DOCUMENT: 0,
    MemorySource.AGENT_INFERRED: 1,
    MemorySource.EXPLICIT_USER_STATEMENT: 2,
}


class MemoryType(str, Enum):
    """Semantic classification of a stored memory record."""

    PREFERENCE = "preference"
    DECISION = "decision"
    FACT = "fact"
    EPISODE = "episode"
    FAILURE = "failure"
    TASK = "task"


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
    SCOPE_EXCLUDED = "scope_excluded"
    SCOPE_OVERRIDDEN = "scope_overridden"
    TRUST_BLOCKED = "trust_blocked"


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


def compute_checkpoint_id(
    *,
    branch: str,
    project: str,
    goal: str,
    created_at: float,
    agent: str = "",
    summary: str = "",
    salt: str = "",
) -> str:
    """Compute a deterministic identifier for a working-state checkpoint."""
    payload = canonical_json(
        {
            "branch": branch.strip(),
            "project": project.strip().lower(),
            "goal": goal.strip(),
            "agent": agent.strip().lower(),
            "summary": summary.strip(),
            "created_at": round(created_at, 6),
            "salt": salt,
        }
    )
    return f"chk_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


HandoffFormat = Literal["yaml", "markdown"]
ForgetMode = Literal["soft", "hard"]
HistoryStatus = Literal["active", "superseded", "forgotten", "not_yet_valid", "expired"]


def _yaml_quote(value: str) -> str:
    """Serialize any string as a valid YAML 1.2 double-quoted scalar without third-party deps."""
    return json.dumps(value, ensure_ascii=False)


def parse_memory_scope(value: MemoryScope | str | None) -> MemoryScope:
    """Normalize a scope string or enum into ``MemoryScope`` (defaults to ``GLOBAL``)."""
    if value is None:
        return MemoryScope.GLOBAL
    if isinstance(value, MemoryScope):
        return value
    raw = str(value).strip().lower()
    if not raw:
        return MemoryScope.GLOBAL
    try:
        return MemoryScope(raw)
    except ValueError as exc:
        allowed = ", ".join(s.value for s in MemoryScope)
        raise ValueError(f"Unsupported scope {value!r}; expected one of: {allowed}") from exc


def parse_memory_source(value: MemorySource | str | None) -> MemorySource:
    """Normalize a source string or enum into ``MemorySource`` (defaults to explicit user statement)."""
    if value is None:
        return MemorySource.EXPLICIT_USER_STATEMENT
    if isinstance(value, MemorySource):
        return value
    raw = str(value).strip().lower().replace("-", "_")
    if not raw:
        return MemorySource.EXPLICIT_USER_STATEMENT
    aliases = {
        "user": MemorySource.EXPLICIT_USER_STATEMENT,
        "explicit": MemorySource.EXPLICIT_USER_STATEMENT,
        "explicit_user": MemorySource.EXPLICIT_USER_STATEMENT,
        "inferred": MemorySource.AGENT_INFERRED,
        "agent": MemorySource.AGENT_INFERRED,
        "external": MemorySource.EXTERNAL_DOCUMENT,
        "doc": MemorySource.EXTERNAL_DOCUMENT,
        "document": MemorySource.EXTERNAL_DOCUMENT,
    }
    if raw in aliases:
        return aliases[raw]
    try:
        return MemorySource(raw)
    except ValueError as exc:
        allowed = ", ".join(s.value for s in MemorySource)
        raise ValueError(f"Unsupported source {value!r}; expected one of: {allowed}") from exc


def infer_memory_type(
    memory_type: MemoryType | str | None = None,
    *,
    kind: str = "",
    layer: MemoryLayer = MemoryLayer.EPISODIC,
) -> MemoryType:
    """Resolve explicit ``memory_type`` or deterministically infer one from ``kind`` and ``layer``."""
    if memory_type is not None:
        if isinstance(memory_type, MemoryType):
            return memory_type
        raw = str(memory_type).strip().lower().replace("-", "_")
        if raw:
            try:
                return MemoryType(raw)
            except ValueError as exc:
                allowed = ", ".join(t.value for t in MemoryType)
                raise ValueError(
                    f"Unsupported memory_type {memory_type!r}; expected one of: {allowed}"
                ) from exc

    norm_kind = kind.strip().lower().replace("-", "_")
    kind_map: dict[str, MemoryType] = {
        "preference": MemoryType.PREFERENCE,
        "user_preference": MemoryType.PREFERENCE,
        "constraint": MemoryType.PREFERENCE,
        "invariant": MemoryType.PREFERENCE,
        "policy": MemoryType.PREFERENCE,
        "style": MemoryType.PREFERENCE,
        "decision": MemoryType.DECISION,
        "architecture": MemoryType.DECISION,
        "architecture_decision": MemoryType.DECISION,
        "fact": MemoryType.FACT,
        "failure": MemoryType.FAILURE,
        "failed_attempt": MemoryType.FAILURE,
        "rejected": MemoryType.FAILURE,
        "dead_end": MemoryType.FAILURE,
        "task": MemoryType.TASK,
        "pending_task": MemoryType.TASK,
        "completed_task": MemoryType.TASK,
        "next_step": MemoryType.TASK,
        "todo": MemoryType.TASK,
        "done": MemoryType.TASK,
        "goal": MemoryType.TASK,
        "checkpoint": MemoryType.TASK,
        "episode": MemoryType.EPISODE,
        "issue": MemoryType.EPISODE,
        "bug": MemoryType.EPISODE,
        "known_issue": MemoryType.EPISODE,
    }
    if norm_kind in kind_map:
        return kind_map[norm_kind]
    if layer == MemoryLayer.SEMANTIC:
        return MemoryType.FACT
    if layer == MemoryLayer.WORKING:
        return MemoryType.TASK
    return MemoryType.EPISODE


@dataclass(frozen=True)
class ScopeContext:
    """Active hierarchical scope context (session > project > workspace > global)."""

    workspace: str = ""
    project: str = ""
    session: str = ""
    include_global: bool = True
    exact_scope: MemoryScope | None = None
    exact_scope_id: str = ""

    @classmethod
    def from_args(
        cls,
        *,
        workspace: str | None = None,
        project: str | None = None,
        session: str | None = None,
        scope: MemoryScope | str | None = None,
        scope_id: str | None = None,
    ) -> ScopeContext | None:
        ws = workspace.strip() if workspace and workspace.strip() else ""
        pr = project.strip() if project and project.strip() else ""
        ss = session.strip() if session and session.strip() else ""
        sid = scope_id.strip() if scope_id and scope_id.strip() else ""

        if scope is not None and str(scope).strip():
            sc = parse_memory_scope(scope)
            if not (ws or pr or ss):
                if sc == MemoryScope.GLOBAL:
                    return cls(exact_scope=MemoryScope.GLOBAL, exact_scope_id="")
                if sc == MemoryScope.WORKSPACE and sid:
                    ws = sid
                elif sc == MemoryScope.PROJECT and sid:
                    pr = sid
                elif sc == MemoryScope.SESSION and sid:
                    ss = sid
                else:
                    return cls(exact_scope=sc, exact_scope_id=sid)

        if not (ws or pr or ss):
            return None
        return cls(workspace=ws, project=pr, session=ss, include_global=True)

    def allows(self, node: MemoryNode) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` checking whether ``node`` is visible in this scope."""
        if self.exact_scope is not None:
            if node.scope != self.exact_scope:
                return (
                    False,
                    f"node scope '{node.scope.value}' excluded (requested '{self.exact_scope.value}')",
                )
            if self.exact_scope_id and node.scope_id.strip().lower() != self.exact_scope_id.lower():
                return (
                    False,
                    f"node scope_id '{node.scope_id}' excluded (requested '{self.exact_scope_id}')",
                )
            return (True, "")

        if node.scope == MemoryScope.GLOBAL:
            if not self.include_global:
                return (False, "global scope excluded")
            # Preserve backward compatibility for legacy metadata/tag-only project scoping.
            if self.project:
                allowed_legacy, detail = node_allowed_for_project(node, self.project)
                if not allowed_legacy:
                    return (False, detail)
            return (True, "")

        if node.scope == MemoryScope.WORKSPACE:
            if not self.workspace:
                return (False, f"node belongs to workspace '{node.scope_id}' (no active workspace)")
            if node.scope_id.strip().lower() != self.workspace.lower():
                return (
                    False,
                    f"node belongs to workspace '{node.scope_id}' (requested '{self.workspace}')",
                )
            return (True, "")

        if node.scope == MemoryScope.PROJECT:
            if not self.project:
                return (False, f"node belongs to project '{node.scope_id}' (no active project)")
            if node.scope_id.strip().lower() != self.project.lower():
                return (
                    False,
                    f"node belongs to project '{node.scope_id}' (requested '{self.project}')",
                )
            return (True, "")

        if node.scope == MemoryScope.SESSION:
            if not self.session:
                return (False, f"node belongs to session '{node.scope_id}' (no active session)")
            if node.scope_id.strip().lower() != self.session.lower():
                return (
                    False,
                    f"node belongs to session '{node.scope_id}' (requested '{self.session}')",
                )
            return (True, "")

        return (True, "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace": self.workspace,
            "project": self.project,
            "session": self.session,
            "include_global": self.include_global,
            "exact_scope": self.exact_scope.value if self.exact_scope else None,
            "exact_scope_id": self.exact_scope_id,
        }


def extract_node_project(node: MemoryNode) -> str:
    """Return the explicit project identifier assigned to ``node``, or ``""`` if unscoped."""
    if node.scope == MemoryScope.PROJECT and node.scope_id.strip():
        return node.scope_id.strip()
    meta_proj = node.metadata.get("project")
    if isinstance(meta_proj, str) and meta_proj.strip():
        return meta_proj.strip()
    for tag in node.tags:
        low = tag.strip().lower()
        if low.startswith("project:"):
            candidate = tag.strip().split(":", 1)[1].strip()
            if candidate:
                return candidate
    return ""


def node_belongs_to_project(node: MemoryNode, project: str) -> bool:
    """Return True if ``node`` explicitly targets ``project`` via metadata, tags, or subject."""
    target = project.strip().lower()
    if not target:
        return True
    explicit = extract_node_project(node).lower()
    if explicit:
        return explicit == target
    for tag in node.tags:
        if tag.strip().lower() == target:
            return True
    subj = node.subject.strip().lower()
    if (
        subj == target
        or subj.startswith(f"{target}.")
        or subj == f"project.{target}"
        or subj.startswith(f"project.{target}.")
    ):
        return True
    return False


def node_allowed_for_project(node: MemoryNode, project: str | None) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` checking whether ``node`` is visible within ``project``."""
    if project is None or not project.strip():
        return (True, "")
    target = project.strip().lower()
    explicit = extract_node_project(node).lower()
    if explicit and explicit != target:
        return (False, f"node belongs to project '{explicit}' (requested '{target}')")
    subj = node.subject.strip().lower()
    if subj.startswith("project."):
        parts = subj.split(".")
        if len(parts) >= 2 and parts[1] and parts[1] != target:
            return (False, f"subject belongs to project '{parts[1]}' (requested '{target}')")
    return (True, "")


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
    scope: MemoryScope = MemoryScope.GLOBAL
    scope_id: str = ""
    source: MemorySource = MemorySource.EXPLICIT_USER_STATEMENT
    memory_type: MemoryType = MemoryType.EPISODE
    last_verified: float | None = None

    def scope_label(self) -> str:
        """Return a canonical human-readable scope tag such as ``project:my-app`` or ``global``."""
        return f"{self.scope.value}:{self.scope_id}" if self.scope_id else self.scope.value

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
            "scope": self.scope.value,
            "scope_id": self.scope_id,
            "source": self.source.value,
            "memory_type": self.memory_type.value,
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
            "last_verified": self.last_verified,
            "last_verified_iso": format_timestamp(self.last_verified),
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
    checkpoint_count: int = 0
    nodes_by_scope: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "schema_version": self.schema_version,
            "current_branch": self.current_branch,
            "branch_count": self.branch_count,
            "snapshot_count": self.snapshot_count,
            "checkpoint_count": self.checkpoint_count,
            "total_nodes": self.total_nodes,
            "active_nodes": self.active_nodes,
            "superseded_nodes": self.superseded_nodes,
            "pinned_nodes": self.pinned_nodes,
            "total_edges": self.total_edges,
            "nodes_by_layer": dict(self.nodes_by_layer),
            "nodes_by_scope": dict(self.nodes_by_scope),
            "edges_by_type": dict(self.edges_by_type),
            "db_size_bytes": self.db_size_bytes,
        }


@dataclass(frozen=True)
class Checkpoint:
    """Structured working-state snapshot for cross-agent session continuity."""

    checkpoint_id: str
    branch: str = "main"
    project: str = ""
    agent: str = ""
    goal: str = ""
    completed_tasks: tuple[str, ...] = ()
    pending_tasks: tuple[str, ...] = ()
    known_issues: tuple[str, ...] = ()
    failed_attempts: tuple[str, ...] = ()
    relevant_files: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()
    summary: str = ""
    node_id: str | None = None
    created_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "branch": self.branch,
            "project": self.project,
            "agent": self.agent,
            "goal": self.goal,
            "completed_tasks": list(self.completed_tasks),
            "pending_tasks": list(self.pending_tasks),
            "known_issues": list(self.known_issues),
            "failed_attempts": list(self.failed_attempts),
            "relevant_files": list(self.relevant_files),
            "next_steps": list(self.next_steps),
            "summary": self.summary,
            "node_id": self.node_id,
            "created_at": self.created_at,
            "created_at_iso": format_timestamp(self.created_at),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class HandoffDecision:
    """An active project architecture decision enriched with its causal rationale."""

    node_id: str
    content: str
    subject: str = ""
    predicate: str = ""
    value: str = ""
    rationales: tuple[str, ...] = ()
    supersedes: tuple[str, ...] = ()

    def format_line(self) -> str:
        """Render a concise single-line summary including causal rationale and superseded plan."""
        parts: list[str] = [self.content]
        annotations: list[str] = []
        if self.supersedes:
            annotations.append(f"supersedes: {'; '.join(self.supersedes)}")
        if self.rationales:
            annotations.append(f"derived_from: {'; '.join(self.rationales)}")
        if annotations:
            parts.append(f"({' | '.join(annotations)})")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "content": self.content,
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "rationales": list(self.rationales),
            "supersedes": list(self.supersedes),
            "summary": self.format_line(),
        }


@dataclass(frozen=True)
class HandoffPacket:
    """Deterministic, token-bounded cross-agent handoff dossier."""

    project: str
    branch: str
    checkpoint_id: str | None
    from_agent: str
    to_agent: str
    generated_at: float
    current_goal: str
    completed_tasks: tuple[str, ...]
    pending_tasks: tuple[str, ...]
    architecture_decisions: tuple[HandoffDecision, ...]
    known_issues: tuple[str, ...]
    failed_attempts: tuple[str, ...]
    relevant_files: tuple[str, ...]
    next_steps: tuple[str, ...]
    durable_preferences: tuple[str, ...]
    max_tokens: int
    used_tokens: int
    budget_mode: BudgetMode
    tokenizer_name: str
    tokenizer_mode: TokenizerMode
    output_format: HandoffFormat
    truncated_sections: tuple[str, ...]
    determinism_hash: str
    text: str

    def format_yaml(self) -> str:
        """Render this handoff packet as deterministic YAML."""
        lines: list[str] = [
            f"project: {self.project or 'default'}",
            f"branch: {self.branch}",
            f"checkpoint_id: {self.checkpoint_id or 'none'}",
        ]
        if self.from_agent:
            lines.append(f"from_agent: {self.from_agent}")
        if self.to_agent:
            lines.append(f"to_agent: {self.to_agent}")
        lines.append(f"generated_at: {format_timestamp(self.generated_at) or ''}")
        lines.append("")
        lines.append(f"current_goal: {_yaml_quote(self.current_goal)}")

        def _append_list(key: str, items: Sequence[str]) -> None:
            if not items:
                lines.append(f"{key}: []")
                return
            lines.append(f"{key}:")
            for item in items:
                lines.append(f"  - {_yaml_quote(item)}")

        _append_list("completed_tasks", self.completed_tasks)
        _append_list("pending_tasks", self.pending_tasks)
        _append_list(
            "architecture_decisions",
            [d.format_line() for d in self.architecture_decisions],
        )
        _append_list("known_issues", self.known_issues)
        _append_list("failed_attempts", self.failed_attempts)
        _append_list("relevant_files", self.relevant_files)
        _append_list("next_steps", self.next_steps)
        if self.durable_preferences:
            _append_list("durable_preferences", self.durable_preferences)
        return "\n".join(lines)

    def format_markdown(self) -> str:
        """Render this handoff packet as deterministic Markdown."""
        title_proj = self.project or "default"
        lines: list[str] = [
            f"# Handoff Packet: {title_proj}",
            "",
            f"- **Branch:** `{self.branch}`",
            f"- **Checkpoint:** `{self.checkpoint_id or 'none'}`",
        ]
        if self.from_agent or self.to_agent:
            route = f"{self.from_agent or 'agent'} -> {self.to_agent or 'next-agent'}"
            lines.append(f"- **Handoff:** {route}")
        lines.append(f"- **Generated At:** `{format_timestamp(self.generated_at) or ''}`")
        lines.append("")
        lines.append("## Current Goal")
        lines.append(self.current_goal or "(none recorded)")

        def _append_section(title: str, items: Sequence[str]) -> None:
            lines.append("")
            lines.append(f"## {title}")
            if not items:
                lines.append("- (none)")
                return
            for item in items:
                lines.append(f"- {item}")

        _append_section("Completed Tasks", self.completed_tasks)
        _append_section("Pending Tasks", self.pending_tasks)
        _append_section(
            "Architecture Decisions",
            [d.format_line() for d in self.architecture_decisions],
        )
        _append_section("Known Issues", self.known_issues)
        _append_section("Failed Attempts", self.failed_attempts)
        _append_section("Relevant Files", self.relevant_files)
        _append_section("Next Steps", self.next_steps)
        if self.durable_preferences:
            _append_section("Durable Preferences", self.durable_preferences)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "branch": self.branch,
            "checkpoint_id": self.checkpoint_id,
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "generated_at": self.generated_at,
            "generated_at_iso": format_timestamp(self.generated_at),
            "current_goal": self.current_goal,
            "completed_tasks": list(self.completed_tasks),
            "pending_tasks": list(self.pending_tasks),
            "architecture_decisions": [d.to_dict() for d in self.architecture_decisions],
            "known_issues": list(self.known_issues),
            "failed_attempts": list(self.failed_attempts),
            "relevant_files": list(self.relevant_files),
            "next_steps": list(self.next_steps),
            "durable_preferences": list(self.durable_preferences),
            "max_tokens": self.max_tokens,
            "used_tokens": self.used_tokens,
            "budget_mode": self.budget_mode,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_mode": self.tokenizer_mode,
            "format": self.output_format,
            "truncated_sections": list(self.truncated_sections),
            "determinism_hash": self.determinism_hash,
            "text": self.text,
        }


@dataclass(frozen=True)
class ResumePacket:
    """Combined continuity bundle restoring latest checkpoint + compiled durable context."""

    project: str
    branch: str
    agent: str
    as_of: float
    checkpoint: Checkpoint | None
    handoff: HandoffPacket
    context_bundle: ContextBundle
    max_tokens: int
    used_tokens: int
    budget_mode: BudgetMode
    tokenizer_name: str
    tokenizer_mode: TokenizerMode
    determinism_hash: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "branch": self.branch,
            "agent": self.agent,
            "as_of": self.as_of,
            "as_of_iso": format_timestamp(self.as_of),
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint is not None else None,
            "handoff": self.handoff.to_dict(),
            "context_bundle": self.context_bundle.to_dict(),
            "max_tokens": self.max_tokens,
            "used_tokens": self.used_tokens,
            "budget_mode": self.budget_mode,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_mode": self.tokenizer_mode,
            "determinism_hash": self.determinism_hash,
            "text": self.text,
        }


@dataclass(frozen=True)
class ForgetResult:
    """Audit outcome of soft-closing or hard-pruning targeted memory node(s)."""

    branch: str
    mode: ForgetMode
    affected_nodes: tuple[str, ...]
    deleted_edges: int
    preserved_nodes: tuple[str, ...]
    reason: str
    at_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "mode": self.mode,
            "affected_count": len(self.affected_nodes),
            "affected_nodes": list(self.affected_nodes),
            "deleted_edges": self.deleted_edges,
            "preserved_nodes": list(self.preserved_nodes),
            "reason": self.reason,
            "at_time": self.at_time,
            "at_time_iso": format_timestamp(self.at_time),
        }


@dataclass(frozen=True)
class HistoryEntry:
    """One chronological step in a subject's bi-temporal belief evolution."""

    node: MemoryNode
    status: HistoryStatus
    supersedes: tuple[str, ...] = ()
    superseded_by: str | None = None
    derived_from: tuple[str, ...] = ()
    caused_by: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node.node_id,
            "layer": self.node.layer.value,
            "scope": self.node.scope.value,
            "scope_id": self.node.scope_id,
            "source": self.node.source.value,
            "memory_type": self.node.memory_type.value,
            "content": self.node.content,
            "subject": self.node.subject,
            "predicate": self.node.predicate,
            "value": self.node.value,
            "status": self.status,
            "confidence": self.node.confidence,
            "pinned": self.node.pinned,
            "valid_from": self.node.valid_from,
            "valid_from_iso": format_timestamp(self.node.valid_from),
            "valid_to": self.node.valid_to,
            "valid_to_iso": format_timestamp(self.node.valid_to),
            "recorded_at": self.node.recorded_at,
            "recorded_at_iso": format_timestamp(self.node.recorded_at),
            "last_verified": self.node.last_verified,
            "last_verified_iso": format_timestamp(self.node.last_verified),
            "supersedes": list(self.supersedes),
            "superseded_by": self.superseded_by,
            "derived_from": list(self.derived_from),
            "caused_by": list(self.caused_by),
            "tags": list(self.node.tags),
            "metadata": dict(self.node.metadata),
        }


@dataclass(frozen=True)
class SubjectHistory:
    """Bi-temporal belief evolution and supersession timeline for a subject."""

    subject: str
    predicate: str | None
    branch: str
    as_of: float
    active_node_ids: tuple[str, ...]
    entries: tuple[HistoryEntry, ...]

    def format_text(self) -> str:
        """Render a readable chronological belief timeline."""
        header = f"history: {self.subject}"
        if self.predicate:
            header += f" (predicate={self.predicate})"
        lines = [
            header,
            f"branch: {self.branch}",
            f"as_of: {format_timestamp(self.as_of) or ''}",
            f"active: {', '.join(self.active_node_ids) if self.active_node_ids else '(none)'}",
            "",
            "timeline:",
        ]
        if not self.entries:
            lines.append("  (no entries)")
            return "\n".join(lines)
        for idx, entry in enumerate(self.entries, start=1):
            vf = format_timestamp(entry.node.valid_from) or ""
            vt = format_timestamp(entry.node.valid_to) or "open"
            triple = ""
            if entry.node.predicate or entry.node.value:
                triple = f" ({entry.node.subject} {entry.node.predicate} {entry.node.value})".strip()
                triple = f" {triple}"
            scope_lbl = entry.node.scope_label()
            lines.append(
                f"  {idx}. [{entry.status.upper()}] {entry.node.node_id} "
                f"({scope_lbl}, {entry.node.source.value}) [{vf} -> {vt}]{triple}"
            )
            lines.append(f"     {entry.node.content}")
            if entry.node.last_verified is not None:
                lines.append(f"     last_verified: {format_timestamp(entry.node.last_verified)}")
            if entry.supersedes:
                lines.append(f"     supersedes: {', '.join(entry.supersedes)}")
            if entry.superseded_by:
                lines.append(f"     superseded_by: {entry.superseded_by}")
            if entry.derived_from:
                lines.append(f"     derived_from: {', '.join(entry.derived_from)}")
            if entry.caused_by:
                lines.append(f"     caused_by: {', '.join(entry.caused_by)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "branch": self.branch,
            "as_of": self.as_of,
            "as_of_iso": format_timestamp(self.as_of),
            "active_node_ids": list(self.active_node_ids),
            "entry_count": len(self.entries),
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class BeliefConflict:
    """An unresolved contradiction between two active memory nodes (including trust-guarded blocks)."""

    edge_id: str
    branch: str
    scope: MemoryScope
    scope_id: str
    subject: str
    predicate: str
    candidate: MemoryNode
    existing: MemoryNode
    reason: str
    blocked_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "branch": self.branch,
            "scope": self.scope.value,
            "scope_id": self.scope_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "blocked_by": self.blocked_by,
            "reason": self.reason,
            "candidate": self.candidate.to_dict(),
            "existing": self.existing.to_dict(),
        }


@dataclass(frozen=True)
class ExtractedMemory:
    """A candidate memory produced by a ``MemoryExtractor`` plugin before or during ingestion."""

    content: str
    layer: MemoryLayer = MemoryLayer.EPISODIC
    memory_type: MemoryType = MemoryType.EPISODE
    scope: MemoryScope = MemoryScope.PROJECT
    scope_id: str = ""
    subject: str = ""
    predicate: str = ""
    value: str = ""
    confidence: float = 0.75
    source: MemorySource = MemorySource.AGENT_INFERRED
    pinned: bool = False
    tags: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "layer": self.layer.value,
            "memory_type": self.memory_type.value,
            "scope": self.scope.value,
            "scope_id": self.scope_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "confidence": self.confidence,
            "source": self.source.value,
            "pinned": self.pinned,
            "tags": list(self.tags),
            "files": list(self.files),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ExtractionReport:
    """Structured outcome of running a ``MemoryExtractor`` on a developer or agent transcript."""

    extractor_name: str
    branch: str
    dry_run: bool
    extracted: tuple[ExtractedMemory, ...]
    ingested_nodes: tuple[MemoryNode, ...]
    blocked_conflicts: tuple[BeliefConflict, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "extractor_name": self.extractor_name,
            "branch": self.branch,
            "dry_run": self.dry_run,
            "extracted_count": len(self.extracted),
            "ingested_count": len(self.ingested_nodes),
            "blocked_conflict_count": len(self.blocked_conflicts),
            "extracted": [e.to_dict() for e in self.extracted],
            "ingested_nodes": [n.to_dict() for n in self.ingested_nodes],
            "blocked_conflicts": [c.to_dict() for c in self.blocked_conflicts],
        }
