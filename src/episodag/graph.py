"""Causal DAG engine: cycle prevention, traversal, proximity, and explain()."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import re
from typing import Any

from episodag.models import (
    DAG_EDGE_TYPES,
    SOURCE_TRUST_RANK,
    BeliefConflict,
    CausalEdge,
    CycleError,
    EdgeType,
    Explanation,
    MemoryLayer,
    MemoryNode,
    MemoryScope,
    compute_edge_id,
    now_utc,
)
from episodag.storage import Storage

_MULTI_VALUED_PREDICATES: frozenset[str] = frozenset(
    {
        "has",
        "contains",
        "includes",
        "tag",
        "tags",
        "member",
        "dependency",
        "note",
        "observes",
    }
)

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("enabled", "disabled"),
    ("enable", "disable"),
    ("true", "false"),
    ("yes", "no"),
    ("allow", "deny"),
    ("allowed", "denied"),
    ("active", "inactive"),
    ("open", "closed"),
    ("public", "private"),
    ("on", "off"),
    ("read-only", "read-write"),
    ("primary", "standby"),
    ("healthy", "unhealthy"),
    ("required", "optional"),
)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|can't|won't|don't|doesn't|isn't|aren't|disabled|deprecated|forbid|forbidden)\b",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def beliefs_contradict(existing: MemoryNode, candidate: MemoryNode) -> tuple[bool, str]:
    """Deterministically test whether two semantic belief nodes contradict each other."""
    if existing.layer != MemoryLayer.SEMANTIC or candidate.layer != MemoryLayer.SEMANTIC:
        return (False, "")
    if existing.node_id == candidate.node_id:
        return (False, "")
    if (
        existing.scope != candidate.scope
        or existing.scope_id.strip().lower() != candidate.scope_id.strip().lower()
    ):
        return (False, "")

    subj_a = _normalize_text(existing.subject)
    subj_b = _normalize_text(candidate.subject)
    if not subj_a or subj_a != subj_b:
        return (False, "")

    pred_a = _normalize_text(existing.predicate)
    pred_b = _normalize_text(candidate.predicate)
    if pred_a and pred_b and pred_a != pred_b:
        return (False, "")

    if existing.metadata.get("multi_valued") or candidate.metadata.get("multi_valued"):
        return (False, "")
    if pred_a in _MULTI_VALUED_PREDICATES or pred_b in _MULTI_VALUED_PREDICATES:
        return (False, "")

    # 1. Exact structured value mismatch.
    val_a = _normalize_text(existing.value)
    val_b = _normalize_text(candidate.value)
    if val_a and val_b:
        if val_a != val_b:
            pred_label = pred_b or pred_a or "*"
            return (
                True,
                f"value conflict on ({subj_a}, {pred_label}): {existing.value!r} vs {candidate.value!r}",
            )
        return (False, "")

    # Identical content is reinforcement, not contradiction.
    if existing.content_hash and existing.content_hash == candidate.content_hash:
        return (False, "")
    norm_a = _normalize_text(existing.content)
    norm_b = _normalize_text(candidate.content)
    if norm_a == norm_b:
        return (False, "")

    # 2. Explicit antonym or negation polarity flip.
    words_a = set(_WORD_RE.findall(norm_a))
    words_b = set(_WORD_RE.findall(norm_b))
    for pos, neg in _ANTONYM_PAIRS:
        if (pos in words_a and neg in words_b) or (neg in words_a and pos in words_b):
            return (
                True,
                f"polarity conflict on {subj_a!r}: {pos!r} vs {neg!r}",
            )
    neg_a = bool(_NEGATION_RE.search(norm_a))
    neg_b = bool(_NEGATION_RE.search(norm_b))
    if neg_a != neg_b:
        return (True, f"negation conflict on subject {subj_a!r}")

    # 3. Functional single-valued predicate conflict with divergent statement.
    if pred_a and pred_a == pred_b:
        return (
            True,
            f"conflicting belief for ({subj_a}, {pred_a})",
        )

    return (False, "")

CAUSAL_CHAIN_EDGE_TYPES: tuple[EdgeType, ...] = (
    EdgeType.CAUSED_BY,
    EdgeType.DERIVED_FROM,
)

LINEAGE_EDGE_TYPES: tuple[EdgeType, ...] = (
    EdgeType.CAUSED_BY,
    EdgeType.DERIVED_FROM,
    EdgeType.SUPERSEDES,
)


class CausalGraph:
    """Typed causal DAG operations backed by SQLite storage."""

    def __init__(self, storage: Storage) -> None:
        self._storage = storage

    def link(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType | str,
        *,
        branch: str = "main",
        weight: float = 1.0,
        recorded_at: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CausalEdge:
        """Create a typed causal edge ``source_id -> target_id`` with cycle enforcement."""
        et = edge_type if isinstance(edge_type, EdgeType) else EdgeType(edge_type)
        self._storage.ensure_branch_exists(branch)
        self._storage.require_node(source_id, branch=branch)
        self._storage.require_node(target_id, branch=branch)

        if source_id == target_id:
            raise CycleError(source_id, target_id, [source_id, target_id])

        if et in DAG_EDGE_TYPES:
            cycle = self._find_cycle_if_added(source_id, target_id, branch=branch)
            if cycle is not None:
                raise CycleError(source_id, target_id, cycle)

        edge = CausalEdge(
            edge_id=compute_edge_id(source_id, target_id, et),
            source_id=source_id,
            target_id=target_id,
            edge_type=et,
            branch=branch,
            weight=float(weight),
            recorded_at=recorded_at if recorded_at is not None else now_utc(),
            metadata=dict(metadata) if metadata else {},
        )
        return self._storage.insert_edge(edge)

    def _find_cycle_if_added(
        self,
        source_id: str,
        target_id: str,
        *,
        branch: str,
    ) -> list[str] | None:
        """Return the cycle path if adding ``source_id -> target_id`` creates a DAG cycle."""
        dag_types = tuple(sorted(DAG_EDGE_TYPES, key=lambda e: e.value))
        visited: set[str] = {target_id}
        parent: dict[str, str | None] = {target_id: None}
        queue: deque[str] = deque([target_id])

        while queue:
            current = queue.popleft()
            outgoing = self._storage.get_edges_from(current, branch=branch, edge_types=dag_types)
            for edge in outgoing:
                nxt = edge.target_id
                if nxt == source_id:
                    path: list[str] = [source_id]
                    cursor: str | None = current
                    trail: list[str] = []
                    while cursor is not None:
                        trail.append(cursor)
                        cursor = parent[cursor]
                    trail.reverse()
                    path.extend(trail)
                    path.append(source_id)
                    return path
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = current
                    queue.append(nxt)
        return None

    def ancestor_distances(
        self,
        node_id: str,
        *,
        branch: str = "main",
        max_depth: int | None = None,
        edge_types: Sequence[EdgeType] = LINEAGE_EDGE_TYPES,
    ) -> dict[str, int]:
        """Return ``{ancestor_node_id: min_hops}`` following outgoing lineage edges."""
        self._storage.require_node(node_id, branch=branch)
        distances: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque([(node_id, 0)])
        seen: set[str] = {node_id}

        while queue:
            current, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            outgoing = self._storage.get_edges_from(current, branch=branch, edge_types=edge_types)
            for edge in outgoing:
                nxt = edge.target_id
                if nxt not in seen:
                    seen.add(nxt)
                    distances[nxt] = depth + 1
                    queue.append((nxt, depth + 1))
        return distances

    def ancestors(
        self,
        node_id: str,
        *,
        branch: str = "main",
        max_depth: int | None = None,
        edge_types: Sequence[EdgeType] = LINEAGE_EDGE_TYPES,
    ) -> list[MemoryNode]:
        """Return causal ancestors sorted deterministically by ``(depth, node_id)``."""
        dist = self.ancestor_distances(
            node_id, branch=branch, max_depth=max_depth, edge_types=edge_types
        )
        if not dist:
            return []
        nodes = self._storage.get_nodes_by_ids(list(dist.keys()), branch=branch)
        ordered_ids = sorted(nodes.keys(), key=lambda nid: (dist[nid], nid))
        return [nodes[nid] for nid in ordered_ids]

    def batch_ancestor_distances(
        self,
        node_ids: Sequence[str],
        *,
        branch: str = "main",
        max_depth: int = 2,
        edge_types: Sequence[EdgeType] = LINEAGE_EDGE_TYPES,
    ) -> dict[str, dict[str, int]]:
        """Batch-compute ancestor distances for multiple nodes using minimal SQL round-trips."""
        if not node_ids or max_depth <= 0:
            return {}
        unique_seeds = sorted(set(node_ids))
        adj: dict[str, list[str]] = {}
        frontier = list(unique_seeds)
        expanded: set[str] = set()

        for _ in range(max_depth):
            to_query = [nid for nid in frontier if nid not in expanded]
            if not to_query:
                break
            expanded.update(to_query)
            edges = self._storage.get_edges_from_many(to_query, branch=branch, edge_types=edge_types)
            next_frontier: set[str] = set()
            for edge in edges:
                adj.setdefault(edge.source_id, []).append(edge.target_id)
                if edge.target_id not in expanded:
                    next_frontier.add(edge.target_id)
            frontier = sorted(next_frontier)

        result: dict[str, dict[str, int]] = {}
        for seed in unique_seeds:
            dist: dict[str, int] = {}
            seen: set[str] = {seed}
            queue: deque[tuple[str, int]] = deque([(seed, 0)])
            while queue:
                curr, depth = queue.popleft()
                if depth >= max_depth:
                    continue
                for nxt in adj.get(curr, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        dist[nxt] = depth + 1
                        queue.append((nxt, depth + 1))
            result[seed] = dist
        return result

    def descendant_distances(
        self,
        node_id: str,
        *,
        branch: str = "main",
        max_depth: int | None = None,
        edge_types: Sequence[EdgeType] = LINEAGE_EDGE_TYPES,
    ) -> dict[str, int]:
        """Return ``{descendant_node_id: min_hops}`` following incoming lineage edges."""
        self._storage.require_node(node_id, branch=branch)
        distances: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque([(node_id, 0)])
        seen: set[str] = {node_id}

        while queue:
            current, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            incoming = self._storage.get_edges_to(current, branch=branch, edge_types=edge_types)
            for edge in incoming:
                nxt = edge.source_id
                if nxt not in seen:
                    seen.add(nxt)
                    distances[nxt] = depth + 1
                    queue.append((nxt, depth + 1))
        return distances

    def descendants(
        self,
        node_id: str,
        *,
        branch: str = "main",
        max_depth: int | None = None,
        edge_types: Sequence[EdgeType] = LINEAGE_EDGE_TYPES,
    ) -> list[MemoryNode]:
        """Return causal descendants sorted deterministically by ``(depth, node_id)``."""
        dist = self.descendant_distances(
            node_id, branch=branch, max_depth=max_depth, edge_types=edge_types
        )
        if not dist:
            return []
        nodes = self._storage.get_nodes_by_ids(list(dist.keys()), branch=branch)
        ordered_ids = sorted(nodes.keys(), key=lambda nid: (dist[nid], nid))
        return [nodes[nid] for nid in ordered_ids]

    def causal_distances(
        self,
        seed_ids: Sequence[str],
        *,
        branch: str = "main",
        max_hops: int = 2,
    ) -> dict[str, int]:
        """Compute shortest undirected graph distance from ``seed_ids`` within ``max_hops``."""
        if not seed_ids or max_hops < 0:
            return {}
        ordered_seeds = sorted(set(seed_ids))
        distances: dict[str, int] = {sid: 0 for sid in ordered_seeds}
        frontier = ordered_seeds

        for hop in range(1, max_hops + 1):
            if not frontier:
                break
            incident = self._storage.get_edges_incident(frontier, branch=branch)
            next_frontier_set: set[str] = set()
            for edge in incident:
                if edge.source_id in distances and edge.target_id not in distances:
                    distances[edge.target_id] = hop
                    next_frontier_set.add(edge.target_id)
                if edge.target_id in distances and edge.source_id not in distances:
                    distances[edge.source_id] = hop
                    next_frontier_set.add(edge.source_id)
            frontier = sorted(next_frontier_set)
        return distances

    def explain(
        self,
        node_id: str,
        *,
        branch: str = "main",
        as_of: float | None = None,
        max_depth: int = 12,
    ) -> Explanation:
        """Build a minimal causal explanation and epistemic evidence dossier for ``node_id``."""
        target = self._storage.require_node(node_id, branch=branch)

        # Collect minimal causal ancestor subgraph along CAUSED_BY / DERIVED_FROM.
        anc_dist = self.ancestor_distances(
            node_id,
            branch=branch,
            max_depth=max_depth,
            edge_types=CAUSAL_CHAIN_EDGE_TYPES,
        )
        chain_ids = [node_id, *sorted(anc_dist.keys())]
        chain_nodes_map = self._storage.get_nodes_by_ids(chain_ids, branch=branch)
        if as_of is not None:
            chain_nodes_map = {
                nid: n
                for nid, n in chain_nodes_map.items()
                if nid == node_id or n.valid_from <= as_of
            }

        subgraph_edges = [
            e
            for e in self._storage.get_edges_between(list(chain_nodes_map.keys()), branch=branch)
            if e.edge_type in CAUSAL_CHAIN_EDGE_TYPES
        ]
        ordered_chain = self._topological_root_to_target(chain_nodes_map, subgraph_edges, node_id)

        # Supporting evidence: nodes X with X --[supports]--> target.
        sup_in = self._storage.get_edges_to(node_id, branch=branch, edge_types=(EdgeType.SUPPORTS,))
        supporting_ids = sorted({e.source_id for e in sup_in})

        # Contradicting evidence: symmetric along CONTRADICTS.
        contra_in = self._storage.get_edges_to(
            node_id, branch=branch, edge_types=(EdgeType.CONTRADICTS,)
        )
        contra_out = self._storage.get_edges_from(
            node_id, branch=branch, edge_types=(EdgeType.CONTRADICTS,)
        )
        contradicting_ids = sorted(
            {e.source_id for e in contra_in} | {e.target_id for e in contra_out}
        )

        # Supersession lineage.
        superseded_out = self._storage.get_edges_from(
            node_id, branch=branch, edge_types=(EdgeType.SUPERSEDES,)
        )
        supersedes_ids = sorted({e.target_id for e in superseded_out})

        superseded_in = self._storage.get_edges_to(
            node_id, branch=branch, edge_types=(EdgeType.SUPERSEDES,)
        )
        superseded_by_ids: list[str] = []
        if target.superseded_by:
            superseded_by_ids.append(target.superseded_by)
        for e in superseded_in:
            if e.source_id not in superseded_by_ids:
                superseded_by_ids.append(e.source_id)

        extra_ids = sorted(
            set(supporting_ids) | set(contradicting_ids) | set(supersedes_ids) | set(superseded_by_ids)
        )
        extra_map = self._storage.get_nodes_by_ids(extra_ids, branch=branch)

        def _visible(nid: str) -> bool:
            node = extra_map.get(nid)
            if node is None:
                return False
            if as_of is not None and node.valid_from > as_of:
                return False
            return True

        supporting = tuple(extra_map[nid] for nid in supporting_ids if _visible(nid))
        contradicting = tuple(extra_map[nid] for nid in contradicting_ids if _visible(nid))
        supersedes = tuple(extra_map[nid] for nid in supersedes_ids if _visible(nid))

        superseded_by_node: MemoryNode | None = None
        for sid in sorted(superseded_by_ids):
            candidate = extra_map.get(sid)
            if candidate is None:
                continue
            if as_of is not None and candidate.valid_from > as_of:
                continue
            superseded_by_node = candidate
            break

        all_edges_map: dict[str, CausalEdge] = {}
        for edge in [*subgraph_edges, *sup_in, *contra_in, *contra_out, *superseded_out, *superseded_in]:
            all_edges_map[edge.edge_id] = edge
        all_edges = tuple(
            sorted(
                all_edges_map.values(),
                key=lambda e: (e.edge_type.value, e.source_id, e.target_id),
            )
        )

        summary = self._format_explanation_summary(
            target=target,
            chain=ordered_chain,
            supporting=supporting,
            contradicting=contradicting,
            supersedes=supersedes,
            superseded_by=superseded_by_node,
        )
        return Explanation(
            target=target,
            causal_chain=tuple(ordered_chain),
            causal_edges=all_edges,
            supporting=supporting,
            contradicting=contradicting,
            supersedes=supersedes,
            superseded_by=superseded_by_node,
            summary=summary,
        )

    def _topological_root_to_target(
        self,
        nodes_map: dict[str, MemoryNode],
        edges: Sequence[CausalEdge],
        target_id: str,
    ) -> list[MemoryNode]:
        """Order causal chain from root causes to ``target_id`` deterministically."""
        # Remember: edge source --[caused_by/derived_from]--> cause (target).
        # So in chronological/causal order: cause precedes effect (edge.target_id -> edge.source_id).
        indegree: dict[str, int] = {nid: 0 for nid in nodes_map}
        forward_adj: dict[str, list[str]] = {nid: [] for nid in nodes_map}
        for edge in edges:
            cause = edge.target_id
            effect = edge.source_id
            if cause in nodes_map and effect in nodes_map:
                forward_adj[cause].append(effect)
                indegree[effect] += 1

        ready = sorted(
            [nid for nid, deg in indegree.items() if deg == 0],
            key=lambda nid: (nid == target_id, nodes_map[nid].valid_from, nid),
        )
        ordered: list[MemoryNode] = []
        while ready:
            nid = ready.pop(0)
            ordered.append(nodes_map[nid])
            for nxt in sorted(forward_adj[nid]):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda x: (x == target_id, nodes_map[x].valid_from, x))

        if len(ordered) < len(nodes_map):
            seen = {n.node_id for n in ordered}
            for nid in sorted(nodes_map.keys()):
                if nid not in seen:
                    ordered.append(nodes_map[nid])
        return ordered

    @staticmethod
    def _format_explanation_summary(
        *,
        target: MemoryNode,
        chain: Sequence[MemoryNode],
        supporting: Sequence[MemoryNode],
        contradicting: Sequence[MemoryNode],
        supersedes: Sequence[MemoryNode],
        superseded_by: MemoryNode | None,
    ) -> str:
        parts = [f"Node {target.node_id} ({target.layer.value}): {target.content}"]
        if len(chain) > 1:
            chain_str = " -> ".join(n.node_id for n in chain)
            parts.append(f"Causal chain ({len(chain)} steps): {chain_str}")
        else:
            parts.append("Causal chain: root node (no upstream causal ancestors)")
        if supporting:
            parts.append(f"Supported by {len(supporting)} node(s)")
        if contradicting:
            parts.append(f"Contradicted by {len(contradicting)} node(s)")
        if supersedes:
            parts.append(f"Supersedes: {', '.join(n.node_id for n in supersedes)}")
        if superseded_by is not None:
            parts.append(f"Superseded by: {superseded_by.node_id}")
        return " | ".join(parts)

    def detect_contradictions(
        self,
        node: MemoryNode,
        *,
        branch: str | None = None,
        as_of: float | None = None,
    ) -> list[tuple[MemoryNode, str]]:
        """Return active semantic beliefs on ``branch`` that contradict ``node``."""
        if node.layer != MemoryLayer.SEMANTIC or not node.subject.strip():
            return []
        target_branch = branch or node.branch
        existing_beliefs = self._storage.find_active_beliefs(
            branch=target_branch,
            subject=node.subject,
            predicate=node.predicate if node.predicate.strip() else None,
            as_of=as_of,
            scope=node.scope,
            scope_id=node.scope_id,
        )
        conflicts: list[tuple[MemoryNode, str]] = []
        for old in sorted(existing_beliefs, key=lambda n: (n.valid_from, n.node_id)):
            is_conflict, reason = beliefs_contradict(old, node)
            if is_conflict:
                conflicts.append((old, reason))
        return conflicts

    def supersede_belief(
        self,
        old_node_id: str,
        new_node_id: str,
        *,
        branch: str = "main",
        at_time: float | None = None,
        record_contradiction: bool = True,
        reason: str = "",
    ) -> tuple[CausalEdge, CausalEdge | None]:
        """Mark ``old_node_id`` superseded by ``new_node_id`` while preserving full history."""
        old_node = self._storage.require_node(old_node_id, branch=branch)
        new_node = self._storage.require_node(new_node_id, branch=branch)
        if old_node.node_id == new_node.node_id:
            raise CycleError(new_node_id, old_node_id, [new_node_id, old_node_id])

        cutoff = at_time if at_time is not None else new_node.valid_from
        meta = {"reason": reason} if reason else {}
        with self._storage.transaction():
            sup_edge = self.link(
                new_node_id,
                old_node_id,
                EdgeType.SUPERSEDES,
                branch=branch,
                recorded_at=new_node.recorded_at,
                metadata=meta,
            )
            contra_edge: CausalEdge | None = None
            if record_contradiction:
                contra_edge = self.link(
                    new_node_id,
                    old_node_id,
                    EdgeType.CONTRADICTS,
                    branch=branch,
                    recorded_at=new_node.recorded_at,
                    metadata=meta,
                )
            self._storage.update_node_validity(
                old_node_id,
                branch=branch,
                valid_to=cutoff,
                superseded_by=new_node_id,
            )
        return (sup_edge, contra_edge)

    def reconcile_belief(
        self,
        node: MemoryNode,
        *,
        auto_supersede: bool = True,
        at_time: float | None = None,
        enforce_trust_guardrail: bool = True,
    ) -> tuple[list[MemoryNode], list[CausalEdge]]:
        """Detect contradictions within the same scope and supersede when trust allows."""
        if node.layer != MemoryLayer.SEMANTIC or not node.subject.strip():
            return ([], [])
        conflicts = self.detect_contradictions(node, branch=node.branch)
        if not conflicts:
            return ([], [])

        superseded_nodes: list[MemoryNode] = []
        created_edges: list[CausalEdge] = []
        higher_trust_conflicts = (
            [
                (old_node, reason)
                for old_node, reason in conflicts
                if SOURCE_TRUST_RANK[node.source] < SOURCE_TRUST_RANK[old_node.source]
            ]
            if enforce_trust_guardrail
            else []
        )
        with self._storage.transaction():
            if higher_trust_conflicts:
                # Candidate is blocked by an authoritative higher-trust belief in this scope;
                # audit every higher-trust contradiction without superseding any active beliefs.
                for old_node, reason in higher_trust_conflicts:
                    contra_edge = self.link(
                        node.node_id,
                        old_node.node_id,
                        EdgeType.CONTRADICTS,
                        branch=node.branch,
                        recorded_at=node.recorded_at,
                        metadata={
                            "reason": reason,
                            "blocked_by": "source_trust_guardrail",
                            "existing_source": old_node.source.value,
                            "candidate_source": node.source.value,
                        },
                    )
                    created_edges.append(contra_edge)
                return (superseded_nodes, created_edges)

            for old_node, reason in conflicts:
                if auto_supersede and node.valid_from >= old_node.valid_from:
                    sup_edge, contra_edge = self.supersede_belief(
                        old_node.node_id,
                        node.node_id,
                        branch=node.branch,
                        at_time=at_time if at_time is not None else node.valid_from,
                        record_contradiction=True,
                        reason=reason,
                    )
                    superseded_nodes.append(old_node)
                    created_edges.append(sup_edge)
                    if contra_edge is not None:
                        created_edges.append(contra_edge)
                else:
                    contra_edge = self.link(
                        node.node_id,
                        old_node.node_id,
                        EdgeType.CONTRADICTS,
                        branch=node.branch,
                        recorded_at=node.recorded_at,
                        metadata={"reason": reason},
                    )
                    created_edges.append(contra_edge)
        return (superseded_nodes, created_edges)

    def list_conflicts(
        self,
        *,
        branch: str = "main",
        scope: MemoryScope | None = None,
        scope_id: str | None = None,
        subject: str | None = None,
        as_of: float | None = None,
    ) -> list[BeliefConflict]:
        """List unresolved contradictions between active nodes (including trust-guarded blocks)."""
        self._storage.ensure_branch_exists(branch)
        effective_as_of = as_of if as_of is not None else now_utc()
        edges = self._storage.list_edges(branch=branch, edge_type=EdgeType.CONTRADICTS)
        if not edges:
            return []

        endpoint_ids = sorted({e.source_id for e in edges} | {e.target_id for e in edges})
        nodes_map = self._storage.get_nodes_by_ids(endpoint_ids, branch=branch)

        clean_subj = subject.strip().lower() if subject and subject.strip() else None
        clean_sid = scope_id.strip().lower() if scope_id is not None and scope_id.strip() else None

        result: list[BeliefConflict] = []
        for edge in edges:
            src = nodes_map.get(edge.source_id)
            dst = nodes_map.get(edge.target_id)
            if src is None or dst is None:
                continue
            if not src.is_valid_at(effective_as_of) or not dst.is_valid_at(effective_as_of):
                continue
            if scope is not None and src.scope != scope and dst.scope != scope:
                continue
            if clean_sid is not None and (
                src.scope_id.strip().lower() != clean_sid
                and dst.scope_id.strip().lower() != clean_sid
            ):
                continue
            subj = src.subject or dst.subject
            if clean_subj is not None and subj.strip().lower() != clean_subj:
                continue
            pred = src.predicate or dst.predicate
            result.append(
                BeliefConflict(
                    edge_id=edge.edge_id,
                    branch=branch,
                    scope=src.scope,
                    scope_id=src.scope_id,
                    subject=subj,
                    predicate=pred,
                    candidate=src,
                    existing=dst,
                    reason=str(edge.metadata.get("reason", "")),
                    blocked_by=str(edge.metadata.get("blocked_by", "")),
                )
            )

        result.sort(
            key=lambda c: (
                0 if c.blocked_by == "source_trust_guardrail" else 1,
                c.scope.value,
                c.scope_id.lower(),
                c.subject.lower(),
                c.edge_id,
            )
        )
        return result
