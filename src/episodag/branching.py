"""Git-like memory branching: fork, checkout, snapshot, rollback, diff, and merge."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

from episodag.graph import CausalGraph, beliefs_contradict
from episodag.models import (
    DAG_EDGE_TYPES,
    BranchDiff,
    BranchError,
    BranchInfo,
    CausalEdge,
    CycleError,
    EdgeType,
    MemoryLayer,
    MemoryNode,
    MergeConflict,
    MergeConflictError,
    MergeResult,
    MergeStrategy,
    NodeModification,
    SnapshotInfo,
    canonical_json,
    now_utc,
)
from episodag.storage import Storage

_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")

_NODE_COMPARE_FIELDS: tuple[str, ...] = (
    "layer",
    "content",
    "subject",
    "predicate",
    "value",
    "confidence",
    "pinned",
    "valid_from",
    "valid_to",
    "superseded_by",
    "scope",
    "scope_id",
    "source",
    "memory_type",
    "last_verified",
    "tags",
    "metadata",
)


def validate_branch_name(name: str) -> str:
    """Validate and return a safe Git-like branch name."""
    cleaned = name.strip()
    if not cleaned or not _BRANCH_NAME_RE.match(cleaned) or ".." in cleaned:
        raise BranchError(
            f"Invalid branch name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._/-]{{0,63}}$ without '..'"
        )
    return cleaned


class BranchManager:
    """Manages isolated memory branches, snapshots, diffs, merges, and rollbacks."""

    def __init__(self, storage: Storage, graph: CausalGraph) -> None:
        self._storage = storage
        self._graph = graph
        self._snap_seq = 0

    def current_branch(self) -> str:
        """Return the currently checked-out branch name."""
        return self._storage.get_kv("current_branch", "main") or "main"

    def list_branches(self) -> list[BranchInfo]:
        """List all memory branches with node/edge counts."""
        current = self.current_branch()
        rows = self._storage.conn.execute(
            """
            SELECT branch, parent_branch, forked_at, description, node_count, edge_count
            FROM v_branch_summary
            ORDER BY CASE WHEN branch = 'main' THEN 0 ELSE 1 END, branch ASC
            """
        ).fetchall()
        return [
            BranchInfo(
                name=str(r["branch"]),
                parent_branch=str(r["parent_branch"]) if r["parent_branch"] is not None else None,
                forked_at=float(r["forked_at"]),
                description=str(r["description"]),
                node_count=int(r["node_count"]),
                edge_count=int(r["edge_count"]),
                is_current=(str(r["branch"]) == current),
            )
            for r in rows
        ]

    def get_branch(self, branch_name: str) -> BranchInfo:
        """Return metadata for a single branch or raise ``BranchError``."""
        self._storage.ensure_branch_exists(branch_name)
        current = self.current_branch()
        row = self._storage.conn.execute(
            """
            SELECT branch, parent_branch, forked_at, description, node_count, edge_count
            FROM v_branch_summary
            WHERE branch = ?
            """,
            (branch_name,),
        ).fetchone()
        if row is None:
            raise BranchError(f"Branch does not exist: {branch_name!r}")
        return BranchInfo(
            name=str(row["branch"]),
            parent_branch=str(row["parent_branch"]) if row["parent_branch"] is not None else None,
            forked_at=float(row["forked_at"]),
            description=str(row["description"]),
            node_count=int(row["node_count"]),
            edge_count=int(row["edge_count"]),
            is_current=(str(row["branch"]) == current),
        )

    def fork(
        self,
        branch_name: str,
        *,
        from_branch: str | None = None,
        description: str = "",
        forked_at: float | None = None,
    ) -> BranchInfo:
        """Create a new isolated memory branch forked from ``from_branch``."""
        target_name = validate_branch_name(branch_name)
        base = from_branch or self.current_branch()
        self._storage.ensure_branch_exists(base)
        if self._storage.branch_exists(target_name):
            raise BranchError(f"Branch already exists: {target_name!r}")

        ts = forked_at if forked_at is not None else now_utc()
        with self._storage.transaction():
            conn = self._storage.conn
            conn.execute(
                """
                INSERT INTO branches(name, parent_branch, forked_at, description)
                VALUES (?, ?, ?, ?)
                """,
                (target_name, base, ts, description),
            )
            conn.execute(
                """
                INSERT INTO nodes(
                    branch, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                )
                SELECT
                    ?, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                FROM nodes
                WHERE branch = ?
                """,
                (target_name, base),
            )
            conn.execute(
                """
                INSERT INTO edges(
                    branch, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                )
                SELECT
                    ?, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                FROM edges
                WHERE branch = ?
                """,
                (target_name, base),
            )
            conn.execute(
                """
                INSERT INTO node_embeddings(branch, node_id, model, vector_json)
                SELECT ?, node_id, model, vector_json
                FROM node_embeddings
                WHERE branch = ?
                """,
                (target_name, base),
            )
            conn.execute(
                """
                INSERT INTO checkpoints(
                    branch, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                )
                SELECT
                    ?, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                FROM checkpoints
                WHERE branch = ?
                """,
                (target_name, base),
            )
        return self.get_branch(target_name)

    def checkout(self, branch_name: str) -> BranchInfo:
        """Switch the active branch pointer to ``branch_name``."""
        self._storage.ensure_branch_exists(branch_name)
        self._storage.set_kv("current_branch", branch_name)
        return self.get_branch(branch_name)

    def delete_branch(self, branch_name: str) -> None:
        """Delete a non-main, non-checked-out branch and its isolated data."""
        if branch_name == "main":
            raise BranchError("Cannot delete the primary 'main' branch")
        self._storage.ensure_branch_exists(branch_name)
        if self.current_branch() == branch_name:
            raise BranchError(
                f"Cannot delete currently checked-out branch {branch_name!r}; checkout another branch first"
            )
        with self._storage.transaction():
            self._storage.conn.execute("DELETE FROM branches WHERE name = ?", (branch_name,))

    def snapshot(
        self,
        *,
        branch: str | None = None,
        label: str = "",
        created_at: float | None = None,
    ) -> SnapshotInfo:
        """Capture an immutable point-in-time snapshot of ``branch`` for safe rollback."""
        target = branch or self.current_branch()
        self._storage.ensure_branch_exists(target)
        ts = created_at if created_at is not None else now_utc()
        self._snap_seq += 1

        conn = self._storage.conn
        node_count = int(
            conn.execute("SELECT COUNT(*) AS c FROM nodes WHERE branch = ?", (target,)).fetchone()[
                "c"
            ]
        )
        edge_count = int(
            conn.execute("SELECT COUNT(*) AS c FROM edges WHERE branch = ?", (target,)).fetchone()[
                "c"
            ]
        )
        existing_snaps = int(conn.execute("SELECT COUNT(*) AS c FROM snapshots").fetchone()["c"])

        seed = canonical_json(
            {
                "branch": target,
                "created_at": ts,
                "label": label,
                "node_count": node_count,
                "edge_count": edge_count,
                "seq": self._snap_seq,
                "existing": existing_snaps,
            }
        )
        snapshot_id = f"snp_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"

        with self._storage.transaction():
            conn.execute(
                """
                INSERT INTO snapshots(snapshot_id, branch, created_at, label)
                VALUES (?, ?, ?, ?)
                """,
                (snapshot_id, target, ts, label),
            )
            conn.execute(
                """
                INSERT INTO snapshot_nodes(
                    snapshot_id, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                )
                SELECT
                    ?, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                FROM nodes
                WHERE branch = ?
                """,
                (snapshot_id, target),
            )
            conn.execute(
                """
                INSERT INTO snapshot_edges(
                    snapshot_id, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                )
                SELECT
                    ?, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                FROM edges
                WHERE branch = ?
                """,
                (snapshot_id, target),
            )
            conn.execute(
                """
                INSERT INTO snapshot_checkpoints(
                    snapshot_id, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                )
                SELECT
                    ?, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                FROM checkpoints
                WHERE branch = ?
                """,
                (snapshot_id, target),
            )

        return SnapshotInfo(
            snapshot_id=snapshot_id,
            branch=target,
            created_at=ts,
            label=label,
            node_count=node_count,
            edge_count=edge_count,
        )

    def list_snapshots(self, *, branch: str | None = None) -> list[SnapshotInfo]:
        """List saved snapshots, optionally filtered to a single branch."""
        conn = self._storage.conn
        if branch is not None:
            rows = conn.execute(
                """
                SELECT
                    s.snapshot_id, s.branch, s.created_at, s.label,
                    (SELECT COUNT(*) FROM snapshot_nodes sn WHERE sn.snapshot_id = s.snapshot_id) AS node_count,
                    (SELECT COUNT(*) FROM snapshot_edges se WHERE se.snapshot_id = s.snapshot_id) AS edge_count
                FROM snapshots s
                WHERE s.branch = ?
                ORDER BY s.created_at DESC, s.snapshot_id ASC
                """,
                (branch,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    s.snapshot_id, s.branch, s.created_at, s.label,
                    (SELECT COUNT(*) FROM snapshot_nodes sn WHERE sn.snapshot_id = s.snapshot_id) AS node_count,
                    (SELECT COUNT(*) FROM snapshot_edges se WHERE se.snapshot_id = s.snapshot_id) AS edge_count
                FROM snapshots s
                ORDER BY s.created_at DESC, s.snapshot_id ASC
                """
            ).fetchall()
        return [
            SnapshotInfo(
                snapshot_id=str(r["snapshot_id"]),
                branch=str(r["branch"]),
                created_at=float(r["created_at"]),
                label=str(r["label"]),
                node_count=int(r["node_count"]),
                edge_count=int(r["edge_count"]),
            )
            for r in rows
        ]

    def rollback(self, snapshot_id: str) -> SnapshotInfo:
        """Atomically restore a branch to the exact state captured in ``snapshot_id``."""
        conn = self._storage.conn
        row = conn.execute(
            """
            SELECT
                s.snapshot_id, s.branch, s.created_at, s.label,
                (SELECT COUNT(*) FROM snapshot_nodes sn WHERE sn.snapshot_id = s.snapshot_id) AS node_count,
                (SELECT COUNT(*) FROM snapshot_edges se WHERE se.snapshot_id = s.snapshot_id) AS edge_count
            FROM snapshots s
            WHERE s.snapshot_id = ?
            """,
            (snapshot_id,),
        ).fetchone()
        if row is None:
            raise BranchError(f"Snapshot does not exist: {snapshot_id!r}")

        target_branch = str(row["branch"])
        with self._storage.transaction():
            if not self._storage.branch_exists(target_branch):
                conn.execute(
                    """
                    INSERT INTO branches(name, parent_branch, forked_at, description)
                    VALUES (?, NULL, ?, 'Restored from snapshot')
                    """,
                    (target_branch, float(row["created_at"])),
                )
            conn.execute("DELETE FROM edges WHERE branch = ?", (target_branch,))
            conn.execute("DELETE FROM nodes WHERE branch = ?", (target_branch,))
            conn.execute("DELETE FROM checkpoints WHERE branch = ?", (target_branch,))
            conn.execute(
                """
                INSERT INTO nodes(
                    branch, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                )
                SELECT
                    ?, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                FROM snapshot_nodes
                WHERE snapshot_id = ?
                """,
                (target_branch, snapshot_id),
            )
            conn.execute(
                """
                INSERT INTO edges(
                    branch, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                )
                SELECT
                    ?, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                FROM snapshot_edges
                WHERE snapshot_id = ?
                """,
                (target_branch, snapshot_id),
            )
            conn.execute(
                """
                INSERT INTO checkpoints(
                    branch, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                )
                SELECT
                    ?, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                FROM snapshot_checkpoints
                WHERE snapshot_id = ?
                """,
                (target_branch, snapshot_id),
            )

        return SnapshotInfo(
            snapshot_id=str(row["snapshot_id"]),
            branch=target_branch,
            created_at=float(row["created_at"]),
            label=str(row["label"]),
            node_count=int(row["node_count"]),
            edge_count=int(row["edge_count"]),
        )

    def diff(self, branch_a: str, branch_b: str) -> BranchDiff:
        """Compute deterministic structural and semantic diff from ``branch_a`` to ``branch_b``."""
        self._storage.ensure_branch_exists(branch_a)
        self._storage.ensure_branch_exists(branch_b)

        nodes_a = {
            n.node_id: n for n in self._storage.list_nodes(branch=branch_a, include_superseded=True)
        }
        nodes_b = {
            n.node_id: n for n in self._storage.list_nodes(branch=branch_b, include_superseded=True)
        }
        edges_a = self._storage.list_edges(branch=branch_a)
        edges_b = self._storage.list_edges(branch=branch_b)

        added_nodes = tuple(
            nodes_b[nid] for nid in sorted(nodes_b.keys() - nodes_a.keys())
        )
        removed_nodes = tuple(
            nodes_a[nid] for nid in sorted(nodes_a.keys() - nodes_b.keys())
        )

        modified_nodes: list[NodeModification] = []
        for nid in sorted(nodes_a.keys() & nodes_b.keys()):
            changed = self._changed_node_fields(nodes_a[nid], nodes_b[nid])
            if changed:
                modified_nodes.append(
                    NodeModification(
                        node_id=nid,
                        changed_fields=changed,
                        in_branch_a=nodes_a[nid],
                        in_branch_b=nodes_b[nid],
                    )
                )

        edges_a_map = {(e.source_id, e.target_id, e.edge_type): e for e in edges_a}
        edges_b_map = {(e.source_id, e.target_id, e.edge_type): e for e in edges_b}

        added_edges = tuple(
            edges_b_map[k]
            for k in sorted(
                edges_b_map.keys() - edges_a_map.keys(),
                key=lambda x: (x[0], x[2].value, x[1]),
            )
        )
        removed_edges = tuple(
            edges_a_map[k]
            for k in sorted(
                edges_a_map.keys() - edges_b_map.keys(),
                key=lambda x: (x[0], x[2].value, x[1]),
            )
        )

        conflicts = self._detect_merge_conflicts(
            source_nodes=nodes_b,
            target_nodes=nodes_a,
            source_edges=edges_b,
            target_edges=edges_a,
        )

        return BranchDiff(
            branch_a=branch_a,
            branch_b=branch_b,
            added_nodes=added_nodes,
            removed_nodes=removed_nodes,
            modified_nodes=tuple(modified_nodes),
            added_edges=added_edges,
            removed_edges=removed_edges,
            potential_conflicts=tuple(conflicts),
        )

    def merge(
        self,
        source: str,
        target: str | None = None,
        *,
        strategy: MergeStrategy | str = MergeStrategy.FAIL_ON_CONFLICT,
        at_time: float | None = None,
    ) -> MergeResult:
        """Merge ``source`` branch into ``target`` branch with conflict detection."""
        target_branch = target or self.current_branch()
        self._storage.ensure_branch_exists(source)
        self._storage.ensure_branch_exists(target_branch)
        if source == target_branch:
            raise BranchError(f"Cannot merge branch {source!r} into itself")

        strat = strategy if isinstance(strategy, MergeStrategy) else MergeStrategy(strategy)
        merge_ts = at_time if at_time is not None else now_utc()

        source_nodes = {
            n.node_id: n for n in self._storage.list_nodes(branch=source, include_superseded=True)
        }
        target_nodes = {
            n.node_id: n
            for n in self._storage.list_nodes(branch=target_branch, include_superseded=True)
        }
        source_edges = self._storage.list_edges(branch=source)
        target_edges = self._storage.list_edges(branch=target_branch)

        conflicts = self._detect_merge_conflicts(
            source_nodes=source_nodes,
            target_nodes=target_nodes,
            source_edges=source_edges,
            target_edges=target_edges,
        )

        # Always reject DAG cycles across strategies; fail on any conflict under FAIL_ON_CONFLICT.
        cycle_conflicts = [c for c in conflicts if c.kind == "causal_cycle"]
        if cycle_conflicts:
            raise MergeConflictError(cycle_conflicts)
        if conflicts and strat == MergeStrategy.FAIL_ON_CONFLICT:
            raise MergeConflictError(conflicts)

        # Capture safety snapshot of target before applying any mutations.
        pre_snap = self.snapshot(
            branch=target_branch,
            label=f"pre-merge:{source}->{target_branch}",
            created_at=merge_ts,
        )

        source_supersedes_pairs = {
            (e.source_id, e.target_id)
            for e in source_edges
            if e.edge_type == EdgeType.SUPERSEDES
        }
        target_edges_keys = {(e.source_id, e.target_id, e.edge_type) for e in target_edges}

        # Decide conflict winners cleanly.
        skip_source_nodes: set[str] = set()
        supersede_target_by_source: list[tuple[str, str, str]] = []  # (target_id, source_id, detail)
        supersede_source_by_target: list[tuple[str, str, str]] = []  # (source_id, target_id, detail)
        overwrite_node_from_source: set[str] = set()

        for conflict in conflicts:
            if conflict.kind == "node_divergence":
                s_node = source_nodes[conflict.source_node_id]
                t_node = target_nodes[conflict.target_node_id]
                if strat == MergeStrategy.THEIRS:
                    overwrite_node_from_source.add(s_node.node_id)
                elif strat == MergeStrategy.OURS:
                    skip_source_nodes.add(s_node.node_id)
                elif strat == MergeStrategy.LATEST_TIMESTAMP:
                    if (s_node.valid_from, s_node.recorded_at, s_node.node_id) > (
                        t_node.valid_from,
                        t_node.recorded_at,
                        t_node.node_id,
                    ):
                        overwrite_node_from_source.add(s_node.node_id)
                    else:
                        skip_source_nodes.add(s_node.node_id)
            elif conflict.kind == "semantic_contradiction":
                s_node = source_nodes[conflict.source_node_id]
                t_node = target_nodes[conflict.target_node_id]
                if strat == MergeStrategy.THEIRS:
                    supersede_target_by_source.append(
                        (t_node.node_id, s_node.node_id, conflict.detail)
                    )
                elif strat == MergeStrategy.OURS:
                    supersede_source_by_target.append(
                        (s_node.node_id, t_node.node_id, conflict.detail)
                    )
                elif strat == MergeStrategy.LATEST_TIMESTAMP:
                    if (s_node.valid_from, s_node.recorded_at, s_node.node_id) >= (
                        t_node.valid_from,
                        t_node.recorded_at,
                        t_node.node_id,
                    ):
                        supersede_target_by_source.append(
                            (t_node.node_id, s_node.node_id, conflict.detail)
                        )
                    else:
                        supersede_source_by_target.append(
                            (s_node.node_id, t_node.node_id, conflict.detail)
                        )

        merged_nodes_count = 0
        merged_edges_count = 0
        superseded_ids: list[str] = []

        with self._storage.transaction():
            # 1. Insert new nodes from source and apply clean fast-forward validity updates.
            for nid in sorted(source_nodes.keys()):
                if nid in skip_source_nodes:
                    continue
                s_node = source_nodes[nid]
                if nid not in target_nodes:
                    self._storage.insert_node(self._rebind_branch(s_node, target_branch))
                    merged_nodes_count += 1
                elif nid in overwrite_node_from_source:
                    self._storage.insert_node(self._rebind_branch(s_node, target_branch))
                    merged_nodes_count += 1
                else:
                    # Fast-forward supersession: source superseded a shared untouched target node.
                    t_node = target_nodes[nid]
                    if (
                        t_node.valid_to is None
                        and s_node.valid_to is not None
                        and s_node.superseded_by is not None
                        and (s_node.superseded_by, nid) in source_supersedes_pairs
                        and s_node.superseded_by not in skip_source_nodes
                    ):
                        self._storage.update_node_validity(
                            nid,
                            branch=target_branch,
                            valid_to=s_node.valid_to,
                            superseded_by=s_node.superseded_by,
                        )
                        superseded_ids.append(nid)

            # 2. Import edges from source whose endpoints exist in target.
            present_target_ids = {
                n.node_id
                for n in self._storage.list_nodes(branch=target_branch, include_superseded=True)
            }
            for edge in source_edges:
                key = (edge.source_id, edge.target_id, edge.edge_type)
                if key in target_edges_keys:
                    continue
                if edge.source_id not in present_target_ids or edge.target_id not in present_target_ids:
                    continue
                self._graph.link(
                    edge.source_id,
                    edge.target_id,
                    edge.edge_type,
                    branch=target_branch,
                    weight=edge.weight,
                    recorded_at=edge.recorded_at,
                    metadata=edge.metadata,
                )
                target_edges_keys.add(key)
                merged_edges_count += 1

            # 3. Apply semantic conflict resolutions (preserving audit history via supersession).
            for target_nid, source_nid, detail in supersede_target_by_source:
                self._graph.supersede_belief(
                    target_nid,
                    source_nid,
                    branch=target_branch,
                    at_time=merge_ts,
                    record_contradiction=True,
                    reason=f"merge({strat.value}): {detail}",
                )
                superseded_ids.append(target_nid)
                merged_edges_count += 2

            for source_nid, target_nid, detail in supersede_source_by_target:
                if source_nid in present_target_ids:
                    self._graph.supersede_belief(
                        source_nid,
                        target_nid,
                        branch=target_branch,
                        at_time=merge_ts,
                        record_contradiction=True,
                        reason=f"merge({strat.value}): {detail}",
                    )
                    superseded_ids.append(source_nid)
                    merged_edges_count += 2

            # 4. Copy non-conflicting checkpoints from source branch into target branch.
            self._storage.conn.execute(
                """
                INSERT OR IGNORE INTO checkpoints(
                    branch, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                )
                SELECT
                    ?, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                FROM checkpoints
                WHERE branch = ?
                """,
                (target_branch, source),
            )

        return MergeResult(
            source=source,
            target=target_branch,
            strategy=strat,
            pre_merge_snapshot_id=pre_snap.snapshot_id,
            merged_nodes=merged_nodes_count,
            merged_edges=merged_edges_count,
            superseded_nodes=tuple(sorted(set(superseded_ids))),
            resolved_conflicts=tuple(conflicts),
        )

    def _detect_merge_conflicts(
        self,
        *,
        source_nodes: dict[str, MemoryNode],
        target_nodes: dict[str, MemoryNode],
        source_edges: Sequence[CausalEdge],
        target_edges: Sequence[CausalEdge],
    ) -> list[MergeConflict]:
        conflicts: list[MergeConflict] = []
        source_supersedes = {
            (e.source_id, e.target_id)
            for e in source_edges
            if e.edge_type == EdgeType.SUPERSEDES
        }
        target_supersedes = {
            (e.source_id, e.target_id)
            for e in target_edges
            if e.edge_type == EdgeType.SUPERSEDES
        }

        # 1. Node-level content/value divergence on identical node_id.
        for nid in sorted(source_nodes.keys() & target_nodes.keys()):
            s_node = source_nodes[nid]
            t_node = target_nodes[nid]
            changed = self._changed_node_fields(t_node, s_node)
            if not changed:
                continue
            # Supersession updates only valid_to / superseded_by; competing active successors
            # are detected below as semantic_contradiction conflicts without double-reporting.
            only_validity = set(changed) <= {"valid_to", "superseded_by"}
            if only_validity:
                continue
            conflicts.append(
                MergeConflict(
                    kind="node_divergence",
                    subject=s_node.subject,
                    predicate=s_node.predicate,
                    source_node_id=s_node.node_id,
                    target_node_id=t_node.node_id,
                    detail=f"node {nid} diverged on fields: {', '.join(changed)}",
                )
            )

        # 2. Contradicting active semantic beliefs between source and target.
        active_source_sem = [
            n
            for n in sorted(source_nodes.values(), key=lambda x: x.node_id)
            if n.layer == MemoryLayer.SEMANTIC and n.valid_to is None
        ]
        active_target_sem = [
            n
            for n in sorted(target_nodes.values(), key=lambda x: x.node_id)
            if n.layer == MemoryLayer.SEMANTIC and n.valid_to is None
        ]
        seen_pairs: set[tuple[str, str]] = set()
        for s_node in active_source_sem:
            for t_node in active_target_sem:
                if s_node.node_id == t_node.node_id:
                    continue
                # If source explicitly superseded t_node (clean linear evolution), not a conflict.
                if (s_node.node_id, t_node.node_id) in source_supersedes:
                    continue
                if (t_node.node_id, s_node.node_id) in target_supersedes:
                    continue
                is_contra, reason = beliefs_contradict(t_node, s_node)
                if is_contra:
                    pair = (s_node.node_id, t_node.node_id)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        conflicts.append(
                            MergeConflict(
                                kind="semantic_contradiction",
                                subject=s_node.subject,
                                predicate=s_node.predicate or t_node.predicate,
                                source_node_id=s_node.node_id,
                                target_node_id=t_node.node_id,
                                detail=reason,
                            )
                        )

        # 3. Check if union of DAG edges introduces a cycle.
        dag_adj: dict[str, set[str]] = {}
        for edge in [*target_edges, *source_edges]:
            if edge.edge_type in DAG_EDGE_TYPES:
                dag_adj.setdefault(edge.source_id, set()).add(edge.target_id)
        cycle_nodes = self._find_cycle_in_adj(dag_adj)
        if cycle_nodes is not None:
            conflicts.append(
                MergeConflict(
                    kind="causal_cycle",
                    subject="",
                    predicate="",
                    source_node_id=cycle_nodes[0],
                    target_node_id=cycle_nodes[-2] if len(cycle_nodes) >= 2 else cycle_nodes[0],
                    detail=f"merging edges would create causal cycle: {' -> '.join(cycle_nodes)}",
                )
            )

        return conflicts

    @staticmethod
    def _find_cycle_in_adj(adj: dict[str, set[str]]) -> list[str] | None:
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        stack: list[str] = []

        def _dfs(node: str) -> list[str] | None:
            state[node] = 1
            stack.append(node)
            for nxt in sorted(adj.get(node, ())):
                st = state.get(nxt, 0)
                if st == 1:
                    idx = stack.index(nxt)
                    return [*stack[idx:], nxt]
                if st == 0:
                    res = _dfs(nxt)
                    if res is not None:
                        return res
            stack.pop()
            state[node] = 2
            return None

        for nid in sorted(adj.keys()):
            if state.get(nid, 0) == 0:
                cycle = _dfs(nid)
                if cycle is not None:
                    return cycle
        return None

    @staticmethod
    def _changed_node_fields(a: MemoryNode, b: MemoryNode) -> tuple[str, ...]:
        changed: list[str] = []
        for field_name in _NODE_COMPARE_FIELDS:
            va = getattr(a, field_name)
            vb = getattr(b, field_name)
            if field_name == "metadata":
                if json.dumps(va, sort_keys=True) != json.dumps(vb, sort_keys=True):
                    changed.append(field_name)
            elif va != vb:
                changed.append(field_name)
        return tuple(changed)

    @staticmethod
    def _rebind_branch(node: MemoryNode, branch: str) -> MemoryNode:
        return MemoryNode(
            node_id=node.node_id,
            layer=node.layer,
            content=node.content,
            branch=branch,
            subject=node.subject,
            predicate=node.predicate,
            value=node.value,
            confidence=node.confidence,
            pinned=node.pinned,
            token_count=node.token_count,
            valid_from=node.valid_from,
            valid_to=node.valid_to,
            recorded_at=node.recorded_at,
            tags=node.tags,
            metadata=dict(node.metadata),
            content_hash=node.content_hash,
            superseded_by=node.superseded_by,
            scope=node.scope,
            scope_id=node.scope_id,
            source=node.source,
            memory_type=node.memory_type,
            last_verified=node.last_verified,
        )
