"""High-level Episodag memory client combining storage, causal DAG, compiler, and branching."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from episodag.branching import BranchManager
from episodag.compiler import ContextCompiler, PackingMode
from episodag.graph import CAUSAL_CHAIN_EDGE_TYPES, CausalGraph
from episodag.handoff import HandoffEngine
from episodag.models import (
    BranchDiff,
    BranchInfo,
    BudgetMode,
    CausalEdge,
    Checkpoint,
    ContextBundle,
    DefaultTokenizer,
    EdgeType,
    Embedder,
    Explanation,
    ForgetResult,
    GCReport,
    HandoffFormat,
    HandoffPacket,
    MemoryLayer,
    MemoryNode,
    MergeResult,
    MergeStrategy,
    QueryExplanation,
    ResumePacket,
    SnapshotInfo,
    StoreStats,
    SubjectHistory,
    Tokenizer,
    compute_content_hash,
    compute_node_id,
    now_utc,
    parse_timestamp,
)
from episodag.scoring import HybridScorer, ScoringConfig
from episodag.storage import Storage

TimestampInput = float | int | str | datetime | None


class Episodag:
    """Local-first deterministic causal-episodic memory engine and context compiler."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        tokenizer: Tokenizer | None = None,
        embedder: Embedder | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> None:
        self.tokenizer: Tokenizer = tokenizer or DefaultTokenizer()
        self.embedder: Embedder | None = embedder
        self.storage = Storage(db_path)
        self.graph = CausalGraph(self.storage)
        self.scorer = HybridScorer(
            self.storage,
            self.graph,
            embedder=embedder,
            config=scoring_config,
        )
        self.compiler = ContextCompiler(
            self.storage,
            self.graph,
            self.scorer,
            tokenizer=self.tokenizer,
        )
        self.branches = BranchManager(self.storage, self.graph)
        self.handoffs = HandoffEngine(
            self.storage,
            self.graph,
            self.compiler,
            tokenizer=self.tokenizer,
            ingest_fn=self.ingest,
        )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.storage.close()

    def __enter__(self) -> Episodag:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_branch(self, branch: str | None) -> str:
        return branch if branch is not None else self.branches.current_branch()

    def ingest(
        self,
        content: str,
        *,
        layer: MemoryLayer | str = MemoryLayer.EPISODIC,
        branch: str | None = None,
        subject: str = "",
        predicate: str = "",
        value: str = "",
        confidence: float = 1.0,
        pinned: bool = False,
        valid_from: TimestampInput = None,
        valid_to: TimestampInput = None,
        recorded_at: TimestampInput = None,
        tags: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
        node_id: str | None = None,
        caused_by: Sequence[str] = (),
        derived_from: Sequence[str] = (),
        supports: Sequence[str] = (),
        auto_supersede: bool = True,
    ) -> MemoryNode:
        """Ingest a memory node into working, episodic, or bi-temporal semantic storage."""
        if not content or not content.strip():
            raise ValueError("Memory content must be non-empty")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {confidence}")

        layer_enum = layer if isinstance(layer, MemoryLayer) else MemoryLayer(layer)
        target_branch = self._resolve_branch(branch)
        self.storage.ensure_branch_exists(target_branch)

        rec_ts = parse_timestamp(recorded_at)
        if rec_ts is None:
            rec_ts = now_utc()
        vf_ts = parse_timestamp(valid_from)
        if vf_ts is None:
            vf_ts = rec_ts
        vt_ts = parse_timestamp(valid_to)
        if vt_ts is not None and vt_ts < vf_ts:
            raise ValueError("valid_to cannot be earlier than valid_from")

        clean_tags = tuple(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
        c_hash = compute_content_hash(layer_enum, content, subject, predicate, value)
        resolved_id = node_id or compute_node_id(
            layer_enum,
            content,
            subject,
            predicate,
            value,
            valid_from=vf_ts,
            recorded_at=rec_ts,
        )
        token_count = max(1, int(self.tokenizer.count_tokens(content)))

        node = MemoryNode(
            node_id=resolved_id,
            layer=layer_enum,
            content=content.strip(),
            branch=target_branch,
            subject=subject.strip(),
            predicate=predicate.strip(),
            value=value.strip(),
            confidence=float(confidence),
            pinned=bool(pinned),
            token_count=token_count,
            valid_from=vf_ts,
            valid_to=vt_ts,
            recorded_at=rec_ts,
            tags=clean_tags,
            metadata=dict(metadata) if metadata else {},
            content_hash=c_hash,
            superseded_by=None,
        )

        with self.storage.transaction():
            self.storage.insert_node(node)
            for cause_id in caused_by:
                self.graph.link(
                    node.node_id,
                    cause_id,
                    EdgeType.CAUSED_BY,
                    branch=target_branch,
                    recorded_at=rec_ts,
                )
            for src_id in derived_from:
                self.graph.link(
                    node.node_id,
                    src_id,
                    EdgeType.DERIVED_FROM,
                    branch=target_branch,
                    recorded_at=rec_ts,
                )
            for target_id in supports:
                self.graph.link(
                    node.node_id,
                    target_id,
                    EdgeType.SUPPORTS,
                    branch=target_branch,
                    recorded_at=rec_ts,
                )
            if layer_enum == MemoryLayer.SEMANTIC and node.subject and node.valid_to is None:
                self.graph.reconcile_belief(node, auto_supersede=auto_supersede)

        return node

    def add_working(self, content: str, **kwargs: Any) -> MemoryNode:
        """Convenience helper to ingest a node into the working scratchpad layer."""
        return self.ingest(content, layer=MemoryLayer.WORKING, **kwargs)

    def add_episode(self, content: str, **kwargs: Any) -> MemoryNode:
        """Convenience helper to append an event into the episodic log layer."""
        return self.ingest(content, layer=MemoryLayer.EPISODIC, **kwargs)

    def add_belief(
        self,
        content: str,
        *,
        subject: str = "",
        predicate: str = "",
        value: str = "",
        **kwargs: Any,
    ) -> MemoryNode:
        """Convenience helper to store a bi-temporal semantic belief node."""
        return self.ingest(
            content,
            layer=MemoryLayer.SEMANTIC,
            subject=subject,
            predicate=predicate,
            value=value,
            **kwargs,
        )

    def ingest_batch(
        self,
        records: Sequence[dict[str, Any]],
        *,
        branch: str | None = None,
        auto_supersede: bool = False,
    ) -> list[MemoryNode]:
        """Bulk-ingest memory nodes inside a single SQLite transaction."""
        if not records:
            return []
        target_branch = self._resolve_branch(branch)
        self.storage.ensure_branch_exists(target_branch)

        base_ts = now_utc()
        nodes: list[MemoryNode] = []
        for idx, rec in enumerate(records):
            content = str(rec["content"]).strip()
            if not content:
                raise ValueError(f"Record at index {idx} has empty content")
            layer_raw = rec.get("layer", MemoryLayer.EPISODIC)
            layer_enum = (
                layer_raw if isinstance(layer_raw, MemoryLayer) else MemoryLayer(str(layer_raw))
            )
            subject = str(rec.get("subject", "")).strip()
            predicate = str(rec.get("predicate", "")).strip()
            value = str(rec.get("value", "")).strip()
            confidence = float(rec.get("confidence", 1.0))
            pinned = bool(rec.get("pinned", False))
            rec_ts = parse_timestamp(rec.get("recorded_at"))
            if rec_ts is None:
                rec_ts = round(base_ts + idx * 1e-6, 6)
            vf_ts = parse_timestamp(rec.get("valid_from"))
            if vf_ts is None:
                vf_ts = rec_ts
            vt_ts = parse_timestamp(rec.get("valid_to"))
            tags_raw = rec.get("tags", ())
            clean_tags = tuple(dict.fromkeys(str(t).strip() for t in tags_raw if str(t).strip()))
            meta = dict(rec.get("metadata", {}))
            c_hash = compute_content_hash(layer_enum, content, subject, predicate, value)
            nid = rec.get("node_id") or compute_node_id(
                layer_enum,
                content,
                subject,
                predicate,
                value,
                valid_from=vf_ts,
                recorded_at=rec_ts,
                salt=str(idx),
            )
            token_count = max(1, int(self.tokenizer.count_tokens(content)))
            nodes.append(
                MemoryNode(
                    node_id=str(nid),
                    layer=layer_enum,
                    content=content,
                    branch=str(rec.get("branch", target_branch)),
                    subject=subject,
                    predicate=predicate,
                    value=value,
                    confidence=confidence,
                    pinned=pinned,
                    token_count=token_count,
                    valid_from=vf_ts,
                    valid_to=vt_ts,
                    recorded_at=rec_ts,
                    tags=clean_tags,
                    metadata=meta,
                    content_hash=c_hash,
                    superseded_by=rec.get("superseded_by"),
                )
            )

        with self.storage.transaction():
            self.storage.insert_nodes_batch(nodes)
            if auto_supersede:
                for node in nodes:
                    if node.layer == MemoryLayer.SEMANTIC and node.subject and node.valid_to is None:
                        self.graph.reconcile_belief(node, auto_supersede=True)
        return nodes

    def get(self, node_id: str, *, branch: str | None = None) -> MemoryNode | None:
        """Fetch a single memory node by ID on ``branch`` (defaults to active branch)."""
        return self.storage.get_node(node_id, branch=self._resolve_branch(branch))

    def list_nodes(
        self,
        *,
        branch: str | None = None,
        layer: MemoryLayer | str | None = None,
        as_of: TimestampInput = None,
        recorded_as_of: TimestampInput = None,
        include_superseded: bool = False,
        subject: str | None = None,
        predicate: str | None = None,
        pinned_only: bool = False,
        limit: int | None = None,
    ) -> list[MemoryNode]:
        """List memory nodes on a branch with optional bi-temporal filtering."""
        layer_enum = (
            None
            if layer is None
            else (layer if isinstance(layer, MemoryLayer) else MemoryLayer(layer))
        )
        return self.storage.list_nodes(
            branch=self._resolve_branch(branch),
            layer=layer_enum,
            as_of=parse_timestamp(as_of),
            recorded_as_of=parse_timestamp(recorded_as_of),
            include_superseded=include_superseded,
            subject=subject,
            predicate=predicate,
            pinned_only=pinned_only,
            limit=limit,
        )

    def link(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType | str,
        *,
        branch: str | None = None,
        weight: float = 1.0,
        recorded_at: TimestampInput = None,
        metadata: dict[str, Any] | None = None,
    ) -> CausalEdge:
        """Create a typed causal edge ``source_id -> target_id`` on ``branch``."""
        return self.graph.link(
            source_id,
            target_id,
            edge_type,
            branch=self._resolve_branch(branch),
            weight=weight,
            recorded_at=parse_timestamp(recorded_at),
            metadata=metadata,
        )

    def ancestors(
        self,
        node_id: str,
        *,
        branch: str | None = None,
        max_depth: int | None = None,
    ) -> list[MemoryNode]:
        """Return causal ancestors of ``node_id``."""
        return self.graph.ancestors(
            node_id,
            branch=self._resolve_branch(branch),
            max_depth=max_depth,
        )

    def descendants(
        self,
        node_id: str,
        *,
        branch: str | None = None,
        max_depth: int | None = None,
    ) -> list[MemoryNode]:
        """Return causal descendants of ``node_id``."""
        return self.graph.descendants(
            node_id,
            branch=self._resolve_branch(branch),
            max_depth=max_depth,
        )

    def explain(
        self,
        node_id: str,
        *,
        branch: str | None = None,
        as_of: TimestampInput = None,
        max_depth: int = 12,
    ) -> Explanation:
        """Return minimal causal provenance chain and supporting/contradicting evidence."""
        return self.graph.explain(
            node_id,
            branch=self._resolve_branch(branch),
            as_of=parse_timestamp(as_of),
            max_depth=max_depth,
        )

    def explain_query(
        self,
        query: str,
        *,
        max_tokens: int = 2048,
        branch: str | None = None,
        project: str | None = None,
        as_of: TimestampInput = None,
        recorded_as_of: TimestampInput = None,
        include_causal_deps: bool = True,
        max_causal_depth: int = 2,
        min_score: float = 0.0,
        layers: Sequence[MemoryLayer | str] | None = None,
        packing: PackingMode = "knapsack",
        budget_mode: BudgetMode = "exact",
        audit_other_branches: bool = True,
        scoring_config: ScoringConfig | None = None,
    ) -> QueryExplanation:
        """Explain why each memory was selected or excluded for a natural-language query."""
        return self.compiler.explain_query(
            query,
            max_tokens=max_tokens,
            branch=self._resolve_branch(branch),
            project=project,
            as_of=parse_timestamp(as_of),
            recorded_as_of=parse_timestamp(recorded_as_of),
            include_causal_deps=include_causal_deps,
            max_causal_depth=max_causal_depth,
            min_score=min_score,
            layers=layers,
            packing=packing,
            budget_mode=budget_mode,
            audit_other_branches=audit_other_branches,
            scoring_config=scoring_config,
        )

    def compile(
        self,
        query: str,
        *,
        max_tokens: int = 2048,
        branch: str | None = None,
        project: str | None = None,
        as_of: TimestampInput = None,
        recorded_as_of: TimestampInput = None,
        include_causal_deps: bool = True,
        max_causal_depth: int = 2,
        min_score: float = 0.0,
        layers: Sequence[MemoryLayer | str] | None = None,
        packing: PackingMode = "knapsack",
        budget_mode: BudgetMode = "exact",
        audit_other_branches: bool = True,
        scoring_config: ScoringConfig | None = None,
    ) -> ContextBundle:
        """Compile a deterministic token-bounded context bundle and provenance receipt."""
        return self.compiler.compile(
            query,
            max_tokens=max_tokens,
            branch=self._resolve_branch(branch),
            project=project,
            as_of=parse_timestamp(as_of),
            recorded_as_of=parse_timestamp(recorded_as_of),
            include_causal_deps=include_causal_deps,
            max_causal_depth=max_causal_depth,
            min_score=min_score,
            layers=layers,
            packing=packing,
            budget_mode=budget_mode,
            audit_other_branches=audit_other_branches,
            scoring_config=scoring_config,
        )

    # ---- High-level v0.6.0 cross-agent workflow methods ----

    def remember(
        self,
        content: str,
        *,
        project: str = "",
        scope: str = "",
        kind: str = "",
        layer: MemoryLayer | str | None = None,
        branch: str | None = None,
        subject: str = "",
        predicate: str = "",
        value: str = "",
        confidence: float = 1.0,
        pinned: bool = False,
        agent: str = "",
        source: str = "",
        files: Sequence[str] = (),
        tags: Sequence[str] = (),
        valid_from: TimestampInput = None,
        valid_to: TimestampInput = None,
        recorded_at: TimestampInput = None,
        node_id: str | None = None,
        caused_by: Sequence[str] = (),
        derived_from: Sequence[str] = (),
        supports: Sequence[str] = (),
        auto_supersede: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryNode:
        """Save a memory with ergonomic layer inference, project/scope routing, and provenance."""
        return self.handoffs.remember(
            content,
            project=project,
            scope=scope,
            kind=kind,
            layer=layer,
            branch=self._resolve_branch(branch),
            subject=subject,
            predicate=predicate,
            value=value,
            confidence=confidence,
            pinned=pinned,
            agent=agent,
            source=source,
            files=files,
            tags=tags,
            valid_from=parse_timestamp(valid_from),
            valid_to=parse_timestamp(valid_to),
            recorded_at=parse_timestamp(recorded_at),
            node_id=node_id,
            caused_by=caused_by,
            derived_from=derived_from,
            supports=supports,
            auto_supersede=auto_supersede,
            metadata=metadata,
        )

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        max_tokens: int = 1024,
        branch: str | None = None,
        as_of: TimestampInput = None,
        recorded_as_of: TimestampInput = None,
        include_causal_deps: bool = True,
        max_causal_depth: int = 2,
        min_score: float = 0.0,
        layers: Sequence[MemoryLayer | str] | None = None,
        packing: PackingMode = "knapsack",
        budget_mode: BudgetMode = "exact",
        audit_other_branches: bool = True,
        scoring_config: ScoringConfig | None = None,
    ) -> ContextBundle:
        """Retrieve and compile a deterministic token-bounded context bundle for a query."""
        return self.handoffs.recall(
            query,
            project=project,
            max_tokens=max_tokens,
            branch=self._resolve_branch(branch),
            as_of=parse_timestamp(as_of),
            recorded_as_of=parse_timestamp(recorded_as_of),
            include_causal_deps=include_causal_deps,
            max_causal_depth=max_causal_depth,
            min_score=min_score,
            layers=layers,
            packing=packing,
            budget_mode=budget_mode,
            audit_other_branches=audit_other_branches,
            scoring_config=scoring_config,
        )

    def forget(
        self,
        node_id: str | None = None,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        branch: str | None = None,
        hard: bool = False,
        force: bool = False,
        reason: str = "",
        as_of: TimestampInput = None,
    ) -> ForgetResult:
        """Soft-close (default) or hard-prune targeted memory node(s) safely."""
        return self.handoffs.forget(
            node_id,
            subject=subject,
            predicate=predicate,
            branch=self._resolve_branch(branch),
            hard=hard,
            force=force,
            reason=reason,
            as_of=parse_timestamp(as_of),
        )

    def checkpoint(
        self,
        *,
        project: str = "",
        goal: str = "",
        completed_tasks: Sequence[str] = (),
        pending_tasks: Sequence[str] = (),
        known_issues: Sequence[str] = (),
        failed_attempts: Sequence[str] = (),
        relevant_files: Sequence[str] = (),
        next_steps: Sequence[str] = (),
        summary: str = "",
        agent: str = "",
        branch: str | None = None,
        created_at: TimestampInput = None,
        checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        record_node: bool = True,
    ) -> Checkpoint:
        """Snapshot current working goal, progress, open issues, and next steps."""
        return self.handoffs.checkpoint(
            project=project,
            goal=goal,
            completed_tasks=completed_tasks,
            pending_tasks=pending_tasks,
            known_issues=known_issues,
            failed_attempts=failed_attempts,
            relevant_files=relevant_files,
            next_steps=next_steps,
            summary=summary,
            agent=agent,
            branch=self._resolve_branch(branch),
            created_at=parse_timestamp(created_at),
            checkpoint_id=checkpoint_id,
            metadata=metadata,
            record_node=record_node,
        )

    def get_checkpoint(
        self,
        checkpoint_id: str,
        *,
        branch: str | None = None,
    ) -> Checkpoint | None:
        """Fetch a saved checkpoint by ID on ``branch``."""
        return self.storage.get_checkpoint(checkpoint_id, branch=self._resolve_branch(branch))

    def list_checkpoints(
        self,
        *,
        project: str | None = None,
        branch: str | None = None,
        limit: int | None = None,
    ) -> list[Checkpoint]:
        """List saved working-state checkpoints on ``branch`` (most recent first)."""
        return self.storage.list_checkpoints(
            branch=self._resolve_branch(branch),
            project=project,
            limit=limit,
        )

    def handoff(
        self,
        *,
        project: str = "",
        branch: str | None = None,
        from_agent: str = "",
        to_agent: str = "",
        checkpoint_id: str | None = None,
        max_tokens: int = 1024,
        as_of: TimestampInput = None,
        budget_mode: BudgetMode = "exact",
        output_format: HandoffFormat = "yaml",
    ) -> HandoffPacket:
        """Generate a deterministic, token-bounded cross-agent handoff dossier."""
        return self.handoffs.handoff(
            project=project,
            branch=self._resolve_branch(branch),
            from_agent=from_agent,
            to_agent=to_agent,
            checkpoint_id=checkpoint_id,
            max_tokens=max_tokens,
            as_of=parse_timestamp(as_of),
            budget_mode=budget_mode,
            output_format=output_format,
        )

    def resume(
        self,
        *,
        project: str = "",
        query: str = "",
        branch: str | None = None,
        agent: str = "",
        checkpoint_id: str | None = None,
        max_tokens: int = 1024,
        as_of: TimestampInput = None,
        budget_mode: BudgetMode = "exact",
        packing: PackingMode = "knapsack",
        output_format: HandoffFormat = "yaml",
    ) -> ResumePacket:
        """Restore the latest checkpoint + relevant durable project/global context."""
        return self.handoffs.resume(
            project=project,
            query=query,
            branch=self._resolve_branch(branch),
            agent=agent,
            checkpoint_id=checkpoint_id,
            max_tokens=max_tokens,
            as_of=parse_timestamp(as_of),
            budget_mode=budget_mode,
            packing=packing,
            output_format=output_format,
        )

    def history(
        self,
        subject: str,
        *,
        predicate: str | None = None,
        branch: str | None = None,
        as_of: TimestampInput = None,
        limit: int | None = None,
    ) -> SubjectHistory:
        """Inspect chronological bi-temporal belief evolution and supersession history."""
        return self.handoffs.history(
            subject,
            predicate=predicate,
            branch=self._resolve_branch(branch),
            as_of=parse_timestamp(as_of),
            limit=limit,
        )

    def current_branch(self) -> str:
        return self.branches.current_branch()

    def list_branches(self) -> list[BranchInfo]:
        return self.branches.list_branches()

    def fork(
        self,
        branch_name: str,
        *,
        from_branch: str | None = None,
        description: str = "",
        forked_at: TimestampInput = None,
    ) -> BranchInfo:
        return self.branches.fork(
            branch_name,
            from_branch=from_branch,
            description=description,
            forked_at=parse_timestamp(forked_at),
        )

    def checkout(self, branch_name: str) -> BranchInfo:
        return self.branches.checkout(branch_name)

    def delete_branch(self, branch_name: str) -> None:
        self.branches.delete_branch(branch_name)

    def snapshot(
        self,
        *,
        branch: str | None = None,
        label: str = "",
        created_at: TimestampInput = None,
    ) -> SnapshotInfo:
        return self.branches.snapshot(
            branch=branch,
            label=label,
            created_at=parse_timestamp(created_at),
        )

    def list_snapshots(self, *, branch: str | None = None) -> list[SnapshotInfo]:
        return self.branches.list_snapshots(branch=branch)

    def rollback(self, snapshot_id: str) -> SnapshotInfo:
        return self.branches.rollback(snapshot_id)

    def diff(self, branch_a: str, branch_b: str) -> BranchDiff:
        return self.branches.diff(branch_a, branch_b)

    def merge(
        self,
        source: str,
        target: str | None = None,
        *,
        strategy: MergeStrategy | str = MergeStrategy.FAIL_ON_CONFLICT,
        at_time: TimestampInput = None,
    ) -> MergeResult:
        return self.branches.merge(
            source,
            target=target,
            strategy=strategy,
            at_time=parse_timestamp(at_time),
        )

    def gc(
        self,
        *,
        branch: str | None = None,
        prune_superseded: bool = False,
        prune_working: bool = False,
        older_than_days: float | None = None,
        as_of: TimestampInput = None,
        preserve_causal_ancestors: bool = True,
        dry_run: bool = False,
        vacuum: bool = False,
    ) -> GCReport:
        """Garbage-collect expired working scratchpad or superseded beliefs safely."""
        target_branch = self._resolve_branch(branch)
        self.storage.ensure_branch_exists(target_branch)

        now_ts = parse_timestamp(as_of)
        if now_ts is None:
            now_ts = now_utc()
        cutoff = now_ts - (older_than_days * 86400.0) if older_than_days is not None else None

        if not prune_superseded and not prune_working:
            prune_superseded = True
            prune_working = True

        all_nodes = self.storage.list_nodes(branch=target_branch, include_superseded=True)
        candidate_ids: set[str] = set()
        for node in all_nodes:
            if node.pinned:
                continue
            if prune_superseded and node.valid_to is not None:
                if cutoff is None or node.valid_to <= cutoff:
                    candidate_ids.add(node.node_id)
            if prune_working and node.layer == MemoryLayer.WORKING:
                if cutoff is None or node.recorded_at <= cutoff:
                    candidate_ids.add(node.node_id)

        preserved = 0
        if preserve_causal_ancestors and candidate_ids:
            surviving_active_ids = [
                n.node_id
                for n in all_nodes
                if n.valid_to is None and n.node_id not in candidate_ids
            ]
            protected: set[str] = set()
            for active_id in surviving_active_ids:
                anc = self.graph.ancestor_distances(
                    active_id,
                    branch=target_branch,
                    edge_types=CAUSAL_CHAIN_EDGE_TYPES,
                )
                protected.update(anc.keys())
            kept = candidate_ids & protected
            preserved = len(kept)
            candidate_ids -= kept

        ordered_prune = tuple(sorted(candidate_ids))
        if dry_run:
            incident_edges = len(
                self.storage.get_edges_incident(ordered_prune, branch=target_branch)
            )
            return GCReport(
                branch=target_branch,
                dry_run=True,
                pruned_nodes=ordered_prune,
                pruned_edges=incident_edges,
                preserved_causal_ancestors=preserved,
                vacuumed=False,
            )

        _, pruned_edges = self.storage.delete_nodes(ordered_prune, branch=target_branch)
        vacuumed = self.storage.optimize(vacuum=vacuum)
        return GCReport(
            branch=target_branch,
            dry_run=False,
            pruned_nodes=ordered_prune,
            pruned_edges=pruned_edges,
            preserved_causal_ancestors=preserved,
            vacuumed=vacuumed,
        )

    def stats(self, *, branch: str | None = None) -> StoreStats:
        """Return aggregate storage, layer, edge, and branch telemetry."""
        return self.storage.stats(branch=branch)
