"""Cross-agent memory workflows: remember, recall, forget, checkpoint, handoff, resume, history."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import hashlib
from typing import Any

from episodag.compiler import ContextCompiler, PackingMode
from episodag.graph import CAUSAL_CHAIN_EDGE_TYPES, CausalGraph
from episodag.models import (
    BudgetMode,
    Checkpoint,
    ContextBundle,
    DefaultTokenizer,
    EdgeType,
    ForgetResult,
    HandoffDecision,
    HandoffFormat,
    HandoffPacket,
    HistoryEntry,
    HistoryStatus,
    MemoryLayer,
    MemoryNode,
    MemoryScope,
    MemorySource,
    MemoryType,
    NodeNotFoundError,
    ResumePacket,
    ScopeContext,
    SubjectHistory,
    Tokenizer,
    canonical_json,
    compute_checkpoint_id,
    extract_node_project,
    infer_memory_type,
    node_belongs_to_project,
    now_utc,
    parse_memory_scope,
    parse_memory_source,
    resolve_tokenizer_info,
)
from episodag.scoring import ScoringConfig
from episodag.storage import Storage

VALID_SCOPES: frozenset[str] = frozenset({"global", "workspace", "project", "session"})

_SEMANTIC_KINDS: frozenset[str] = frozenset(
    {"decision", "architecture_decision", "preference", "fact", "constraint", "invariant", "policy"}
)
_WORKING_KINDS: frozenset[str] = frozenset(
    {"task", "pending_task", "next_step", "wip", "scratchpad", "goal"}
)

_ISSUE_TOKENS: frozenset[str] = frozenset({"issue", "bug", "known_issue", "known-issue", "blocker"})
_FAILURE_TOKENS: frozenset[str] = frozenset(
    {"failure", "failed_attempt", "failed-attempt", "rejected", "dead_end", "dead-end"}
)
_COMPLETED_TOKENS: frozenset[str] = frozenset(
    {"completed_task", "completed-task", "completed", "done"}
)
_PENDING_TOKENS: frozenset[str] = frozenset({"pending_task", "pending-task", "todo", "task"})
_NEXT_STEP_TOKENS: frozenset[str] = frozenset({"next_step", "next-step", "followup", "follow-up"})
_PREFERENCE_TOKENS: frozenset[str] = frozenset(
    {"preference", "user_preference", "user-preference", "style", "invariant", "constraint"}
)
_DECISION_TOKENS: frozenset[str] = frozenset(
    {"decision", "architecture", "architecture_decision", "architecture-decision"}
)

_CONTEXT_SEPARATOR = "\n\n--- Relevant Memory Context ---\n"


def _dedupe_clean(items: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


def _node_role_tokens(node: MemoryNode) -> set[str]:
    tokens: set[str] = set()
    kind = node.metadata.get("kind")
    if isinstance(kind, str) and kind.strip():
        norm = kind.strip().lower()
        tokens.add(norm)
        tokens.add(norm.replace("-", "_"))
        tokens.add(norm.replace("_", "-"))
    for tag in node.tags:
        low = tag.strip().lower()
        if low:
            tokens.add(low)
            tokens.add(low.replace("-", "_"))
    return tokens


def _is_preference_node(node: MemoryNode) -> bool:
    if node.memory_type == MemoryType.PREFERENCE:
        return True
    if node.scope == MemoryScope.GLOBAL and node.layer == MemoryLayer.SEMANTIC:
        subj = node.subject.strip().lower()
        if subj.startswith(("user.", "global.")):
            return True
    scope = str(node.metadata.get("scope", "")).strip().lower()
    if scope == "global":
        return True
    subj = node.subject.strip().lower()
    if subj.startswith(("user.", "global.")):
        return True
    role_tokens = _node_role_tokens(node)
    if role_tokens & _PREFERENCE_TOKENS:
        return True
    return node.pinned and not extract_node_project(node)


def _trim_text_to_budget(text: str, max_tokens: int, tokenizer: Tokenizer) -> str:
    """Deterministically shrink plain text to satisfy ``tokenizer.count_tokens(text) <= max_tokens``."""
    if max_tokens <= 0 or not text:
        return ""
    if tokenizer.count_tokens(text) <= max_tokens:
        return text

    lines = text.splitlines()
    while len(lines) > 1:
        lines.pop()
        candidate = "\n".join(lines).rstrip()
        if tokenizer.count_tokens(candidate) <= max_tokens:
            return candidate

    single = lines[0] if lines else text
    # Binary search on prefix length for deterministic O(log L) truncation.
    lo = 0
    hi = len(single)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = single[:mid].rstrip()
        if not cand or tokenizer.count_tokens(cand) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class HandoffEngine:
    """Implements streamlined cross-agent memory and handoff workflows over Episodag primitives."""

    def __init__(
        self,
        storage: Storage,
        graph: CausalGraph,
        compiler: ContextCompiler,
        *,
        tokenizer: Tokenizer | None = None,
        ingest_fn: Callable[..., MemoryNode],
    ) -> None:
        self._storage = storage
        self._graph = graph
        self._compiler = compiler
        self._tokenizer: Tokenizer = tokenizer or DefaultTokenizer()
        self._ingest = ingest_fn

    def remember(
        self,
        content: str,
        *,
        project: str = "",
        workspace: str = "",
        session: str = "",
        scope: MemoryScope | str = "",
        scope_id: str = "",
        kind: str = "",
        memory_type: MemoryType | str | None = None,
        layer: MemoryLayer | str | None = None,
        branch: str = "main",
        subject: str = "",
        predicate: str = "",
        value: str = "",
        confidence: float = 1.0,
        pinned: bool = False,
        agent: str = "",
        source: MemorySource | str | None = None,
        last_verified: float | None = None,
        files: Sequence[str] = (),
        tags: Sequence[str] = (),
        valid_from: float | None = None,
        valid_to: float | None = None,
        recorded_at: float | None = None,
        node_id: str | None = None,
        caused_by: Sequence[str] = (),
        derived_from: Sequence[str] = (),
        supports: Sequence[str] = (),
        auto_supersede: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryNode:
        """Save a memory with ergonomic layer/type inference, 4-level scope routing, and provenance."""
        clean_project = project.strip()
        clean_workspace = workspace.strip()
        clean_session = session.strip()
        clean_scope_id = scope_id.strip()

        raw_scope = scope.value if isinstance(scope, MemoryScope) else str(scope).strip().lower()
        if raw_scope and raw_scope not in VALID_SCOPES:
            allowed = ", ".join(sorted(VALID_SCOPES))
            raise ValueError(f"Unsupported scope {scope!r}; expected one of: {allowed}")

        resolved_scope: MemoryScope
        resolved_scope_id: str
        if raw_scope:
            resolved_scope = parse_memory_scope(raw_scope)
            if clean_scope_id:
                resolved_scope_id = clean_scope_id
            elif resolved_scope == MemoryScope.SESSION:
                resolved_scope_id = clean_session
            elif resolved_scope == MemoryScope.PROJECT:
                resolved_scope_id = clean_project
            elif resolved_scope == MemoryScope.WORKSPACE:
                resolved_scope_id = clean_workspace
            else:
                resolved_scope_id = ""
        elif clean_session:
            resolved_scope = MemoryScope.SESSION
            resolved_scope_id = clean_session
        elif clean_project:
            resolved_scope = MemoryScope.PROJECT
            resolved_scope_id = clean_project
        elif clean_workspace:
            resolved_scope = MemoryScope.WORKSPACE
            resolved_scope_id = clean_workspace
        else:
            resolved_scope = MemoryScope.GLOBAL
            resolved_scope_id = ""

        clean_scope = resolved_scope.value
        clean_kind = kind.strip().lower().replace("-", "_")
        resolved_layer: MemoryLayer
        if layer is not None:
            resolved_layer = layer if isinstance(layer, MemoryLayer) else MemoryLayer(layer)
        elif subject.strip() or clean_kind in _SEMANTIC_KINDS or (
            memory_type is not None
            and infer_memory_type(memory_type)
            in (MemoryType.PREFERENCE, MemoryType.DECISION, MemoryType.FACT)
        ):
            resolved_layer = MemoryLayer.SEMANTIC
        elif clean_kind in _WORKING_KINDS or (
            memory_type is not None and infer_memory_type(memory_type) == MemoryType.TASK
        ):
            resolved_layer = MemoryLayer.WORKING
        else:
            resolved_layer = MemoryLayer.EPISODIC

        resolved_type = infer_memory_type(memory_type, kind=clean_kind, layer=resolved_layer)
        resolved_source = parse_memory_source(source)

        meta: dict[str, Any] = dict(metadata) if metadata else {}
        if clean_project:
            meta["project"] = clean_project
        elif resolved_scope == MemoryScope.PROJECT and resolved_scope_id:
            meta["project"] = resolved_scope_id
        if clean_workspace:
            meta["workspace"] = clean_workspace
        elif resolved_scope == MemoryScope.WORKSPACE and resolved_scope_id:
            meta["workspace"] = resolved_scope_id
        if clean_session:
            meta["session"] = clean_session
        elif resolved_scope == MemoryScope.SESSION and resolved_scope_id:
            meta["session"] = resolved_scope_id
        meta["scope"] = clean_scope
        if resolved_scope_id:
            meta["scope_id"] = resolved_scope_id
        if clean_kind:
            meta["kind"] = clean_kind
        if agent.strip():
            meta["agent"] = agent.strip()
        if source is not None and str(source).strip():
            meta["source"] = resolved_source.value
        clean_files = list(_dedupe_clean(files))
        if clean_files:
            existing_files = meta.get("files")
            merged_files = list(
                _dedupe_clean(
                    [
                        *(existing_files if isinstance(existing_files, list) else []),
                        *clean_files,
                    ]
                )
            )
            meta["files"] = merged_files

        enriched_tags: list[str] = list(tags)
        if clean_project:
            enriched_tags.append(f"project:{clean_project}")
        elif resolved_scope == MemoryScope.PROJECT and resolved_scope_id:
            enriched_tags.append(f"project:{resolved_scope_id}")
        if resolved_scope == MemoryScope.WORKSPACE and resolved_scope_id:
            enriched_tags.append(f"workspace:{resolved_scope_id}")
        if resolved_scope == MemoryScope.SESSION and resolved_scope_id:
            enriched_tags.append(f"session:{resolved_scope_id}")
        enriched_tags.append(f"scope:{clean_scope}")
        if clean_kind:
            enriched_tags.append(clean_kind.replace("_", "-"))

        return self._ingest(
            content,
            layer=resolved_layer,
            branch=branch,
            scope=resolved_scope,
            scope_id=resolved_scope_id,
            source=resolved_source,
            memory_type=resolved_type,
            last_verified=last_verified,
            subject=subject,
            predicate=predicate,
            value=value,
            confidence=confidence,
            pinned=pinned,
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_at=recorded_at,
            tags=tuple(enriched_tags),
            metadata=meta,
            node_id=node_id,
            caused_by=caused_by,
            derived_from=derived_from,
            supports=supports,
            auto_supersede=auto_supersede,
        )

    def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        workspace: str | None = None,
        session: str | None = None,
        scope: MemoryScope | str | None = None,
        scope_id: str | None = None,
        max_tokens: int = 1024,
        branch: str = "main",
        as_of: float | None = None,
        recorded_as_of: float | None = None,
        include_causal_deps: bool = True,
        max_causal_depth: int = 2,
        min_score: float = 0.0,
        layers: Sequence[MemoryLayer | str] | None = None,
        packing: PackingMode = "knapsack",
        budget_mode: BudgetMode = "exact",
        audit_other_branches: bool = True,
        scoring_config: ScoringConfig | None = None,
    ) -> ContextBundle:
        """Retrieve and compile a deterministic token-bounded context bundle."""
        return self._compiler.compile(
            query,
            max_tokens=max_tokens,
            branch=branch,
            project=project,
            workspace=workspace,
            session=session,
            scope=scope,
            scope_id=scope_id,
            as_of=as_of,
            recorded_as_of=recorded_as_of,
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
        branch: str = "main",
        hard: bool = False,
        force: bool = False,
        reason: str = "",
        as_of: float | None = None,
    ) -> ForgetResult:
        """Soft-close (default) or hard-prune targeted memory node(s) safely."""
        clean_id = node_id.strip() if node_id else ""
        clean_subj = subject.strip() if subject else ""
        clean_pred = predicate.strip() if predicate else None
        if not clean_id and not clean_subj:
            raise ValueError("forget requires either 'node_id' or 'subject'")

        self._storage.ensure_branch_exists(branch)
        effective_time = as_of if as_of is not None else now_utc()

        targets: list[MemoryNode]
        if clean_id:
            targets = [self._storage.require_node(clean_id, branch=branch)]
        else:
            targets = self._storage.list_nodes(
                branch=branch,
                subject=clean_subj,
                predicate=clean_pred,
                include_superseded=hard,
            )

        preserved: set[str] = set()
        actionable: list[MemoryNode] = []
        for node in sorted(targets, key=lambda n: n.node_id):
            if node.pinned and not force:
                preserved.add(node.node_id)
                continue
            actionable.append(node)

        if hard and actionable and not force:
            candidate_ids = {n.node_id for n in actionable}
            all_nodes = self._storage.list_nodes(branch=branch, include_superseded=True)
            surviving_active_ids = [
                n.node_id
                for n in all_nodes
                if n.valid_to is None and n.node_id not in candidate_ids
            ]
            protected: set[str] = set()
            for active_id in surviving_active_ids:
                anc = self._graph.ancestor_distances(
                    active_id,
                    branch=branch,
                    edge_types=CAUSAL_CHAIN_EDGE_TYPES,
                )
                protected.update(anc.keys())
            kept_ancestors = candidate_ids & protected
            if kept_ancestors:
                preserved.update(kept_ancestors)
                actionable = [n for n in actionable if n.node_id not in kept_ancestors]

        if not actionable:
            return ForgetResult(
                branch=branch,
                mode="hard" if hard else "soft",
                affected_nodes=(),
                deleted_edges=0,
                preserved_nodes=tuple(sorted(preserved)),
                reason=reason.strip(),
                at_time=effective_time,
            )

        if hard:
            to_delete = tuple(sorted(n.node_id for n in actionable))
            _, deleted_edges = self._storage.delete_nodes(to_delete, branch=branch)
            return ForgetResult(
                branch=branch,
                mode="hard",
                affected_nodes=to_delete,
                deleted_edges=deleted_edges,
                preserved_nodes=tuple(sorted(preserved)),
                reason=reason.strip(),
                at_time=effective_time,
            )

        affected_ids: list[str] = []
        with self._storage.transaction():
            for node in actionable:
                meta = dict(node.metadata)
                meta["forgotten"] = True
                meta["forgotten_at"] = effective_time
                if reason.strip():
                    meta["forget_reason"] = reason.strip()
                new_valid_to = (
                    node.valid_to
                    if node.valid_to is not None
                    else max(node.valid_from, effective_time)
                )
                self._storage.update_node_validity(
                    node.node_id,
                    branch=branch,
                    valid_to=new_valid_to,
                    superseded_by=node.superseded_by,
                )
                self._storage.update_node_metadata(node.node_id, branch=branch, metadata=meta)
                affected_ids.append(node.node_id)

        return ForgetResult(
            branch=branch,
            mode="soft",
            affected_nodes=tuple(sorted(affected_ids)),
            deleted_edges=0,
            preserved_nodes=tuple(sorted(preserved)),
            reason=reason.strip(),
            at_time=effective_time,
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
        branch: str = "main",
        created_at: float | None = None,
        checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        record_node: bool = True,
    ) -> Checkpoint:
        """Persist a structured working-state checkpoint for cross-agent handoff and resume."""
        self._storage.ensure_branch_exists(branch)
        clean_project = project.strip()
        clean_goal = goal.strip()
        clean_summary = summary.strip()
        clean_agent = agent.strip()

        c_completed = _dedupe_clean(completed_tasks)
        c_pending = _dedupe_clean(pending_tasks)
        c_issues = _dedupe_clean(known_issues)
        c_failed = _dedupe_clean(failed_attempts)
        c_files = _dedupe_clean(relevant_files)
        c_next = _dedupe_clean(next_steps)

        if not any(
            (clean_goal, clean_summary, c_completed, c_pending, c_issues, c_failed, c_next)
        ):
            raise ValueError(
                "checkpoint requires at least one of goal, summary, completed_tasks, "
                "pending_tasks, known_issues, failed_attempts, or next_steps"
            )

        ts = created_at if created_at is not None else now_utc()
        salt = canonical_json(
            [list(c_completed), list(c_pending), list(c_issues), list(c_failed), list(c_next)]
        )
        chk_id = (
            checkpoint_id.strip()
            if checkpoint_id and checkpoint_id.strip()
            else compute_checkpoint_id(
                branch=branch,
                project=clean_project,
                goal=clean_goal,
                created_at=ts,
                agent=clean_agent,
                summary=clean_summary,
                salt=salt,
            )
        )

        meta = dict(metadata) if metadata else {}
        linked_node_id: str | None = None

        with self._storage.transaction():
            if record_node:
                parts: list[str] = []
                if clean_goal:
                    parts.append(f"Goal: {clean_goal}")
                if clean_summary:
                    parts.append(f"Summary: {clean_summary}")
                if c_next:
                    parts.append(f"Next: {'; '.join(c_next)}")
                if c_issues:
                    parts.append(f"Issues: {'; '.join(c_issues)}")
                if not parts:
                    parts.append(
                        f"Checkpoint {chk_id} ({len(c_completed)} completed, {len(c_pending)} pending)"
                    )
                node_tags: list[str] = ["checkpoint"]
                if clean_project:
                    node_tags.append(f"project:{clean_project}")
                if clean_agent:
                    node_tags.append(f"agent:{clean_agent}")
                node_meta: dict[str, Any] = {
                    "kind": "checkpoint",
                    "checkpoint_id": chk_id,
                }
                if clean_project:
                    node_meta["project"] = clean_project
                if clean_agent:
                    node_meta["agent"] = clean_agent
                if c_files:
                    node_meta["files"] = list(c_files)
                node = self._ingest(
                    " | ".join(parts),
                    layer=MemoryLayer.WORKING,
                    branch=branch,
                    scope=MemoryScope.PROJECT if clean_project else MemoryScope.GLOBAL,
                    scope_id=clean_project,
                    memory_type=MemoryType.TASK,
                    valid_from=ts,
                    recorded_at=ts,
                    tags=tuple(node_tags),
                    metadata=node_meta,
                )
                linked_node_id = node.node_id

            chk = Checkpoint(
                checkpoint_id=chk_id,
                branch=branch,
                project=clean_project,
                agent=clean_agent,
                goal=clean_goal,
                completed_tasks=c_completed,
                pending_tasks=c_pending,
                known_issues=c_issues,
                failed_attempts=c_failed,
                relevant_files=c_files,
                next_steps=c_next,
                summary=clean_summary,
                node_id=linked_node_id,
                created_at=ts,
                metadata=meta,
            )
            self._storage.insert_checkpoint(chk)
        return chk

    def handoff(
        self,
        *,
        project: str = "",
        workspace: str = "",
        session: str = "",
        branch: str = "main",
        from_agent: str = "",
        to_agent: str = "",
        checkpoint_id: str | None = None,
        max_tokens: int = 1024,
        as_of: float | None = None,
        budget_mode: BudgetMode = "exact",
        output_format: HandoffFormat = "yaml",
    ) -> HandoffPacket:
        """Compile a deterministic, strictly token-bounded cross-agent handoff packet."""
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
        if budget_mode not in ("exact", "estimated"):
            raise ValueError(f"Unsupported budget_mode: {budget_mode!r}")
        if output_format not in ("yaml", "markdown"):
            raise ValueError(f"Unsupported output_format: {output_format!r}")

        self._storage.ensure_branch_exists(branch)
        effective_as_of = as_of if as_of is not None else now_utc()
        clean_project = project.strip()
        tokenizer_name, tokenizer_mode = resolve_tokenizer_info(self._tokenizer)

        chk: Checkpoint | None
        if checkpoint_id is not None and checkpoint_id.strip():
            chk = self._storage.get_checkpoint(checkpoint_id.strip(), branch=branch)
            if chk is None:
                raise NodeNotFoundError(
                    f"Checkpoint {checkpoint_id!r} not found on branch {branch!r}"
                )
        else:
            chk = self._storage.get_latest_checkpoint(
                branch=branch,
                project=clean_project or None,
                as_of=effective_as_of,
            )

        resolved_project = clean_project or (chk.project if chk is not None else "")
        resolved_from_agent = from_agent.strip() or (chk.agent if chk is not None else "")
        resolved_to_agent = to_agent.strip()

        scope_ctx = ScopeContext.from_args(
            workspace=workspace,
            project=resolved_project or None,
            session=session,
        )

        active_nodes = self._storage.list_nodes(
            branch=branch,
            as_of=effective_as_of,
            include_superseded=False,
        )

        # Exclude lower-trust nodes currently blocked by source_trust_guardrail.
        blocked_ids = {
            c.candidate.node_id
            for c in self._graph.list_conflicts(branch=branch, as_of=effective_as_of)
            if c.blocked_by == "source_trust_guardrail"
        }

        # Deterministic chronological order (newest first for lists, stable tie-break by node_id).
        active_nodes.sort(key=lambda n: (-n.valid_from, -n.recorded_at, n.node_id))

        eligible_nodes: list[MemoryNode] = []
        for node in active_nodes:
            if node.metadata.get("kind") == "checkpoint":
                continue
            if node.node_id in blocked_ids:
                continue
            if scope_ctx is not None:
                allowed, _ = scope_ctx.allows(node)
                if not allowed:
                    continue
            eligible_nodes.append(node)

        durable_prefs_list: list[str] = []
        decision_nodes: list[MemoryNode] = []
        issues_from_nodes: list[str] = []
        failures_from_nodes: list[str] = []
        completed_from_nodes: list[str] = []
        pending_from_nodes: list[str] = []
        next_steps_from_nodes: list[str] = []
        files_from_nodes: list[str] = []
        goal_from_nodes: str = ""
        working_fallback: list[str] = []

        for node in eligible_nodes:
            roles = _node_role_tokens(node)
            matches_proj = (
                node_belongs_to_project(node, resolved_project) if resolved_project else True
            )

            meta_files = node.metadata.get("files")
            if matches_proj and isinstance(meta_files, list):
                for fp in meta_files:
                    if isinstance(fp, str) and fp.strip():
                        files_from_nodes.append(fp.strip())

            is_pref = _is_preference_node(node)
            if is_pref and not (roles & _DECISION_TOKENS):
                durable_prefs_list.append(node.content)

            if not matches_proj:
                continue

            if "goal" in roles and not goal_from_nodes:
                goal_from_nodes = node.content
                continue

            if roles & _FAILURE_TOKENS:
                failures_from_nodes.append(node.content)
                continue
            if roles & _ISSUE_TOKENS:
                issues_from_nodes.append(node.content)
                continue
            if roles & _COMPLETED_TOKENS:
                completed_from_nodes.append(node.content)
                continue
            if roles & _PENDING_TOKENS:
                pending_from_nodes.append(node.content)
                continue
            if roles & _NEXT_STEP_TOKENS:
                next_steps_from_nodes.append(node.content)
                continue

            if node.layer == MemoryLayer.SEMANTIC and (
                (roles & _DECISION_TOKENS) or (node.subject and not is_pref)
            ):
                decision_nodes.append(node)
            elif node.layer == MemoryLayer.WORKING:
                working_fallback.append(node.content)

        # Build causal-rationale-enriched Architecture Decisions.
        decisions = self._build_handoff_decisions(
            decision_nodes,
            branch=branch,
            as_of=effective_as_of,
        )

        current_goal = (
            (chk.goal if chk is not None and chk.goal else "")
            or (chk.summary if chk is not None and chk.summary else "")
            or goal_from_nodes
        )
        completed_tasks = list(
            _dedupe_clean([*(chk.completed_tasks if chk else ()), *completed_from_nodes])
        )
        pending_tasks = list(
            _dedupe_clean([*(chk.pending_tasks if chk else ()), *pending_from_nodes])
        )
        known_issues = list(
            _dedupe_clean([*(chk.known_issues if chk else ()), *issues_from_nodes])
        )
        failed_attempts = list(
            _dedupe_clean([*(chk.failed_attempts if chk else ()), *failures_from_nodes])
        )
        relevant_files = list(
            _dedupe_clean([*(chk.relevant_files if chk else ()), *files_from_nodes])
        )
        next_steps = list(
            _dedupe_clean([*(chk.next_steps if chk else ()), *next_steps_from_nodes])
        )
        if not next_steps and working_fallback:
            next_steps = list(_dedupe_clean(working_fallback[:3]))
        durable_preferences = list(_dedupe_clean(durable_prefs_list))

        decisions_work = list(decisions)
        truncated: list[str] = []

        def _mark_truncated(section: str) -> None:
            if section not in truncated:
                truncated.append(section)

        def _make_packet(
            goal_str: str,
            dec_list: Sequence[HandoffDecision],
            text_override: str | None = None,
        ) -> HandoffPacket:
            draft = HandoffPacket(
                project=resolved_project,
                branch=branch,
                checkpoint_id=chk.checkpoint_id if chk is not None else None,
                from_agent=resolved_from_agent,
                to_agent=resolved_to_agent,
                generated_at=effective_as_of,
                current_goal=goal_str,
                completed_tasks=tuple(completed_tasks),
                pending_tasks=tuple(pending_tasks),
                architecture_decisions=tuple(dec_list),
                known_issues=tuple(known_issues),
                failed_attempts=tuple(failed_attempts),
                relevant_files=tuple(relevant_files),
                next_steps=tuple(next_steps),
                durable_preferences=tuple(durable_preferences),
                max_tokens=max_tokens,
                used_tokens=0,
                budget_mode=budget_mode,
                tokenizer_name=tokenizer_name,
                tokenizer_mode=tokenizer_mode,
                output_format=output_format,
                truncated_sections=tuple(truncated),
                determinism_hash="",
                text="",
            )
            rendered = (
                text_override
                if text_override is not None
                else (
                    draft.format_markdown()
                    if output_format == "markdown"
                    else draft.format_yaml()
                )
            )
            tokens = self._count_tokens(rendered)
            det_hash = self._compute_handoff_hash(draft, rendered, tokens)
            return HandoffPacket(
                project=draft.project,
                branch=draft.branch,
                checkpoint_id=draft.checkpoint_id,
                from_agent=draft.from_agent,
                to_agent=draft.to_agent,
                generated_at=draft.generated_at,
                current_goal=draft.current_goal,
                completed_tasks=draft.completed_tasks,
                pending_tasks=draft.pending_tasks,
                architecture_decisions=draft.architecture_decisions,
                known_issues=draft.known_issues,
                failed_attempts=draft.failed_attempts,
                relevant_files=draft.relevant_files,
                next_steps=draft.next_steps,
                durable_preferences=draft.durable_preferences,
                max_tokens=max_tokens,
                used_tokens=tokens,
                budget_mode=budget_mode,
                tokenizer_name=tokenizer_name,
                tokenizer_mode=tokenizer_mode,
                output_format=output_format,
                truncated_sections=tuple(truncated),
                determinism_hash=det_hash,
                text=rendered,
            )

        if max_tokens == 0:
            completed_tasks.clear()
            pending_tasks.clear()
            decisions_work.clear()
            known_issues.clear()
            failed_attempts.clear()
            relevant_files.clear()
            next_steps.clear()
            durable_preferences.clear()
            if current_goal:
                _mark_truncated("current_goal")
            return _make_packet("", [], text_override="")

        packet = _make_packet(current_goal, decisions_work)
        if budget_mode == "exact" and packet.used_tokens > max_tokens:
            # Deterministic priority-ordered trimming (drop least-urgent sections from back first).
            trim_plan: list[tuple[str, list[str]]] = [
                ("relevant_files", relevant_files),
                ("completed_tasks", completed_tasks),
                ("durable_preferences", durable_preferences),
                ("known_issues", known_issues),
                ("failed_attempts", failed_attempts),
                ("pending_tasks", pending_tasks),
            ]
            for sec_name, sec_items in trim_plan:
                while sec_items and packet.used_tokens > max_tokens:
                    sec_items.pop()
                    _mark_truncated(sec_name)
                    packet = _make_packet(current_goal, decisions_work)

            # Trim decision rationale annotations before dropping decisions themselves.
            if packet.used_tokens > max_tokens and any(
                d.rationales or d.supersedes for d in decisions_work
            ):
                decisions_work = [
                    HandoffDecision(
                        node_id=d.node_id,
                        content=d.content,
                        subject=d.subject,
                        predicate=d.predicate,
                        value=d.value,
                    )
                    for d in decisions_work
                ]
                _mark_truncated("architecture_decisions")
                packet = _make_packet(current_goal, decisions_work)

            while decisions_work and packet.used_tokens > max_tokens:
                decisions_work.pop()
                _mark_truncated("architecture_decisions")
                packet = _make_packet(current_goal, decisions_work)

            while next_steps and packet.used_tokens > max_tokens:
                next_steps.pop()
                _mark_truncated("next_steps")
                packet = _make_packet(current_goal, decisions_work)

            if current_goal and packet.used_tokens > max_tokens:
                _mark_truncated("current_goal")
                current_goal = ""
                packet = _make_packet(current_goal, decisions_work)

            if packet.used_tokens > max_tokens:
                _mark_truncated("header")
                trimmed = _trim_text_to_budget(packet.text, max_tokens, self._tokenizer)
                packet = _make_packet(current_goal, decisions_work, text_override=trimmed)

            assert packet.used_tokens <= max_tokens, (
                f"Handoff token ceiling exceeded: {packet.used_tokens} > {max_tokens}"
            )

        return packet

    def resume(
        self,
        *,
        project: str = "",
        workspace: str = "",
        session: str = "",
        query: str = "",
        branch: str = "main",
        agent: str = "",
        checkpoint_id: str | None = None,
        max_tokens: int = 1024,
        as_of: float | None = None,
        budget_mode: BudgetMode = "exact",
        packing: PackingMode = "knapsack",
        output_format: HandoffFormat = "yaml",
    ) -> ResumePacket:
        """Restore latest checkpoint + durable project/global context strictly under max_tokens."""
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
        self._storage.ensure_branch_exists(branch)
        effective_as_of = as_of if as_of is not None else now_utc()
        clean_project = project.strip()
        clean_workspace = workspace.strip()
        clean_session = session.strip()
        clean_agent = agent.strip()
        tokenizer_name, tokenizer_mode = resolve_tokenizer_info(self._tokenizer)

        chk: Checkpoint | None
        if checkpoint_id is not None and checkpoint_id.strip():
            chk = self._storage.get_checkpoint(checkpoint_id.strip(), branch=branch)
            if chk is None:
                raise NodeNotFoundError(
                    f"Checkpoint {checkpoint_id!r} not found on branch {branch!r}"
                )
        else:
            chk = self._storage.get_latest_checkpoint(
                branch=branch,
                project=clean_project or None,
                as_of=effective_as_of,
            )

        resolved_project = clean_project or (chk.project if chk is not None else "")
        effective_query = query.strip()
        if not effective_query:
            seed_parts: list[str] = []
            if resolved_project:
                seed_parts.append(resolved_project)
            if chk is not None:
                if chk.goal:
                    seed_parts.append(chk.goal)
                seed_parts.extend(chk.next_steps[:2])
                seed_parts.extend(chk.known_issues[:2])
                seed_parts.extend(chk.pending_tasks[:2])
            effective_query = " ".join(seed_parts).strip()

        sep_tokens = self._count_tokens(_CONTEXT_SEPARATOR) + 2
        handoff_share = 0.60 if query.strip() else 0.70
        handoff_budget = max(0, int(max_tokens * handoff_share))

        handoff_pkt = self.handoff(
            project=resolved_project,
            workspace=clean_workspace,
            session=clean_session,
            branch=branch,
            to_agent=clean_agent,
            checkpoint_id=chk.checkpoint_id if chk is not None else None,
            max_tokens=handoff_budget,
            as_of=effective_as_of,
            budget_mode=budget_mode,
            output_format=output_format,
        )

        context_budget = max(0, max_tokens - handoff_pkt.used_tokens - sep_tokens)
        bundle = self._compiler.compile(
            effective_query,
            max_tokens=context_budget,
            branch=branch,
            project=resolved_project or None,
            workspace=clean_workspace or None,
            session=clean_session or None,
            as_of=effective_as_of,
            packing=packing,
            budget_mode=budget_mode,
        )

        # If context bundle is empty and handoff was truncated under the split, allow handoff full budget.
        if not bundle.text and handoff_pkt.truncated_sections and max_tokens > handoff_budget:
            handoff_pkt = self.handoff(
                project=resolved_project,
                workspace=clean_workspace,
                session=clean_session,
                branch=branch,
                to_agent=clean_agent,
                checkpoint_id=chk.checkpoint_id if chk is not None else None,
                max_tokens=max_tokens,
                as_of=effective_as_of,
                budget_mode=budget_mode,
                output_format=output_format,
            )

        def _combine(hp: HandoffPacket, cb: ContextBundle) -> str:
            if hp.text and cb.text:
                return f"{hp.text}{_CONTEXT_SEPARATOR}{cb.text}"
            return hp.text or cb.text

        combined_text = _combine(handoff_pkt, bundle)
        used_tokens = self._count_tokens(combined_text)

        if budget_mode == "exact" and used_tokens > max_tokens:
            # First shrink compiled context bundle deterministically until combined fits.
            trial_budget = context_budget
            while used_tokens > max_tokens and bundle.text and trial_budget > 0:
                overflow = used_tokens - max_tokens
                trial_budget = max(0, trial_budget - max(1, overflow))
                bundle = self._compiler.compile(
                    effective_query,
                    max_tokens=trial_budget,
                    branch=branch,
                    project=resolved_project or None,
                    workspace=clean_workspace or None,
                    session=clean_session or None,
                    as_of=effective_as_of,
                    packing=packing,
                    budget_mode=budget_mode,
                )
                combined_text = _combine(handoff_pkt, bundle)
                used_tokens = self._count_tokens(combined_text)

            if used_tokens > max_tokens and bundle.text:
                bundle = self._compiler.compile(
                    effective_query,
                    max_tokens=0,
                    branch=branch,
                    project=resolved_project or None,
                    workspace=clean_workspace or None,
                    session=clean_session or None,
                    as_of=effective_as_of,
                    packing=packing,
                    budget_mode=budget_mode,
                )
                combined_text = handoff_pkt.text
                used_tokens = self._count_tokens(combined_text)

            if used_tokens > max_tokens:
                handoff_pkt = self.handoff(
                    project=resolved_project,
                    workspace=clean_workspace,
                    session=clean_session,
                    branch=branch,
                    to_agent=clean_agent,
                    checkpoint_id=chk.checkpoint_id if chk is not None else None,
                    max_tokens=max_tokens,
                    as_of=effective_as_of,
                    budget_mode=budget_mode,
                    output_format=output_format,
                )
                combined_text = handoff_pkt.text
                used_tokens = self._count_tokens(combined_text)

            assert used_tokens <= max_tokens, (
                f"Resume token ceiling exceeded: {used_tokens} > {max_tokens}"
            )

        det_payload = canonical_json(
            {
                "project": resolved_project,
                "branch": branch,
                "agent": clean_agent,
                "as_of": round(effective_as_of, 6),
                "max_tokens": max_tokens,
                "used_tokens": used_tokens,
                "handoff_hash": handoff_pkt.determinism_hash,
                "context_hash": bundle.receipt.determinism_hash,
                "text": combined_text,
            }
        )
        det_hash = hashlib.sha256(det_payload.encode("utf-8")).hexdigest()

        return ResumePacket(
            project=resolved_project,
            branch=branch,
            agent=clean_agent,
            as_of=effective_as_of,
            checkpoint=chk,
            handoff=handoff_pkt,
            context_bundle=bundle,
            max_tokens=max_tokens,
            used_tokens=used_tokens,
            budget_mode=budget_mode,
            tokenizer_name=tokenizer_name,
            tokenizer_mode=tokenizer_mode,
            determinism_hash=det_hash,
            text=combined_text,
        )

    def history(
        self,
        subject: str,
        *,
        predicate: str | None = None,
        branch: str = "main",
        scope: MemoryScope | str | None = None,
        scope_id: str | None = None,
        as_of: float | None = None,
        limit: int | None = None,
    ) -> SubjectHistory:
        """Inspect chronological bi-temporal belief evolution and supersession history."""
        clean_subj = subject.strip()
        if not clean_subj:
            raise ValueError("history requires a non-empty 'subject'")
        clean_pred = predicate.strip() if predicate and predicate.strip() else None
        scope_enum = parse_memory_scope(scope) if scope is not None and str(scope).strip() else None
        clean_sid = scope_id.strip() if scope_id is not None and scope_id.strip() else None

        self._storage.ensure_branch_exists(branch)
        effective_as_of = as_of if as_of is not None else now_utc()

        nodes = self._storage.list_nodes(
            branch=branch,
            scope=scope_enum,
            scope_id=clean_sid,
            subject=clean_subj,
            predicate=clean_pred,
            include_superseded=True,
        )
        nodes.sort(key=lambda n: (n.valid_from, n.recorded_at, n.node_id))
        if limit is not None and limit >= 0 and len(nodes) > limit:
            nodes = nodes[-limit:] if limit > 0 else []

        node_ids = [n.node_id for n in nodes]
        out_edges = self._storage.get_edges_from_many(
            node_ids,
            branch=branch,
            edge_types=(EdgeType.SUPERSEDES, EdgeType.DERIVED_FROM, EdgeType.CAUSED_BY),
        )
        sup_by_src: dict[str, list[str]] = {}
        drv_by_src: dict[str, list[str]] = {}
        cau_by_src: dict[str, list[str]] = {}
        for edge in out_edges:
            if edge.edge_type == EdgeType.SUPERSEDES:
                sup_by_src.setdefault(edge.source_id, []).append(edge.target_id)
            elif edge.edge_type == EdgeType.DERIVED_FROM:
                drv_by_src.setdefault(edge.source_id, []).append(edge.target_id)
            elif edge.edge_type == EdgeType.CAUSED_BY:
                cau_by_src.setdefault(edge.source_id, []).append(edge.target_id)

        entries: list[HistoryEntry] = []
        active_ids: list[str] = []
        for node in nodes:
            status = self._classify_history_status(node, effective_as_of)
            if status == "active":
                active_ids.append(node.node_id)
            entries.append(
                HistoryEntry(
                    node=node,
                    status=status,
                    supersedes=tuple(sorted(set(sup_by_src.get(node.node_id, ())))),
                    superseded_by=node.superseded_by,
                    derived_from=tuple(sorted(set(drv_by_src.get(node.node_id, ())))),
                    caused_by=tuple(sorted(set(cau_by_src.get(node.node_id, ())))),
                )
            )

        return SubjectHistory(
            subject=clean_subj,
            predicate=clean_pred,
            branch=branch,
            as_of=effective_as_of,
            active_node_ids=tuple(active_ids),
            entries=tuple(entries),
        )

    def _build_handoff_decisions(
        self,
        decision_nodes: Sequence[MemoryNode],
        *,
        branch: str,
        as_of: float,
    ) -> list[HandoffDecision]:
        if not decision_nodes:
            return []
        ids = [n.node_id for n in decision_nodes]
        edges = self._storage.get_edges_from_many(
            ids,
            branch=branch,
            edge_types=(EdgeType.DERIVED_FROM, EdgeType.CAUSED_BY, EdgeType.SUPERSEDES),
        )
        rationale_ids_by_src: dict[str, list[str]] = {}
        supersedes_ids_by_src: dict[str, list[str]] = {}
        target_ids: set[str] = set()
        for edge in edges:
            target_ids.add(edge.target_id)
            if edge.edge_type in CAUSAL_CHAIN_EDGE_TYPES:
                rationale_ids_by_src.setdefault(edge.source_id, []).append(edge.target_id)
            elif edge.edge_type == EdgeType.SUPERSEDES:
                supersedes_ids_by_src.setdefault(edge.source_id, []).append(edge.target_id)

        target_map = self._storage.get_nodes_by_ids(sorted(target_ids), branch=branch)
        decisions: list[HandoffDecision] = []
        for node in decision_nodes:
            rationales: list[str] = []
            for tid in sorted(set(rationale_ids_by_src.get(node.node_id, ())))[:2]:
                t_node = target_map.get(tid)
                if t_node is not None and t_node.valid_from <= as_of:
                    rationales.append(t_node.content)
            supersedes: list[str] = []
            for sid in sorted(set(supersedes_ids_by_src.get(node.node_id, ())))[:2]:
                s_node = target_map.get(sid)
                if s_node is not None and s_node.valid_from <= as_of:
                    label = s_node.value if s_node.value else s_node.content
                    supersedes.append(label)
            decisions.append(
                HandoffDecision(
                    node_id=node.node_id,
                    content=node.content,
                    subject=node.subject,
                    predicate=node.predicate,
                    value=node.value,
                    rationales=tuple(rationales),
                    supersedes=tuple(supersedes),
                )
            )
        return decisions

    @staticmethod
    def _classify_history_status(node: MemoryNode, as_of: float) -> HistoryStatus:
        if node.valid_from > as_of:
            return "not_yet_valid"
        if node.valid_to is not None and node.valid_to <= as_of:
            if node.metadata.get("forgotten"):
                return "forgotten"
            if node.superseded_by:
                return "superseded"
            return "expired"
        return "active"

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(0, int(self._tokenizer.count_tokens(text)))

    @staticmethod
    def _compute_handoff_hash(packet: HandoffPacket, text: str, used_tokens: int) -> str:
        payload = canonical_json(
            {
                "project": packet.project,
                "branch": packet.branch,
                "checkpoint_id": packet.checkpoint_id,
                "from_agent": packet.from_agent,
                "to_agent": packet.to_agent,
                "generated_at": round(packet.generated_at, 6),
                "current_goal": packet.current_goal,
                "completed_tasks": list(packet.completed_tasks),
                "pending_tasks": list(packet.pending_tasks),
                "architecture_decisions": [d.node_id for d in packet.architecture_decisions],
                "known_issues": list(packet.known_issues),
                "failed_attempts": list(packet.failed_attempts),
                "relevant_files": list(packet.relevant_files),
                "next_steps": list(packet.next_steps),
                "durable_preferences": list(packet.durable_preferences),
                "max_tokens": packet.max_tokens,
                "used_tokens": used_tokens,
                "budget_mode": packet.budget_mode,
                "output_format": packet.output_format,
                "truncated_sections": list(packet.truncated_sections),
                "text": text,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["HandoffEngine", "VALID_SCOPES"]
