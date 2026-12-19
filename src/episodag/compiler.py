"""Deterministic token-budget context compiler with strict post-render verification."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import time
from typing import Literal

from episodag.graph import CAUSAL_CHAIN_EDGE_TYPES, CausalGraph, _MULTI_VALUED_PREDICATES, beliefs_contradict
from episodag.models import (
    SCOPE_PRECEDENCE,
    SOURCE_TRUST_RANK,
    BudgetMode,
    CausalEdge,
    CompiledItem,
    ContextBundle,
    DefaultTokenizer,
    EdgeType,
    EvictedItem,
    EvictionReason,
    MemoryLayer,
    MemoryNode,
    MemoryScope,
    ProvenanceReceipt,
    QueryExplainExcluded,
    QueryExplainSelected,
    QueryExplanation,
    ScopeContext,
    Tokenizer,
    canonical_json,
    now_utc,
    resolve_tokenizer_info,
)
from episodag.scoring import HybridScorer, ScoredCandidate, ScoringConfig, tokenize_terms
from episodag.storage import Storage

PackingMode = Literal["knapsack", "greedy"]

_KNAPSACK_DP_CELL_LIMIT = 250_000

_EDGE_RENDER_PRIORITY: dict[EdgeType, int] = {
    EdgeType.CAUSED_BY: 0,
    EdgeType.DERIVED_FROM: 1,
    EdgeType.SUPERSEDES: 2,
    EdgeType.SUPPORTS: 3,
    EdgeType.CONTRADICTS: 4,
}


class ContextCompiler:
    """Packs the highest-value memory context under a strict ``max_tokens`` ceiling."""

    def __init__(
        self,
        storage: Storage,
        graph: CausalGraph,
        scorer: HybridScorer,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._storage = storage
        self._graph = graph
        self._scorer = scorer
        self._tokenizer: Tokenizer = tokenizer or DefaultTokenizer()

    def compile(
        self,
        query: str,
        *,
        max_tokens: int,
        branch: str = "main",
        project: str | None = None,
        workspace: str | None = None,
        session: str | None = None,
        scope: MemoryScope | str | None = None,
        scope_id: str | None = None,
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
        """Deterministically compile a token-bounded context bundle and provenance receipt.

        In ``budget_mode="exact"`` (default), every item's rendered framing (header,
        structured triple, newline) and rendered ``[edge]`` lines are counted using the
        active ``Tokenizer`` and verified via a final recount of ``bundle.text`` with
        automatic deterministic trimming so ``tokenizer.count_tokens(bundle.text) <= max_tokens``
        always holds.

        In ``budget_mode="estimated"``, packing runs in a fast single pass using stored
        per-node content token estimates while still reporting ``rendered_tokens`` in
        the returned receipt.
        """
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
        if packing not in ("knapsack", "greedy"):
            raise ValueError(f"Unsupported packing strategy: {packing!r}")
        if budget_mode not in ("exact", "estimated"):
            raise ValueError(f"Unsupported budget_mode: {budget_mode!r}")

        t0 = time.perf_counter()
        self._storage.ensure_branch_exists(branch)
        effective_as_of = as_of if as_of is not None else now_utc()
        cfg = scoring_config or self._scorer.config
        tokenizer_name, tokenizer_mode = resolve_tokenizer_info(self._tokenizer)

        allowed_layers: frozenset[MemoryLayer] | None = None
        if layers is not None:
            allowed_layers = frozenset(
                l if isinstance(l, MemoryLayer) else MemoryLayer(l) for l in layers
            )
        scope_ctx = ScopeContext.from_args(
            workspace=workspace,
            project=project,
            session=session,
            scope=scope,
            scope_id=scope_id,
        )

        # 1. Gather candidates + audit superseded, not-yet-valid, layer-excluded, and cross-branch matches.
        active_by_id: dict[str, MemoryNode] = {}
        bm25_raw_by_id: dict[str, float] = {}
        evicted: list[EvictedItem] = []
        evicted_keys: set[tuple[str, str]] = set()  # (branch, node_id)

        def _record_eviction(item: EvictedItem) -> None:
            key = (item.branch, item.node_id)
            if key not in evicted_keys:
                evicted_keys.add(key)
                evicted.append(item)

        def _classify_branch_node(node: MemoryNode) -> bool:
            """Return True if node is active and eligible for scoring on ``branch``."""
            if recorded_as_of is not None and node.recorded_at > recorded_as_of:
                return False
            if node.valid_from > effective_as_of:
                _record_eviction(
                    EvictedItem(
                        node_id=node.node_id,
                        layer=node.layer,
                        branch=node.branch,
                        content=node.content,
                        token_cost=max(1, node.token_count),
                        score=0.0,
                        reason=EvictionReason.NOT_YET_VALID,
                        detail="node valid_from is after as_of",
                    )
                )
                return False
            if node.is_superseded_at(effective_as_of):
                detail = (
                    f"superseded_by={node.superseded_by}"
                    if node.superseded_by
                    else "valid_to <= as_of"
                )
                _record_eviction(
                    EvictedItem(
                        node_id=node.node_id,
                        layer=node.layer,
                        branch=node.branch,
                        content=node.content,
                        token_cost=max(1, node.token_count),
                        score=0.0,
                        reason=EvictionReason.SUPERSEDED,
                        detail=detail,
                    )
                )
                return False
            if allowed_layers is not None and node.layer not in allowed_layers:
                _record_eviction(
                    EvictedItem(
                        node_id=node.node_id,
                        layer=node.layer,
                        branch=node.branch,
                        content=node.content,
                        token_cost=max(1, node.token_count),
                        score=0.0,
                        reason=EvictionReason.LAYER_EXCLUDED,
                        detail=f"layer '{node.layer.value}' excluded by filter",
                    )
                )
                return False
            if scope_ctx is not None:
                allowed, scope_detail = scope_ctx.allows(node)
                if not allowed:
                    _record_eviction(
                        EvictedItem(
                            node_id=node.node_id,
                            layer=node.layer,
                            branch=node.branch,
                            content=node.content,
                            token_cost=max(1, node.token_count),
                            score=0.0,
                            reason=EvictionReason.SCOPE_EXCLUDED,
                            detail=scope_detail,
                        )
                    )
                    return False
            active_by_id[node.node_id] = node
            return True

        # 1a. FTS5 lexical hits on target branch (includes superseded rows for audit receipt).
        has_query_terms = bool(tokenize_terms(query))
        if has_query_terms:
            fts_hits = self._storage.fts_search(query, branch=branch, limit=cfg.candidate_limit)
            for node, raw_bm25 in fts_hits:
                if _classify_branch_node(node):
                    bm25_raw_by_id[node.node_id] = raw_bm25

        # 1b. Always pull active pinned nodes on branch.
        for node in self._storage.list_nodes(
            branch=branch,
            as_of=effective_as_of,
            recorded_as_of=recorded_as_of,
            pinned_only=True,
        ):
            _classify_branch_node(node)

        # 1c. Always include recent working-memory scratchpad nodes.
        for node in self._storage.list_nodes(
            branch=branch,
            layer=MemoryLayer.WORKING,
            as_of=effective_as_of,
            recorded_as_of=recorded_as_of,
            limit=16,
        ):
            _classify_branch_node(node)

        # 1d. Seed active scope-specific nodes + fallback to recent active nodes.
        if scope_ctx is not None:
            scope_seed_pairs: list[tuple[MemoryScope, str]] = []
            if scope_ctx.exact_scope is not None:
                scope_seed_pairs.append((scope_ctx.exact_scope, scope_ctx.exact_scope_id))
            else:
                if scope_ctx.session:
                    scope_seed_pairs.append((MemoryScope.SESSION, scope_ctx.session))
                if scope_ctx.project:
                    scope_seed_pairs.append((MemoryScope.PROJECT, scope_ctx.project))
                if scope_ctx.workspace:
                    scope_seed_pairs.append((MemoryScope.WORKSPACE, scope_ctx.workspace))
            for sc_enum, sc_id in scope_seed_pairs:
                for node in self._storage.list_nodes(
                    branch=branch,
                    scope=sc_enum,
                    scope_id=sc_id if sc_id else None,
                    as_of=effective_as_of,
                    recorded_as_of=recorded_as_of,
                    limit=64,
                ):
                    _classify_branch_node(node)
            if scope_ctx.project:
                proj_hits = self._storage.fts_search(scope_ctx.project, branch=branch, limit=64)
                for node, _ in proj_hits:
                    _classify_branch_node(node)

        if not has_query_terms or len(active_by_id) < cfg.recent_fallback_limit:
            for node in self._storage.list_nodes(
                branch=branch,
                as_of=effective_as_of,
                recorded_as_of=recorded_as_of,
                limit=cfg.recent_fallback_limit,
            ):
                _classify_branch_node(node)

        # 1e. Pull causal ancestors & superseded predecessors of active candidates for scoring/auditing.
        if active_by_id:
            if include_causal_deps and max_causal_depth > 0:
                seed_ids = sorted(
                    active_by_id.keys(),
                    key=lambda nid: (
                        0 if active_by_id[nid].pinned else 1,
                        bm25_raw_by_id.get(nid, 1e9),
                        nid,
                    ),
                )[: cfg.causal_seed_count]
                anc_map = self._graph.batch_ancestor_distances(
                    seed_ids,
                    branch=branch,
                    max_depth=max_causal_depth,
                    edge_types=CAUSAL_CHAIN_EDGE_TYPES,
                )
                missing_anc_ids = sorted(
                    {
                        anc_id
                        for dist_map in anc_map.values()
                        for anc_id in dist_map
                        if anc_id not in active_by_id
                    }
                )
                if missing_anc_ids:
                    anc_nodes = self._storage.get_nodes_by_ids(missing_anc_ids, branch=branch)
                    for anc_id in missing_anc_ids:
                        anc_node = anc_nodes.get(anc_id)
                        if anc_node is not None:
                            _classify_branch_node(anc_node)

            # Audit beliefs directly superseded by active candidates so explain_query / receipt
            # surfaces superseded lineage even when the obsolete wording wasn't in the query.
            sup_edges = self._storage.get_edges_from_many(
                sorted(active_by_id.keys()),
                branch=branch,
                edge_types=(EdgeType.SUPERSEDES,),
            )
            missing_sup_ids = sorted(
                {
                    e.target_id
                    for e in sup_edges
                    if e.target_id not in active_by_id
                    and (branch, e.target_id) not in evicted_keys
                }
            )
            if missing_sup_ids:
                sup_nodes = self._storage.get_nodes_by_ids(missing_sup_ids, branch=branch)
                for sid in missing_sup_ids:
                    s_node = sup_nodes.get(sid)
                    if s_node is not None:
                        _classify_branch_node(s_node)

        # 1f. Audit query-matching nodes that live only on other branches.
        if audit_other_branches and has_query_terms and self._storage.branch_count() > 1:
            other_hits = self._storage.fts_search_other_branches(
                query,
                exclude_branch=branch,
                limit=32,
            )
            for node, _ in other_hits:
                if node.node_id in active_by_id:
                    continue
                if recorded_as_of is not None and node.recorded_at > recorded_as_of:
                    continue
                if not node.is_valid_at(effective_as_of):
                    continue
                _record_eviction(
                    EvictedItem(
                        node_id=node.node_id,
                        layer=node.layer,
                        branch=node.branch,
                        content=node.content,
                        token_cost=max(1, node.token_count),
                        score=0.0,
                        reason=EvictionReason.BRANCH_EXCLUDED,
                        detail=f"node resides on branch '{node.branch}'",
                    )
                )

        # 1g. Enforce source-trust guardrails (TRUST_BLOCKED) and 4-level hierarchical scope
        #     precedence (SCOPE_OVERRIDDEN: session > project > workspace > global).
        if active_by_id:
            # 1g-i. Block lower-trust nodes that contradict active higher-trust beliefs in the same scope.
            contra_edges = self._storage.get_edges_from_many(
                sorted(active_by_id.keys()),
                branch=branch,
                edge_types=(EdgeType.CONTRADICTS,),
            )
            missing_contra_targets = sorted(
                {
                    e.target_id
                    for e in contra_edges
                    if e.target_id not in active_by_id
                    and e.metadata.get("blocked_by") == "source_trust_guardrail"
                }
            )
            if missing_contra_targets:
                target_nodes_map = self._storage.get_nodes_by_ids(
                    missing_contra_targets, branch=branch
                )
                for tid in missing_contra_targets:
                    t_node = target_nodes_map.get(tid)
                    if t_node is not None:
                        _classify_branch_node(t_node)

            trust_blocked_ids: dict[str, MemoryNode] = {}
            for edge in contra_edges:
                src = active_by_id.get(edge.source_id)
                dst = active_by_id.get(edge.target_id)
                if src is None or dst is None:
                    continue
                if SOURCE_TRUST_RANK[src.source] < SOURCE_TRUST_RANK[dst.source]:
                    prev = trust_blocked_ids.get(src.node_id)
                    if prev is None or SOURCE_TRUST_RANK[dst.source] > SOURCE_TRUST_RANK[prev.source]:
                        trust_blocked_ids[src.node_id] = dst

            # Also check in-memory same-scope semantic pairs for lower-trust contradictions.
            sem_by_scope_key: dict[tuple[MemoryScope, str, str], list[MemoryNode]] = {}
            for node in active_by_id.values():
                if node.layer == MemoryLayer.SEMANTIC and node.subject.strip():
                    key = (node.scope, node.scope_id.strip().lower(), node.subject.strip().lower())
                    sem_by_scope_key.setdefault(key, []).append(node)
            for grp in sem_by_scope_key.values():
                if len(grp) < 2:
                    continue
                ordered_grp = sorted(
                    grp,
                    key=lambda n: (-SOURCE_TRUST_RANK[n.source], -n.valid_from, n.node_id),
                )
                for idx, high in enumerate(ordered_grp):
                    for low in ordered_grp[idx + 1 :]:
                        if SOURCE_TRUST_RANK[low.source] >= SOURCE_TRUST_RANK[high.source]:
                            continue
                        if low.node_id in trust_blocked_ids:
                            continue
                        is_contra, _ = beliefs_contradict(high, low)
                        if is_contra:
                            trust_blocked_ids[low.node_id] = high

            for blocked_id in sorted(trust_blocked_ids.keys()):
                blocked_node = active_by_id.pop(blocked_id, None)
                bm25_raw_by_id.pop(blocked_id, None)
                if blocked_node is None:
                    continue
                blocker = trust_blocked_ids[blocked_id]
                _record_eviction(
                    EvictedItem(
                        node_id=blocked_node.node_id,
                        layer=blocked_node.layer,
                        branch=blocked_node.branch,
                        content=blocked_node.content,
                        token_cost=max(1, blocked_node.token_count),
                        score=0.0,
                        reason=EvictionReason.TRUST_BLOCKED,
                        detail=(
                            f"blocked by higher-trust {blocker.source.value} "
                            f"node {blocker.node_id}"
                        ),
                    )
                )

            # 1g-ii. Resolve hierarchical scope precedence (session > project > workspace > global)
            #        on single-valued semantic beliefs sharing (subject, predicate).
            if scope_ctx is not None and scope_ctx.exact_scope is None:
                by_subj_pred: dict[tuple[str, str], list[MemoryNode]] = {}
                for node in active_by_id.values():
                    if node.layer != MemoryLayer.SEMANTIC or not node.subject.strip():
                        continue
                    pred_norm = node.predicate.strip().lower()
                    if node.metadata.get("multi_valued") or pred_norm in _MULTI_VALUED_PREDICATES:
                        continue
                    by_subj_pred.setdefault((node.subject.strip().lower(), pred_norm), []).append(node)

                overridden_ids: dict[str, MemoryNode] = {}
                for grp in by_subj_pred.values():
                    ranks = {SCOPE_PRECEDENCE[n.scope] for n in grp}
                    if len(ranks) < 2:
                        continue
                    max_rank = max(ranks)
                    winners = sorted(
                        [n for n in grp if SCOPE_PRECEDENCE[n.scope] == max_rank],
                        key=lambda n: (-n.valid_from, -n.recorded_at, n.node_id),
                    )
                    winner = winners[0]
                    for cand in grp:
                        if SCOPE_PRECEDENCE[cand.scope] < max_rank:
                            overridden_ids[cand.node_id] = winner

                for ov_id in sorted(overridden_ids.keys()):
                    ov_node = active_by_id.pop(ov_id, None)
                    bm25_raw_by_id.pop(ov_id, None)
                    if ov_node is None:
                        continue
                    winner = overridden_ids[ov_id]
                    _record_eviction(
                        EvictedItem(
                            node_id=ov_node.node_id,
                            layer=ov_node.layer,
                            branch=ov_node.branch,
                            content=ov_node.content,
                            token_cost=max(1, ov_node.token_count),
                            score=0.0,
                            reason=EvictionReason.SCOPE_OVERRIDDEN,
                            detail=f"overridden by {winner.scope_label()} node {winner.node_id}",
                        )
                    )

        # 2. Score all eligible active candidates deterministically.
        scored_list = self._scorer.score_candidates(
            query,
            list(active_by_id.values()),
            bm25_raw_by_id=bm25_raw_by_id,
            branch=branch,
            as_of=effective_as_of,
            config=cfg,
        )
        scored_by_id: dict[str, ScoredCandidate] = {sc.node.node_id: sc for sc in scored_list}

        # 2b. Precompute per-candidate packing token costs (rendered line vs content estimate).
        if budget_mode == "exact":
            nl_overhead = max(
                0,
                self._tokenizer.count_tokens("a\nb")
                - self._tokenizer.count_tokens("a")
                - self._tokenizer.count_tokens("b"),
            )
            line_cost_by_id: dict[str, int] = {
                sc.node.node_id: self._rendered_line_tokens(sc.node)
                for sc in scored_list
            }
            pack_cost_by_id: dict[str, int] = {
                nid: cost + nl_overhead for nid, cost in line_cost_by_id.items()
            }
            effective_budget = max_tokens + nl_overhead if max_tokens > 0 else 0
        else:
            nl_overhead = 0
            line_cost_by_id = {
                sc.node.node_id: max(1, sc.node.token_count) for sc in scored_list
            }
            pack_cost_by_id = dict(line_cost_by_id)
            effective_budget = max_tokens

        # 3. Partition pinned, low-score, and packable candidates.
        pinned_candidates: list[ScoredCandidate] = []
        packable_candidates: list[ScoredCandidate] = []
        low_score_candidates: dict[str, ScoredCandidate] = {}

        for sc in scored_list:
            if sc.node.pinned:
                pinned_candidates.append(sc)
            elif sc.score.final_score < min_score:
                low_score_candidates[sc.node.node_id] = sc
            else:
                packable_candidates.append(sc)

        # 4. Pack within strict budget ceiling.
        selected_map: dict[str, CompiledItem] = {}
        used_pack_tokens = 0

        # 4a. Pinned items have highest priority, still respecting max_tokens strictly.
        for sc in pinned_candidates:
            nid = sc.node.node_id
            line_cost = line_cost_by_id[nid]
            pack_cost = pack_cost_by_id[nid]
            if effective_budget > 0 and used_pack_tokens + pack_cost <= effective_budget:
                selected_map[nid] = CompiledItem(
                    node=sc.node,
                    token_cost=line_cost,
                    score=sc.score,
                    reason="pinned",
                )
                used_pack_tokens += pack_cost
            else:
                _record_eviction(
                    EvictedItem(
                        node_id=nid,
                        layer=sc.node.layer,
                        branch=sc.node.branch,
                        content=sc.node.content,
                        token_cost=line_cost,
                        score=sc.score.final_score,
                        reason=EvictionReason.BUDGET_EXCEEDED,
                        detail="pinned node exceeds remaining token budget",
                    )
                )

        # 4b. Pack non-pinned eligible candidates with chosen packing algorithm.
        remaining_budget = effective_budget - used_pack_tokens
        if packable_candidates and remaining_budget > 0:
            if packing == "knapsack":
                chosen = self._pack_knapsack(
                    packable_candidates, remaining_budget, pack_cost_by_id
                )
            else:
                chosen = self._pack_greedy(
                    packable_candidates, remaining_budget, pack_cost_by_id
                )
            for sc in chosen:
                nid = sc.node.node_id
                line_cost = line_cost_by_id[nid]
                pack_cost = pack_cost_by_id[nid]
                selected_map[nid] = CompiledItem(
                    node=sc.node,
                    token_cost=line_cost,
                    score=sc.score,
                    reason="ranked",
                )
                used_pack_tokens += pack_cost

        # 4c. Pull in causal prerequisites of selected items where budget allows.
        if include_causal_deps and selected_map and max_causal_depth > 0:
            used_pack_tokens = self._pull_causal_dependencies(
                selected_map=selected_map,
                scored_by_id=scored_by_id,
                branch=branch,
                effective_budget=effective_budget,
                used_pack_tokens=used_pack_tokens,
                max_causal_depth=max_causal_depth,
                budget_mode=budget_mode,
                nl_overhead=nl_overhead,
                line_cost_by_id=line_cost_by_id,
            )

        # 4d. Account for every unselected active candidate cleanly in receipt.evicted.
        for sc in scored_list:
            nid = sc.node.node_id
            if nid in selected_map:
                continue
            cost = line_cost_by_id[nid]
            if nid in low_score_candidates:
                _record_eviction(
                    EvictedItem(
                        node_id=nid,
                        layer=sc.node.layer,
                        branch=sc.node.branch,
                        content=sc.node.content,
                        token_cost=cost,
                        score=sc.score.final_score,
                        reason=EvictionReason.LOW_SCORE,
                        detail=f"score {sc.score.final_score:.6f} < min_score {min_score:.6f}",
                    )
                )
            else:
                rem = max(0, effective_budget - used_pack_tokens)
                _record_eviction(
                    EvictedItem(
                        node_id=nid,
                        layer=sc.node.layer,
                        branch=sc.node.branch,
                        content=sc.node.content,
                        token_cost=cost,
                        score=sc.score.final_score,
                        reason=EvictionReason.BUDGET_EXCEEDED,
                        detail=f"requires {cost} tokens; remaining budget {rem}",
                    )
                )

        # 5. Finalize deterministic ordering, post-render verification/trim, edges, and hash.
        selected_list = sorted(
            selected_map.values(),
            key=lambda item: (
                0 if item.node.pinned else 1,
                -item.score.final_score,
                item.node.node_id,
            ),
        )
        trimmed_items = 0
        omitted_edges = 0

        if budget_mode == "exact":
            selected_list = self._sanitize_causal_anchors(selected_list)
            items_text = self._render_items(selected_list)
            actual_items_tokens = self._count_rendered(items_text)

            # Second-pass verification: trim deterministically if rendered text exceeds max_tokens
            # (e.g. non-additive BPE merges, newline boundaries, or cause_of header growth).
            while actual_items_tokens > max_tokens and selected_list:
                victim = min(
                    selected_list,
                    key=lambda it: (
                        1 if it.node.pinned else 0,
                        it.score.final_score,
                        -it.token_cost,
                        it.node.node_id,
                    ),
                )
                selected_list = [
                    it for it in selected_list if it.node.node_id != victim.node.node_id
                ]
                trimmed_items += 1
                _record_eviction(
                    EvictedItem(
                        node_id=victim.node.node_id,
                        layer=victim.node.layer,
                        branch=victim.node.branch,
                        content=victim.node.content,
                        token_cost=victim.token_cost,
                        score=victim.score.final_score,
                        reason=EvictionReason.BUDGET_EXCEEDED,
                        detail=(
                            f"trimmed in post-render budget verification "
                            f"({actual_items_tokens} > {max_tokens})"
                        ),
                    )
                )
                selected_list = self._sanitize_causal_anchors(selected_list)
                items_text = self._render_items(selected_list)
                actual_items_tokens = self._count_rendered(items_text)

            # Refresh each kept item's exact rendered line cost.
            ordered_included = tuple(
                CompiledItem(
                    node=it.node,
                    token_cost=self._rendered_line_tokens(
                        it.node,
                        reason=it.reason,
                        causal_anchor_id=it.causal_anchor_id,
                    ),
                    score=it.score,
                    reason=it.reason,
                    causal_anchor_id=it.causal_anchor_id,
                )
                for it in selected_list
            )

            included_ids = [item.node.node_id for item in ordered_included]
            candidate_edges = sorted(
                self._storage.get_edges_between(included_ids, branch=branch),
                key=lambda e: (
                    _EDGE_RENDER_PRIORITY.get(e.edge_type, 99),
                    e.source_id,
                    e.target_id,
                    e.edge_type.value,
                    e.edge_id,
                ),
            )
            current_text = items_text
            kept_edges: list[CausalEdge] = []
            for edge in candidate_edges:
                edge_line = self._render_edge_line(edge)
                trial_text = f"{current_text}\n{edge_line}" if current_text else edge_line
                if self._count_rendered(trial_text) <= max_tokens:
                    current_text = trial_text
                    kept_edges.append(edge)
                else:
                    omitted_edges += 1

            bundle_edges = tuple(kept_edges)
            rendered_text = current_text
            rendered_tokens = self._count_rendered(rendered_text)
            assert rendered_tokens <= max_tokens, (
                f"Rendered token ceiling exceeded: {rendered_tokens} > {max_tokens}"
            )
            content_tokens = sum(max(1, item.node.token_count) for item in ordered_included)
            used_tokens = rendered_tokens
        else:
            ordered_included = tuple(selected_list)
            content_tokens = sum(item.token_cost for item in ordered_included)
            assert content_tokens <= max_tokens, (
                f"Estimated content token ceiling exceeded: {content_tokens} > {max_tokens}"
            )
            included_ids = [item.node.node_id for item in ordered_included]
            bundle_edges = tuple(self._storage.get_edges_between(included_ids, branch=branch))
            rendered_text = self._render_context(ordered_included, bundle_edges)
            rendered_tokens = self._count_rendered(rendered_text)
            used_tokens = content_tokens

        ordered_evicted = tuple(
            sorted(
                evicted,
                key=lambda ev: (ev.reason.value, -ev.score, ev.branch, ev.node_id),
            )
        )

        determinism_hash = self._compute_determinism_hash(
            query=query,
            branch=branch,
            as_of=effective_as_of,
            max_tokens=max_tokens,
            used_tokens=used_tokens,
            rendered_tokens=rendered_tokens,
            content_tokens=content_tokens,
            packing=packing,
            budget_mode=budget_mode,
            tokenizer_name=tokenizer_name,
            tokenizer_mode=tokenizer_mode,
            included=ordered_included,
            evicted=ordered_evicted,
            edges=bundle_edges,
            text=rendered_text,
        )

        compile_ms = (time.perf_counter() - t0) * 1000.0
        receipt = ProvenanceReceipt(
            query=query,
            branch=branch,
            as_of=effective_as_of,
            max_tokens=max_tokens,
            used_tokens=used_tokens,
            rendered_tokens=rendered_tokens,
            content_tokens=content_tokens,
            budget_mode=budget_mode,
            tokenizer_name=tokenizer_name,
            tokenizer_mode=tokenizer_mode,
            total_candidates=len(ordered_included) + len(ordered_evicted),
            packing=packing,
            included=ordered_included,
            evicted=ordered_evicted,
            causal_edges=bundle_edges,
            determinism_hash=determinism_hash,
            compile_ms=compile_ms,
            omitted_edges=omitted_edges,
            trimmed_items=trimmed_items,
        )
        return ContextBundle(
            text=rendered_text,
            items=ordered_included,
            edges=bundle_edges,
            receipt=receipt,
            max_tokens=max_tokens,
            used_tokens=used_tokens,
            rendered_tokens=rendered_tokens,
            content_tokens=content_tokens,
            budget_mode=budget_mode,
            tokenizer_name=tokenizer_name,
            tokenizer_mode=tokenizer_mode,
        )

    def explain_query(
        self,
        query: str,
        *,
        max_tokens: int = 2048,
        branch: str = "main",
        project: str | None = None,
        workspace: str | None = None,
        session: str | None = None,
        scope: MemoryScope | str | None = None,
        scope_id: str | None = None,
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
    ) -> QueryExplanation:
        """Explain why each memory was selected or excluded for a retrieval query."""
        bundle = self.compile(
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
        selected = tuple(
            QueryExplainSelected(
                node_id=item.node.node_id,
                memory=item.node.content,
                layer=item.node.layer,
                score=item.score.final_score,
                token_cost=item.token_cost,
                reason=self._classify_selection_reason(item),
                causal_anchor_id=item.causal_anchor_id,
                score_breakdown=item.score,
            )
            for item in bundle.items
        )
        excluded = tuple(
            QueryExplainExcluded(
                node_id=ev.node_id,
                memory=ev.content,
                layer=ev.layer,
                branch=ev.branch,
                score=ev.score,
                token_cost=ev.token_cost,
                reason=ev.reason,
                detail=ev.detail,
            )
            for ev in bundle.receipt.evicted
        )
        return QueryExplanation(
            query=query,
            branch=bundle.receipt.branch,
            as_of=bundle.receipt.as_of,
            budget=bundle.max_tokens,
            used_tokens=bundle.used_tokens,
            rendered_tokens=bundle.rendered_tokens,
            content_tokens=bundle.content_tokens,
            budget_mode=bundle.budget_mode,
            tokenizer_name=bundle.tokenizer_name,
            tokenizer_mode=bundle.tokenizer_mode,
            determinism_hash=bundle.receipt.determinism_hash,
            selected=selected,
            excluded=excluded,
            causal_edges=bundle.edges,
        )

    @staticmethod
    def _classify_selection_reason(item: CompiledItem) -> str:
        if item.reason == "causal_dependency":
            return "causal_dependency"
        node = item.node
        if node.pinned:
            tag_set = {t.lower() for t in node.tags}
            subj_low = node.subject.lower()
            if (
                "preference" in tag_set
                or "user_preference" in tag_set
                or "user" in subj_low
                or "pref" in subj_low
            ):
                return "user_preference"
            return "pinned_invariant"
        if item.score.vector_score > 0.0:
            return "semantic_match"
        if node.layer == MemoryLayer.SEMANTIC and (
            item.score.bm25_score > 0.0 or item.score.tfidf_score > 0.0
        ):
            return "semantic_match"
        if item.score.bm25_score > 0.0 or item.score.tfidf_score > 0.0:
            return "lexical_match"
        if node.layer == MemoryLayer.WORKING:
            return "working_context"
        return "recent_context"

    def _count_rendered(self, text: str) -> int:
        if not text:
            return 0
        return max(0, int(self._tokenizer.count_tokens(text)))

    def _rendered_line_tokens(
        self,
        node: MemoryNode,
        *,
        reason: str = "ranked",
        causal_anchor_id: str | None = None,
    ) -> int:
        line = self._render_node_line(
            node,
            reason=reason,
            causal_anchor_id=causal_anchor_id,
        )
        return max(1, self._count_rendered(line))

    @staticmethod
    def _sanitize_causal_anchors(items: Sequence[CompiledItem]) -> list[CompiledItem]:
        kept_ids = {it.node.node_id for it in items}
        cleaned: list[CompiledItem] = []
        for it in items:
            if it.causal_anchor_id is not None and it.causal_anchor_id not in kept_ids:
                cleaned.append(
                    CompiledItem(
                        node=it.node,
                        token_cost=it.token_cost,
                        score=it.score,
                        reason="pinned" if it.node.pinned else "ranked",
                        causal_anchor_id=None,
                    )
                )
            else:
                cleaned.append(it)
        return cleaned

    @staticmethod
    def _pack_greedy(
        candidates: Sequence[ScoredCandidate],
        budget: int,
        cost_by_id: dict[str, int],
    ) -> list[ScoredCandidate]:
        ordered = sorted(candidates, key=lambda sc: (-sc.score.final_score, sc.node.node_id))
        chosen: list[ScoredCandidate] = []
        used = 0
        for sc in ordered:
            cost = cost_by_id[sc.node.node_id]
            if used + cost <= budget:
                chosen.append(sc)
                used += cost
        return chosen

    @staticmethod
    def _pack_knapsack(
        candidates: Sequence[ScoredCandidate],
        budget: int,
        cost_by_id: dict[str, int],
    ) -> list[ScoredCandidate]:
        ordered = sorted(candidates, key=lambda sc: (-sc.score.final_score, sc.node.node_id))
        fitting = [sc for sc in ordered if cost_by_id[sc.node.node_id] <= budget]
        if not fitting:
            return []
        if sum(cost_by_id[sc.node.node_id] for sc in fitting) <= budget:
            return fitting

        n = len(fitting)
        if n * budget <= _KNAPSACK_DP_CELL_LIMIT:
            # Exact deterministic 0/1 knapsack DP with integer micro-score weights.
            weights = [cost_by_id[sc.node.node_id] for sc in fitting]
            values = [max(1, int(round(sc.score.final_score * 1_000_000))) for sc in fitting]

            dp: list[int] = [0] * (budget + 1)
            take: list[bytearray] = [bytearray(budget + 1) for _ in range(n)]

            for i in range(n):
                w = weights[i]
                v = values[i]
                row_take = take[i]
                for cap in range(budget, w - 1, -1):
                    cand_val = dp[cap - w] + v
                    if cand_val > dp[cap]:
                        dp[cap] = cand_val
                        row_take[cap] = 1

            chosen_indices: list[int] = []
            cap = budget
            for i in range(n - 1, -1, -1):
                if take[i][cap]:
                    chosen_indices.append(i)
                    cap -= weights[i]
            chosen_indices.reverse()
            return [fitting[i] for i in chosen_indices]

        # Deterministic 1/2-approximation fallback for very large budgets.
        by_density = sorted(
            fitting,
            key=lambda sc: (
                -(sc.score.final_score / max(1, cost_by_id[sc.node.node_id])),
                -sc.score.final_score,
                sc.node.node_id,
            ),
        )
        pack_a: list[ScoredCandidate] = []
        used_a = 0
        for sc in by_density:
            cost = cost_by_id[sc.node.node_id]
            if used_a + cost <= budget:
                pack_a.append(sc)
                used_a += cost

        pack_b = ContextCompiler._pack_greedy(fitting, budget, cost_by_id)
        val_a = sum(sc.score.final_score for sc in pack_a)
        val_b = sum(sc.score.final_score for sc in pack_b)
        return pack_a if val_a >= val_b else pack_b

    def _pull_causal_dependencies(
        self,
        *,
        selected_map: dict[str, CompiledItem],
        scored_by_id: dict[str, ScoredCandidate],
        branch: str,
        effective_budget: int,
        used_pack_tokens: int,
        max_causal_depth: int,
        budget_mode: BudgetMode,
        nl_overhead: int,
        line_cost_by_id: dict[str, int],
    ) -> int:
        """Pull direct causal ancestors of selected nodes if budget allows."""
        anchors = sorted(
            selected_map.values(),
            key=lambda item: (0 if item.node.pinned else 1, -item.score.final_score, item.node.node_id),
        )
        protected_ids: set[str] = {item.node.node_id for item in anchors if item.node.pinned}
        batch_anc = self._graph.batch_ancestor_distances(
            [a.node.node_id for a in anchors],
            branch=branch,
            max_depth=max_causal_depth,
            edge_types=CAUSAL_CHAIN_EDGE_TYPES,
        )

        for anchor in anchors:
            if anchor.node.node_id not in selected_map:
                continue
            anc_dist = batch_anc.get(anchor.node.node_id, {})
            ordered_ancs = sorted(anc_dist.keys(), key=lambda nid: (anc_dist[nid], nid))
            for anc_id in ordered_ancs:
                if anc_id in selected_map:
                    protected_ids.add(anc_id)
                    existing = selected_map[anc_id]
                    if (
                        existing.reason == "ranked"
                        and existing.score.bm25_score == 0.0
                        and existing.score.tfidf_score == 0.0
                    ):
                        new_line_cost = (
                            self._rendered_line_tokens(
                                existing.node,
                                reason="causal_dependency",
                                causal_anchor_id=anchor.node.node_id,
                            )
                            if budget_mode == "exact"
                            else existing.token_cost
                        )
                        delta = new_line_cost - existing.token_cost
                        if used_pack_tokens + delta <= effective_budget:
                            selected_map[anc_id] = CompiledItem(
                                node=existing.node,
                                token_cost=new_line_cost,
                                score=existing.score,
                                reason="causal_dependency",
                                causal_anchor_id=anchor.node.node_id,
                            )
                            used_pack_tokens += delta
                    continue

                anc_sc = scored_by_id.get(anc_id)
                if anc_sc is None:
                    continue
                if budget_mode == "exact":
                    anc_line_cost = self._rendered_line_tokens(
                        anc_sc.node,
                        reason="causal_dependency",
                        causal_anchor_id=anchor.node.node_id,
                    )
                    anc_pack_cost = anc_line_cost + nl_overhead
                else:
                    anc_line_cost = line_cost_by_id.get(anc_id, max(1, anc_sc.node.token_count))
                    anc_pack_cost = anc_line_cost

                if used_pack_tokens + anc_pack_cost <= effective_budget:
                    selected_map[anc_id] = CompiledItem(
                        node=anc_sc.node,
                        token_cost=anc_line_cost,
                        score=anc_sc.score,
                        reason="causal_dependency",
                        causal_anchor_id=anchor.node.node_id,
                    )
                    used_pack_tokens += anc_pack_cost
                    protected_ids.add(anc_id)
                    continue

                # Try evicting strictly lower-value, non-pinned, non-protected leaf items
                # if the anchor itself has strong relevance and swapping preserves total utility.
                needed = (used_pack_tokens + anc_pack_cost) - effective_budget
                evictable = sorted(
                    [
                        item
                        for item in selected_map.values()
                        if item.node.node_id not in protected_ids
                        and item.node.node_id != anchor.node.node_id
                        and not item.node.pinned
                        and item.score.final_score < anchor.score.final_score * 0.5
                    ],
                    key=lambda item: (item.score.final_score, item.node.node_id),
                )
                reclaimed = 0
                to_drop: list[str] = []
                for victim in evictable:
                    to_drop.append(victim.node.node_id)
                    reclaimed += victim.token_cost + nl_overhead
                    if reclaimed >= needed:
                        break
                if reclaimed >= needed:
                    for victim_id in to_drop:
                        popped = selected_map.pop(victim_id)
                        used_pack_tokens -= popped.token_cost + nl_overhead
                    selected_map[anc_id] = CompiledItem(
                        node=anc_sc.node,
                        token_cost=anc_line_cost,
                        score=anc_sc.score,
                        reason="causal_dependency",
                        causal_anchor_id=anchor.node.node_id,
                    )
                    used_pack_tokens += anc_pack_cost
                    protected_ids.add(anc_id)

        return used_pack_tokens

    @staticmethod
    def _render_node_line(
        node: MemoryNode,
        *,
        reason: str = "ranked",
        causal_anchor_id: str | None = None,
    ) -> str:
        flags: list[str] = [node.layer.value, node.node_id]
        if node.pinned:
            flags.append("pinned")
        if reason == "causal_dependency" and causal_anchor_id:
            flags.append(f"cause_of:{causal_anchor_id}")
        header = "|".join(flags)
        if node.subject:
            subj_part = (
                f"({node.subject} {node.predicate} {node.value}) ".strip() + " "
                if node.predicate or node.value
                else f"({node.subject}) "
            )
        else:
            subj_part = ""
        return f"[{header}] {subj_part}{node.content}"

    @classmethod
    def _render_item_line(cls, item: CompiledItem) -> str:
        return cls._render_node_line(
            item.node,
            reason=item.reason,
            causal_anchor_id=item.causal_anchor_id,
        )

    @staticmethod
    def _render_edge_line(edge: CausalEdge) -> str:
        return f"[edge] {edge.source_id} --{edge.edge_type.value}--> {edge.target_id}"

    @classmethod
    def _render_items(cls, items: Sequence[CompiledItem]) -> str:
        if not items:
            return ""
        return "\n".join(cls._render_item_line(item) for item in items)

    @classmethod
    def _render_context(
        cls,
        items: Sequence[CompiledItem],
        edges: Sequence[CausalEdge],
    ) -> str:
        if not items:
            return ""
        lines = [cls._render_item_line(item) for item in items]
        for edge in edges:
            lines.append(cls._render_edge_line(edge))
        return "\n".join(lines)

    @staticmethod
    def _compute_determinism_hash(
        *,
        query: str,
        branch: str,
        as_of: float,
        max_tokens: int,
        used_tokens: int,
        rendered_tokens: int,
        content_tokens: int,
        packing: str,
        budget_mode: str,
        tokenizer_name: str,
        tokenizer_mode: str,
        included: Sequence[CompiledItem],
        evicted: Sequence[EvictedItem],
        edges: Sequence[CausalEdge],
        text: str,
    ) -> str:
        payload = canonical_json(
            {
                "query": query,
                "branch": branch,
                "as_of": round(as_of, 6),
                "max_tokens": max_tokens,
                "used_tokens": used_tokens,
                "rendered_tokens": rendered_tokens,
                "content_tokens": content_tokens,
                "packing": packing,
                "budget_mode": budget_mode,
                "tokenizer_name": tokenizer_name,
                "tokenizer_mode": tokenizer_mode,
                "included": [
                    [
                        item.node.node_id,
                        item.token_cost,
                        item.score.final_score,
                        item.reason,
                        item.causal_anchor_id,
                    ]
                    for item in included
                ],
                "evicted": [
                    [ev.branch, ev.node_id, ev.reason.value, ev.score]
                    for ev in evicted
                ],
                "edges": [
                    [e.source_id, e.edge_type.value, e.target_id] for e in edges
                ],
                "text": text,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
