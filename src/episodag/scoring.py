"""Hybrid lexical/vector retrieval and deterministic multiplicative scorer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

from episodag.graph import CausalGraph
from episodag.models import Embedder, MemoryLayer, MemoryNode, ScoreBreakdown
from episodag.storage import Storage, extract_cjk_terms

_TERM_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_CJK_STOP_BIGRAMS: frozenset[str] = frozenset(
    {
        "为什",
        "什么",
        "怎么",
        "怎样",
        "如何",
        "哪个",
        "哪些",
        "是否",
        "可以",
        "一下",
        "一个",
        "我们",
        "你们",
        "他们",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_terms(text: str) -> list[str]:
    """Deterministically tokenize multilingual text (Latin + CJK) into searchable terms."""
    raw_ascii = _TERM_RE.findall(text.lower())
    filtered_ascii = [
        tok for tok in raw_ascii if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())
    ]
    cjk_raw = extract_cjk_terms(text, include_unigrams=False)
    filtered_cjk = [tok for tok in cjk_raw if tok not in _CJK_STOP_BIGRAMS]

    combined = [*filtered_ascii, *filtered_cjk]
    if combined:
        return combined
    return [*raw_ascii, *cjk_raw]


def node_searchable_text(node: MemoryNode) -> str:
    """Build canonical text representation used for lexical and vector scoring."""
    parts = [node.content]
    if node.subject:
        parts.append(node.subject)
    if node.predicate:
        parts.append(node.predicate)
    if node.value:
        parts.append(node.value)
    if node.tags:
        parts.append(" ".join(node.tags))
    return " ".join(parts)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute deterministic cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def normalize_bm25(raw_bm25: float | None, *, max_pos: float | None = None) -> float:
    """Map SQLite FTS5 BM25 score (more negative = stronger match) into ``[0, 1]``.

    Combines smooth absolute saturation ``pos / (4 + pos)`` with query-relative
    scaling ``pos / max_pos`` (when provided) so multi-term exact hits separate
    cleanly from weak single-term matches while remaining strictly deterministic.
    """
    if raw_bm25 is None:
        return 0.0
    pos = max(0.0, -raw_bm25)
    if pos == 0.0:
        return 0.0
    abs_norm = pos / (2.0 + pos)
    if max_pos is not None and max_pos > 0.0:
        rel_norm = min(1.0, pos / max_pos)
        return 0.5 * abs_norm + 0.5 * rel_norm
    return abs_norm


@dataclass(frozen=True)
class ScoringConfig:
    """Configuration parameters for deterministic multiplicative scoring."""

    bm25_weight: float = 0.55
    tfidf_weight: float = 0.45
    vector_weight: float = 0.35
    base_relevance: float = 0.02
    causal_boost: float = 0.45
    max_causal_hops: int = 2
    causal_seed_count: int = 12
    half_life_days_working: float = 1.0
    half_life_days_episodic: float = 30.0
    half_life_days_semantic: float = 180.0
    min_temporal_decay: float = 0.05
    min_temporal_decay_episodic: float = 0.45
    min_temporal_decay_semantic: float = 0.70
    pin_multiplier: float = 2.0
    candidate_limit: int = 256
    recent_fallback_limit: int = 32


@dataclass(frozen=True)
class ScoredCandidate:
    """An active memory node paired with its exact score decomposition."""

    node: MemoryNode
    score: ScoreBreakdown
    causal_hop: int | None = None


class TfidfCosineScorer:
    """Built-in zero-dependency deterministic TF-IDF cosine similarity scorer."""

    def score_batch(
        self,
        query: str,
        nodes: Sequence[MemoryNode],
    ) -> dict[str, float]:
        query_terms = tokenize_terms(query)
        if not query_terms or not nodes:
            return {n.node_id: 0.0 for n in nodes}

        # Sort nodes deterministically by node_id so DF/TF sums are order-independent.
        ordered_nodes = sorted(nodes, key=lambda n: n.node_id)
        doc_term_counts: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()

        for node in ordered_nodes:
            terms = tokenize_terms(node_searchable_text(node))
            counts = Counter(terms)
            doc_term_counts[node.node_id] = counts
            for term in counts:
                df[term] += 1

        n_docs = len(ordered_nodes)
        q_counts = Counter(query_terms)

        def _idf(term: str) -> float:
            return math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0

        q_weights: dict[str, float] = {}
        for term in sorted(q_counts.keys()):
            tf = 1.0 + math.log(q_counts[term])
            q_weights[term] = tf * _idf(term)
        q_norm = math.sqrt(math.fsum(w * w for w in q_weights.values()))
        if q_norm == 0.0:
            return {n.node_id: 0.0 for n in ordered_nodes}

        scores: dict[str, float] = {}
        for node in ordered_nodes:
            counts = doc_term_counts[node.node_id]
            if not counts:
                scores[node.node_id] = 0.0
                continue
            d_sq_terms: list[float] = []
            dot_terms: list[float] = []
            for term in sorted(counts.keys()):
                w = (1.0 + math.log(counts[term])) * _idf(term)
                d_sq_terms.append(w * w)
                qw = q_weights.get(term)
                if qw is not None:
                    dot_terms.append(w * qw)
            if not dot_terms:
                scores[node.node_id] = 0.0
                continue
            d_norm = math.sqrt(math.fsum(d_sq_terms))
            dot = math.fsum(dot_terms)
            sim = dot / (q_norm * d_norm) if d_norm > 0.0 else 0.0
            scores[node.node_id] = max(0.0, min(1.0, sim))
        return scores


class HybridScorer:
    """Hybrid BM25 + TF-IDF (+ optional Embedder) multiplicative candidate scorer."""

    def __init__(
        self,
        storage: Storage,
        graph: CausalGraph,
        *,
        embedder: Embedder | None = None,
        config: ScoringConfig | None = None,
    ) -> None:
        self._storage = storage
        self._graph = graph
        self._embedder = embedder
        self._config = config or ScoringConfig()
        self._tfidf = TfidfCosineScorer()

    @property
    def config(self) -> ScoringConfig:
        return self._config

    def score_candidates(
        self,
        query: str,
        candidates: Sequence[MemoryNode],
        *,
        bm25_raw_by_id: dict[str, float],
        branch: str,
        as_of: float,
        config: ScoringConfig | None = None,
    ) -> list[ScoredCandidate]:
        """Compute deterministic multiplicative scores for all active ``candidates``."""
        cfg = config or self._config
        if not candidates:
            return []

        ordered_candidates = sorted(candidates, key=lambda n: n.node_id)
        has_query = bool(tokenize_terms(query))

        # 1. TF-IDF cosine across the candidate set.
        tfidf_scores = self._tfidf.score_batch(query, ordered_candidates) if has_query else {}

        # 2. Optional vector similarity via pluggable Embedder protocol.
        vector_scores: dict[str, float] = {}
        if has_query and self._embedder is not None:
            model_name = str(
                getattr(self._embedder, "model_name", type(self._embedder).__name__)
            )
            q_vec = list(self._embedder.embed(query))
            for node in ordered_candidates:
                cached = self._storage.get_embedding(branch, node.node_id, model_name)
                if cached is None:
                    cached = list(self._embedder.embed(node_searchable_text(node)))
                    self._storage.upsert_embedding(branch, node.node_id, model_name, cached)
                vector_scores[node.node_id] = max(0.0, cosine_similarity(q_vec, cached))

        # 3. Determine top lexical/vector seeds for causal proximity expansion.
        max_bm25_pos = max(
            (max(0.0, -raw) for raw in bm25_raw_by_id.values()),
            default=0.0,
        )
        seed_ids: list[str] = []
        if has_query:
            seed_rank: list[tuple[float, str]] = []
            for node in ordered_candidates:
                bm = normalize_bm25(bm25_raw_by_id.get(node.node_id), max_pos=max_bm25_pos)
                tf = tfidf_scores.get(node.node_id, 0.0)
                vs = vector_scores.get(node.node_id, 0.0)
                lex = max(bm, tf, vs)
                if lex > 0.0:
                    seed_rank.append((-lex, node.node_id))
            seed_rank.sort()
            seed_ids = [nid for _, nid in seed_rank[: cfg.causal_seed_count]]
        else:
            # With empty query, pinned nodes act as causal anchors.
            seed_ids = [n.node_id for n in ordered_candidates if n.pinned][: cfg.causal_seed_count]

        causal_hops = (
            self._graph.causal_distances(seed_ids, branch=branch, max_hops=cfg.max_causal_hops)
            if seed_ids
            else {}
        )

        # 4. Multiplicative score synthesis with strict deterministic tie-breaking.
        scored: list[ScoredCandidate] = []
        for node in ordered_candidates:
            bm25_norm = (
                normalize_bm25(bm25_raw_by_id.get(node.node_id), max_pos=max_bm25_pos)
                if has_query
                else 0.0
            )
            tfidf_val = tfidf_scores.get(node.node_id, 0.0) if has_query else 0.0
            vec_val = vector_scores.get(node.node_id, 0.0) if has_query else 0.0

            text_rel = self._combine_text_relevance(
                has_query=has_query,
                bm25_val=bm25_norm,
                tfidf_val=tfidf_val,
                vec_val=vec_val,
                use_vector=self._embedder is not None,
                cfg=cfg,
            )

            hop = causal_hops.get(node.node_id)
            causal_prox = 1.0 + (cfg.causal_boost / (1.0 + hop)) if hop is not None else 1.0

            decay = self._temporal_decay(node, as_of=as_of, cfg=cfg, has_query=has_query)
            conf_factor = 0.25 + 0.75 * max(0.0, min(1.0, node.confidence))
            pin_boost = cfg.pin_multiplier if node.pinned else 1.0

            final = round(
                text_rel * causal_prox * decay * conf_factor * pin_boost,
                12,
            )
            breakdown = ScoreBreakdown(
                bm25_score=round(bm25_norm, 6),
                tfidf_score=round(tfidf_val, 6),
                vector_score=round(vec_val, 6),
                text_relevance=round(text_rel, 6),
                causal_proximity=round(causal_prox, 6),
                temporal_decay=round(decay, 6),
                confidence_factor=round(conf_factor, 6),
                pin_boost=round(pin_boost, 6),
                final_score=final,
            )
            scored.append(ScoredCandidate(node=node, score=breakdown, causal_hop=hop))

        scored.sort(key=lambda item: (-item.score.final_score, item.node.node_id))
        return scored

    @staticmethod
    def _combine_text_relevance(
        *,
        has_query: bool,
        bm25_val: float,
        tfidf_val: float,
        vec_val: float,
        use_vector: bool,
        cfg: ScoringConfig,
    ) -> float:
        if not has_query:
            return 1.0
        if use_vector:
            total_w = cfg.bm25_weight + cfg.tfidf_weight + cfg.vector_weight
            raw = (
                cfg.bm25_weight * bm25_val
                + cfg.tfidf_weight * tfidf_val
                + cfg.vector_weight * vec_val
            ) / max(1e-9, total_w)
        else:
            total_w = cfg.bm25_weight + cfg.tfidf_weight
            raw = (cfg.bm25_weight * bm25_val + cfg.tfidf_weight * tfidf_val) / max(1e-9, total_w)
        return cfg.base_relevance + (1.0 - cfg.base_relevance) * max(0.0, min(1.0, raw))

    @staticmethod
    def _temporal_decay(
        node: MemoryNode,
        *,
        as_of: float,
        cfg: ScoringConfig,
        has_query: bool = True,
    ) -> float:
        anchor_ts = node.valid_from
        if node.last_verified is not None and node.last_verified <= as_of:
            anchor_ts = max(anchor_ts, node.last_verified)
        age_days = max(0.0, (as_of - anchor_ts) / 86400.0)
        if node.layer == MemoryLayer.WORKING:
            half_life = cfg.half_life_days_working
            floor = cfg.min_temporal_decay
        elif node.layer == MemoryLayer.SEMANTIC:
            half_life = cfg.half_life_days_semantic
            floor = cfg.min_temporal_decay_semantic if has_query else cfg.min_temporal_decay
        else:
            half_life = cfg.half_life_days_episodic
            floor = cfg.min_temporal_decay_episodic if has_query else cfg.min_temporal_decay
        if half_life <= 0.0:
            return 1.0
        raw_decay = math.exp(-math.log(2.0) * age_days / half_life)
        scaled = floor + (1.0 - floor) * raw_decay
        return max(floor, min(1.0, scaled))
