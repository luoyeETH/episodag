"""episodag: Deterministic SQLite causal-episodic memory and context compiler."""

from __future__ import annotations

__version__ = "0.1.0"

from episodag.branching import BranchManager
from episodag.compiler import ContextCompiler, PackingMode
from episodag.graph import CausalGraph, beliefs_contradict
from episodag.mcp_server import MCPServer
from episodag.memory import Episodag
from episodag.models import (
    DAG_EDGE_TYPES,
    BranchDiff,
    BranchError,
    BranchInfo,
    CausalEdge,
    CompiledItem,
    ContextBundle,
    CycleError,
    DefaultTokenizer,
    EdgeType,
    Embedder,
    EpisodagError,
    EvictedItem,
    EvictionReason,
    Explanation,
    GCReport,
    MemoryLayer,
    MemoryNode,
    MergeConflict,
    MergeConflictError,
    MergeResult,
    MergeStrategy,
    NodeModification,
    NodeNotFoundError,
    ProvenanceReceipt,
    SchemaMigrationError,
    ScoreBreakdown,
    SnapshotInfo,
    StoreStats,
    Tokenizer,
)
from episodag.scoring import HybridScorer, ScoredCandidate, ScoringConfig, TfidfCosineScorer
from episodag.storage import SCHEMA_VERSION, Storage

__all__ = [
    "BranchDiff",
    "BranchError",
    "BranchInfo",
    "BranchManager",
    "CausalEdge",
    "CausalGraph",
    "CompiledItem",
    "ContextBundle",
    "ContextCompiler",
    "CycleError",
    "DAG_EDGE_TYPES",
    "DefaultTokenizer",
    "EdgeType",
    "Embedder",
    "Episodag",
    "EpisodagError",
    "EvictedItem",
    "EvictionReason",
    "Explanation",
    "GCReport",
    "HybridScorer",
    "MCPServer",
    "MemoryLayer",
    "MemoryNode",
    "MergeConflict",
    "MergeConflictError",
    "MergeResult",
    "MergeStrategy",
    "NodeModification",
    "NodeNotFoundError",
    "PackingMode",
    "ProvenanceReceipt",
    "SCHEMA_VERSION",
    "SchemaMigrationError",
    "ScoreBreakdown",
    "ScoredCandidate",
    "ScoringConfig",
    "SnapshotInfo",
    "Storage",
    "StoreStats",
    "TfidfCosineScorer",
    "Tokenizer",
    "__version__",
    "beliefs_contradict",
]
