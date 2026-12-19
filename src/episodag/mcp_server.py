"""Zero-dependency stdio JSON-RPC 2.0 MCP server exposing episodag memory tools."""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from episodag import __version__
from episodag.memory import Episodag
from episodag.models import (
    CycleError,
    EpisodagError,
    MergeConflictError,
    MergeStrategy,
)

DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "memory_ingest",
            "description": (
                "Ingest a memory node into working, episodic, or bi-temporal semantic storage "
                "with optional causal links and automatic belief contradiction supersession."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Memory text content."},
                    "layer": {
                        "type": "string",
                        "enum": ["working", "episodic", "semantic"],
                        "default": "episodic",
                    },
                    "branch": {"type": "string", "description": "Target branch (defaults to active)."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                        "default": "global",
                    },
                    "scope_id": {"type": "string", "description": "Identifier for workspace/project/session scope."},
                    "source": {
                        "type": "string",
                        "enum": ["explicit_user_statement", "agent_inferred", "external_document"],
                        "default": "explicit_user_statement",
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": ["preference", "decision", "fact", "episode", "failure", "task"],
                    },
                    "last_verified": {"type": ["string", "number"]},
                    "subject": {"type": "string", "description": "Entity or topic key for beliefs."},
                    "predicate": {"type": "string", "description": "Relation/attribute key for beliefs."},
                    "value": {"type": "string", "description": "Canonical value for contradiction checks."},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 1.0},
                    "pinned": {"type": "boolean", "default": False},
                    "valid_from": {"type": ["string", "number"], "description": "ISO-8601 UTC or Unix epoch."},
                    "recorded_at": {"type": ["string", "number"], "description": "ISO-8601 UTC or Unix epoch."},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "caused_by": {"type": "array", "items": {"type": "string"}},
                    "derived_from": {"type": "array", "items": {"type": "string"}},
                    "supports": {"type": "array", "items": {"type": "string"}},
                    "auto_supersede": {"type": "boolean", "default": True},
                    "node_id": {"type": "string", "description": "Optional explicit node ID."},
                    "metadata": {"type": "object"},
                },
                "required": ["content"],
            },
        },
        {
            "name": "memory_link",
            "description": "Create a typed causal edge between two memory nodes with DAG cycle enforcement.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "edge_type": {
                        "type": "string",
                        "enum": ["caused_by", "supports", "contradicts", "supersedes", "derived_from"],
                    },
                    "branch": {"type": "string"},
                    "weight": {"type": "number", "default": 1.0},
                    "metadata": {"type": "object"},
                },
                "required": ["source_id", "target_id", "edge_type"],
            },
        },
        {
            "name": "memory_compile",
            "description": (
                "Deterministically compile a token-bounded context bundle under max_tokens "
                "and return an exact inclusion/eviction provenance receipt."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Task or retrieval query."},
                    "project": {"type": "string", "description": "Optional project filter (keeps global preferences)."},
                    "workspace": {"type": "string", "description": "Optional workspace scope filter."},
                    "session": {"type": "string", "description": "Optional session scope filter."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 1024},
                    "branch": {"type": "string"},
                    "as_of": {"type": ["string", "number"], "description": "Bi-temporal valid-time instant."},
                    "recorded_as_of": {"type": ["string", "number"], "description": "Bi-temporal system-time instant."},
                    "include_causal_deps": {"type": "boolean", "default": True},
                    "max_causal_depth": {"type": "integer", "minimum": 0, "default": 2},
                    "min_score": {"type": "number", "minimum": 0.0, "default": 0.0},
                    "layers": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["working", "episodic", "semantic"]},
                    },
                    "packing": {"type": "string", "enum": ["knapsack", "greedy"], "default": "knapsack"},
                    "budget_mode": {
                        "type": "string",
                        "enum": ["exact", "estimated"],
                        "default": "exact",
                        "description": "Strict rendered-text ceiling ('exact') or fast content estimate ('estimated').",
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": "memory_explain",
            "description": (
                "Explain either a specific memory node's causal lineage (via node_id) "
                "or why memories were selected and excluded for a natural-language query (via query)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Target memory node ID for causal lineage."},
                    "query": {"type": "string", "description": "Natural-language query for retrieval explanation."},
                    "project": {"type": "string", "description": "Optional project filter for query explanation."},
                    "workspace": {"type": "string"},
                    "session": {"type": "string"},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "branch": {"type": "string"},
                    "as_of": {"type": ["string", "number"]},
                    "recorded_as_of": {"type": ["string", "number"]},
                    "max_depth": {"type": "integer", "minimum": 1, "default": 12},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 2048},
                    "packing": {"type": "string", "enum": ["knapsack", "greedy"], "default": "knapsack"},
                    "budget_mode": {"type": "string", "enum": ["exact", "estimated"], "default": "exact"},
                    "min_score": {"type": "number", "minimum": 0.0, "default": 0.0},
                    "include_causal_deps": {"type": "boolean", "default": True},
                    "layers": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["working", "episodic", "semantic"]},
                    },
                },
            },
        },
        {
            "name": "memory_branch",
            "description": (
                "Perform Git-like memory branch operations: list, fork, checkout, snapshot, "
                "list_snapshots, rollback, merge, or delete."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list",
                            "fork",
                            "checkout",
                            "snapshot",
                            "list_snapshots",
                            "rollback",
                            "merge",
                            "delete",
                        ],
                    },
                    "branch": {"type": "string", "description": "Branch name for fork/checkout/snapshot/delete."},
                    "from_branch": {"type": "string", "description": "Base branch for fork."},
                    "source": {"type": "string", "description": "Source branch for merge."},
                    "target": {"type": "string", "description": "Target branch for merge."},
                    "strategy": {
                        "type": "string",
                        "enum": ["fail_on_conflict", "ours", "theirs", "latest_timestamp"],
                        "default": "fail_on_conflict",
                    },
                    "snapshot_id": {"type": "string", "description": "Snapshot ID for rollback."},
                    "label": {"type": "string", "description": "Optional snapshot label or branch description."},
                },
                "required": ["action"],
            },
        },
        {
            "name": "memory_diff",
            "description": "Compute a structural and semantic conflict diff between two memory branches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch_a": {"type": "string"},
                    "branch_b": {"type": "string"},
                },
                "required": ["branch_a", "branch_b"],
            },
        },
        {
            "name": "memory_stats",
            "description": "Return storage, schema, branch, layer, edge, checkpoint, and snapshot telemetry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch": {"type": "string"},
                },
            },
        },
        # ---- Streamlined v0.6.0 cross-agent workflow tools ----
        {
            "name": "remember",
            "description": (
                "Save a memory with ergonomic layer inference, project/scope routing, "
                "causal lineage links, and provenance metadata."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Memory text content."},
                    "project": {"type": "string", "description": "Project identifier (e.g. 'my-app')."},
                    "workspace": {"type": "string", "description": "Workspace identifier."},
                    "session": {"type": "string", "description": "Session identifier."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                        "description": "Optional scope label (auto-inferred when omitted).",
                    },
                    "scope_id": {"type": "string", "description": "Explicit identifier for workspace/project/session scope."},
                    "kind": {
                        "type": "string",
                        "description": (
                            "Optional semantic role: decision, preference, issue, bug, failure, "
                            "failed_attempt, completed_task, pending_task, next_step, fact, episode."
                        ),
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": ["preference", "decision", "fact", "episode", "failure", "task"],
                    },
                    "layer": {
                        "type": "string",
                        "enum": ["working", "episodic", "semantic"],
                        "description": "Optional explicit layer (auto-inferred from kind/subject when omitted).",
                    },
                    "branch": {"type": "string"},
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "value": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 1.0},
                    "pinned": {"type": "boolean", "default": False},
                    "agent": {"type": "string", "description": "Originating agent/model (e.g. 'claude-code')."},
                    "source": {
                        "type": "string",
                        "enum": ["explicit_user_statement", "agent_inferred", "external_document"],
                        "description": "Trust provenance source tier.",
                    },
                    "last_verified": {"type": ["string", "number"]},
                    "files": {"type": "array", "items": {"type": "string"}},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "valid_from": {"type": ["string", "number"]},
                    "recorded_at": {"type": ["string", "number"]},
                    "caused_by": {"type": "array", "items": {"type": "string"}},
                    "derived_from": {"type": "array", "items": {"type": "string"}},
                    "supports": {"type": "array", "items": {"type": "string"}},
                    "auto_supersede": {"type": "boolean", "default": True},
                    "node_id": {"type": "string"},
                    "metadata": {"type": "object"},
                },
                "required": ["content"],
            },
        },
        {
            "name": "recall",
            "description": (
                "Retrieve and compile a deterministic token-bounded context bundle for a query, "
                "optionally scoped to a project while preserving global durable preferences."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Task or retrieval query."},
                    "project": {"type": "string", "description": "Optional project filter."},
                    "workspace": {"type": "string", "description": "Optional workspace scope filter."},
                    "session": {"type": "string", "description": "Optional session scope filter."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 1024},
                    "branch": {"type": "string"},
                    "as_of": {"type": ["string", "number"]},
                    "recorded_as_of": {"type": ["string", "number"]},
                    "include_causal_deps": {"type": "boolean", "default": True},
                    "max_causal_depth": {"type": "integer", "minimum": 0, "default": 2},
                    "min_score": {"type": "number", "minimum": 0.0, "default": 0.0},
                    "layers": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["working", "episodic", "semantic"]},
                    },
                    "packing": {"type": "string", "enum": ["knapsack", "greedy"], "default": "knapsack"},
                    "budget_mode": {"type": "string", "enum": ["exact", "estimated"], "default": "exact"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "forget",
            "description": (
                "Safely soft-close (default, audit-preserving) or hard-prune targeted memory node(s) "
                "by node_id or subject while protecting pinned invariants and causal ancestors."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Target memory node ID."},
                    "subject": {"type": "string", "description": "Target belief subject key."},
                    "predicate": {"type": "string", "description": "Optional predicate filter with subject."},
                    "branch": {"type": "string"},
                    "hard": {
                        "type": "boolean",
                        "default": False,
                        "description": "Permanently delete instead of soft-closing with valid_to.",
                    },
                    "force": {
                        "type": "boolean",
                        "default": False,
                        "description": "Override pinned and causal-ancestor safety guards.",
                    },
                    "reason": {"type": "string", "description": "Optional audit reason for forgetting."},
                    "as_of": {"type": ["string", "number"]},
                },
            },
        },
        {
            "name": "checkpoint",
            "description": (
                "Snapshot current working goal, completed/pending tasks, known issues, "
                "failed attempts, relevant files, and next steps for cross-agent continuity."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Project name (e.g. 'my-app')."},
                    "goal": {"type": "string", "description": "Current working goal."},
                    "completed_tasks": {"type": "array", "items": {"type": "string"}},
                    "pending_tasks": {"type": "array", "items": {"type": "string"}},
                    "known_issues": {"type": "array", "items": {"type": "string"}},
                    "failed_attempts": {"type": "array", "items": {"type": "string"}},
                    "relevant_files": {"type": "array", "items": {"type": "string"}},
                    "next_steps": {"type": "array", "items": {"type": "string"}},
                    "summary": {"type": "string", "description": "Optional concise session summary."},
                    "agent": {"type": "string", "description": "Originating agent (e.g. 'claude-code')."},
                    "branch": {"type": "string"},
                    "created_at": {"type": ["string", "number"]},
                    "checkpoint_id": {"type": "string"},
                    "record_node": {"type": "boolean", "default": True},
                    "metadata": {"type": "object"},
                },
            },
        },
        {
            "name": "handoff",
            "description": (
                "Generate a deterministic, strictly token-bounded cross-agent handoff dossier "
                "(goal, tasks, architecture decisions with causal rationales, issues, failed attempts, files, next steps)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Project name (e.g. 'my-app')."},
                    "workspace": {"type": "string"},
                    "session": {"type": "string"},
                    "branch": {"type": "string"},
                    "from_agent": {"type": "string", "description": "Outgoing agent name."},
                    "to_agent": {"type": "string", "description": "Incoming agent name."},
                    "checkpoint_id": {"type": "string", "description": "Optional specific checkpoint ID."},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 1024},
                    "as_of": {"type": ["string", "number"]},
                    "budget_mode": {"type": "string", "enum": ["exact", "estimated"], "default": "exact"},
                    "format": {"type": "string", "enum": ["yaml", "markdown"], "default": "yaml"},
                },
            },
        },
        {
            "name": "resume",
            "description": (
                "Restore the latest checkpoint + structured handoff + relevant durable project/global context "
                "under a single strict max_tokens ceiling for a continuing agent."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Project name (e.g. 'my-app')."},
                    "workspace": {"type": "string"},
                    "session": {"type": "string"},
                    "query": {"type": "string", "description": "Optional focus query for additional context."},
                    "agent": {"type": "string", "description": "Resuming agent name (e.g. 'codex')."},
                    "branch": {"type": "string"},
                    "checkpoint_id": {"type": "string"},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 1024},
                    "as_of": {"type": ["string", "number"]},
                    "budget_mode": {"type": "string", "enum": ["exact", "estimated"], "default": "exact"},
                    "packing": {"type": "string", "enum": ["knapsack", "greedy"], "default": "knapsack"},
                    "format": {"type": "string", "enum": ["yaml", "markdown"], "default": "yaml"},
                },
            },
        },
        {
            "name": "explain",
            "description": (
                "Explain why memories were selected/excluded for a natural-language query (via query) "
                "or trace a memory node's causal lineage (via node_id)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "query": {"type": "string"},
                    "project": {"type": "string"},
                    "workspace": {"type": "string"},
                    "session": {"type": "string"},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "branch": {"type": "string"},
                    "as_of": {"type": ["string", "number"]},
                    "recorded_as_of": {"type": ["string", "number"]},
                    "max_depth": {"type": "integer", "minimum": 1, "default": 12},
                    "max_tokens": {"type": "integer", "minimum": 0, "default": 2048},
                    "packing": {"type": "string", "enum": ["knapsack", "greedy"], "default": "knapsack"},
                    "budget_mode": {"type": "string", "enum": ["exact", "estimated"], "default": "exact"},
                    "min_score": {"type": "number", "minimum": 0.0, "default": 0.0},
                    "include_causal_deps": {"type": "boolean", "default": True},
                    "layers": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["working", "episodic", "semantic"]},
                    },
                },
            },
        },
        {
            "name": "history",
            "description": (
                "Inspect chronological bi-temporal belief evolution and supersession history for a subject."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Subject key (e.g. 'my-app.storage')."},
                    "predicate": {"type": "string", "description": "Optional predicate filter."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "branch": {"type": "string"},
                    "as_of": {"type": ["string", "number"]},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["subject"],
            },
        },
        # ---- v0.7.0 lifecycle, trust verification & extraction tools ----
        {
            "name": "verify",
            "description": (
                "Refresh a memory node's last_verified timestamp and optionally update confidence "
                "or promote its trust source (e.g. agent_inferred -> explicit_user_statement)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string", "description": "Target memory node ID."},
                    "branch": {"type": "string"},
                    "verified_at": {"type": ["string", "number"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "promote_source": {
                        "type": "string",
                        "enum": ["explicit_user_statement", "agent_inferred", "external_document"],
                    },
                    "reconcile": {"type": "boolean", "default": True},
                },
                "required": ["node_id"],
            },
        },
        {
            "name": "conflicts",
            "description": (
                "List unresolved active semantic belief contradictions, including lower-trust "
                "memories blocked by the source_trust_guardrail."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch": {"type": "string"},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                    },
                    "scope_id": {"type": "string"},
                    "subject": {"type": "string"},
                    "as_of": {"type": ["string", "number"]},
                },
            },
        },
        {
            "name": "extract",
            "description": (
                "Extract structured candidate memories from a raw transcript using the configured "
                "offline MemoryExtractor plugin and optionally ingest them under trust guardrails."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "transcript": {"type": "string", "description": "Raw transcript or notes text."},
                    "scope": {
                        "type": "string",
                        "enum": ["global", "workspace", "project", "session"],
                        "default": "project",
                    },
                    "scope_id": {"type": "string"},
                    "project": {"type": "string"},
                    "workspace": {"type": "string"},
                    "session": {"type": "string"},
                    "source": {
                        "type": "string",
                        "enum": ["explicit_user_statement", "agent_inferred", "external_document"],
                        "default": "agent_inferred",
                    },
                    "agent": {"type": "string"},
                    "branch": {"type": "string"},
                    "valid_from": {"type": ["string", "number"]},
                    "recorded_at": {"type": ["string", "number"]},
                    "dry_run": {"type": "boolean", "default": False},
                },
                "required": ["transcript"],
            },
        },
    ]


class MCPServer:
    """JSON-RPC 2.0 MCP server bridging stdio clients to an Episodag instance."""

    def __init__(self, memory: Episodag, *, default_branch: str | None = None) -> None:
        self._memory = memory
        self._default_branch = default_branch
        self._tools = _tool_definitions()
        self._tool_names = {t["name"] for t in self._tools}

    def _branch(self, args: dict[str, Any]) -> str | None:
        raw = args.get("branch")
        if raw is not None and str(raw).strip():
            return str(raw).strip()
        return self._default_branch

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 request/notification and return a response or None."""
        if not isinstance(message, dict):
            return self._jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

        jsonrpc = message.get("jsonrpc")
        method = message.get("method")
        msg_id = message.get("id")
        has_id = "id" in message

        if jsonrpc != "2.0" or not isinstance(method, str):
            if not has_id:
                return None
            return self._jsonrpc_error(msg_id, -32600, "Invalid Request: missing jsonrpc '2.0' or method")

        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return self._jsonrpc_error(msg_id, -32602, "Invalid params: expected JSON object")

        # Notifications do not receive JSON-RPC responses.
        if not has_id:
            return None

        if method == "initialize":
            req_ver = str(params.get("protocolVersion", ""))
            proto = (
                req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            return self._jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "episodag", "version": __version__},
                },
            )

        if method == "ping":
            return self._jsonrpc_result(msg_id, {})

        if method == "tools/list":
            return self._jsonrpc_result(msg_id, {"tools": self._tools})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(tool_name, str) or tool_name not in self._tool_names:
                return self._jsonrpc_error(msg_id, -32602, f"Unknown tool: {tool_name!r}")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return self._jsonrpc_error(msg_id, -32602, "Invalid tool arguments: expected object")
            return self._jsonrpc_result(msg_id, self._dispatch_tool(tool_name, arguments))

        return self._jsonrpc_error(msg_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            payload = self._execute_tool(name, args)
        except CycleError as exc:
            return self._tool_error(
                "CycleError",
                str(exc),
                {"source_id": exc.source_id, "target_id": exc.target_id, "cycle_path": exc.cycle_path},
            )
        except MergeConflictError as exc:
            return self._tool_error(
                "MergeConflictError",
                str(exc),
                {"conflicts": [c.to_dict() for c in exc.conflicts]},
            )
        except (EpisodagError, ValueError, KeyError, TypeError) as exc:
            return self._tool_error(type(exc).__name__, str(exc))

        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=True)}],
            "structuredContent": payload,
            "isError": False,
        }

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_ingest":
            content = args.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("'content' must be a non-empty string")
            node = self._memory.ingest(
                content,
                layer=str(args.get("layer", "episodic")),
                branch=self._branch(args),
                scope=args.get("scope"),
                scope_id=str(args.get("scope_id", "")),
                source=args.get("source"),
                memory_type=args.get("memory_type"),
                last_verified=args.get("last_verified"),
                subject=str(args.get("subject", "")),
                predicate=str(args.get("predicate", "")),
                value=str(args.get("value", "")),
                confidence=float(args.get("confidence", 1.0)),
                pinned=bool(args.get("pinned", False)),
                valid_from=args.get("valid_from"),
                recorded_at=args.get("recorded_at"),
                tags=tuple(args.get("tags", ())),
                metadata=dict(args.get("metadata", {})) if args.get("metadata") else None,
                node_id=args.get("node_id"),
                caused_by=tuple(args.get("caused_by", ())),
                derived_from=tuple(args.get("derived_from", ())),
                supports=tuple(args.get("supports", ())),
                auto_supersede=bool(args.get("auto_supersede", True)),
            )
            return {"node": node.to_dict()}

        if name == "memory_link":
            edge = self._memory.link(
                str(args["source_id"]),
                str(args["target_id"]),
                str(args["edge_type"]),
                branch=self._branch(args),
                weight=float(args.get("weight", 1.0)),
                metadata=dict(args.get("metadata", {})) if args.get("metadata") else None,
            )
            return {"edge": edge.to_dict()}

        if name == "memory_compile":
            query = str(args.get("query", ""))
            bundle = self._memory.compile(
                query,
                max_tokens=int(args.get("max_tokens", 1024)),
                branch=self._branch(args),
                project=args.get("project"),
                workspace=args.get("workspace"),
                session=args.get("session"),
                scope=args.get("scope"),
                scope_id=args.get("scope_id"),
                as_of=args.get("as_of"),
                recorded_as_of=args.get("recorded_as_of"),
                include_causal_deps=bool(args.get("include_causal_deps", True)),
                max_causal_depth=int(args.get("max_causal_depth", 2)),
                min_score=float(args.get("min_score", 0.0)),
                layers=args.get("layers"),
                packing=args.get("packing", "knapsack"),
                budget_mode=args.get("budget_mode", "exact"),
            )
            return bundle.to_dict()

        if name in ("memory_explain", "explain"):
            node_id = args.get("node_id")
            query = args.get("query")
            if node_id is not None and str(node_id).strip():
                explanation = self._memory.explain(
                    str(node_id),
                    branch=self._branch(args),
                    as_of=args.get("as_of"),
                    max_depth=int(args.get("max_depth", 12)),
                )
                return explanation.to_dict()
            if query is not None and str(query).strip():
                qexp = self._memory.explain_query(
                    str(query),
                    max_tokens=int(args.get("max_tokens", 2048)),
                    branch=self._branch(args),
                    project=args.get("project"),
                    workspace=args.get("workspace"),
                    session=args.get("session"),
                    scope=args.get("scope"),
                    scope_id=args.get("scope_id"),
                    as_of=args.get("as_of"),
                    recorded_as_of=args.get("recorded_as_of"),
                    include_causal_deps=bool(args.get("include_causal_deps", True)),
                    min_score=float(args.get("min_score", 0.0)),
                    layers=args.get("layers"),
                    packing=args.get("packing", "knapsack"),
                    budget_mode=args.get("budget_mode", "exact"),
                )
                return qexp.to_dict()
            raise ValueError(f"{name} requires either 'node_id' or 'query'")

        if name == "memory_branch":
            action = str(args.get("action", "")).strip()
            if action == "list":
                return {
                    "current_branch": self._memory.current_branch(),
                    "branches": [b.to_dict() for b in self._memory.list_branches()],
                }
            if action == "fork":
                info = self._memory.fork(
                    str(args["branch"]),
                    from_branch=args.get("from_branch"),
                    description=str(args.get("label", "")),
                )
                return {"branch": info.to_dict()}
            if action == "checkout":
                info = self._memory.checkout(str(args["branch"]))
                return {"branch": info.to_dict()}
            if action == "snapshot":
                snap = self._memory.snapshot(
                    branch=self._branch(args),
                    label=str(args.get("label", "")),
                )
                return {"snapshot": snap.to_dict()}
            if action == "list_snapshots":
                snaps = self._memory.list_snapshots(branch=args.get("branch"))
                return {"snapshots": [s.to_dict() for s in snaps]}
            if action == "rollback":
                snap = self._memory.rollback(str(args["snapshot_id"]))
                return {"rolled_back_to": snap.to_dict()}
            if action == "merge":
                result = self._memory.merge(
                    str(args["source"]),
                    target=args.get("target"),
                    strategy=MergeStrategy(str(args.get("strategy", "fail_on_conflict"))),
                )
                return {"merge": result.to_dict()}
            if action == "delete":
                self._memory.delete_branch(str(args["branch"]))
                return {"deleted": str(args["branch"])}
            raise ValueError(f"Unsupported branch action: {action!r}")

        if name == "memory_diff":
            diff = self._memory.diff(str(args["branch_a"]), str(args["branch_b"]))
            return diff.to_dict()

        if name == "memory_stats":
            stats = self._memory.stats(branch=self._branch(args))
            return stats.to_dict()

        if name == "remember":
            content = args.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("'content' must be a non-empty string")
            node = self._memory.remember(
                content,
                project=str(args.get("project", "")),
                workspace=str(args.get("workspace", "")),
                session=str(args.get("session", "")),
                scope=str(args.get("scope", "")),
                scope_id=str(args.get("scope_id", "")),
                kind=str(args.get("kind", "")),
                memory_type=args.get("memory_type"),
                layer=args.get("layer"),
                branch=self._branch(args),
                subject=str(args.get("subject", "")),
                predicate=str(args.get("predicate", "")),
                value=str(args.get("value", "")),
                confidence=float(args.get("confidence", 1.0)),
                pinned=bool(args.get("pinned", False)),
                agent=str(args.get("agent", "")),
                source=args.get("source"),
                last_verified=args.get("last_verified"),
                files=tuple(args.get("files") or ()),
                tags=tuple(args.get("tags") or ()),
                valid_from=args.get("valid_from"),
                recorded_at=args.get("recorded_at"),
                node_id=args.get("node_id"),
                caused_by=tuple(args.get("caused_by") or ()),
                derived_from=tuple(args.get("derived_from") or ()),
                supports=tuple(args.get("supports") or ()),
                auto_supersede=bool(args.get("auto_supersede", True)),
                metadata=dict(args.get("metadata", {})) if args.get("metadata") else None,
            )
            return {"node": node.to_dict()}

        if name == "recall":
            query = str(args.get("query", ""))
            bundle = self._memory.recall(
                query,
                project=args.get("project"),
                workspace=args.get("workspace"),
                session=args.get("session"),
                scope=args.get("scope"),
                scope_id=args.get("scope_id"),
                max_tokens=int(args.get("max_tokens", 1024)),
                branch=self._branch(args),
                as_of=args.get("as_of"),
                recorded_as_of=args.get("recorded_as_of"),
                include_causal_deps=bool(args.get("include_causal_deps", True)),
                max_causal_depth=int(args.get("max_causal_depth", 2)),
                min_score=float(args.get("min_score", 0.0)),
                layers=args.get("layers"),
                packing=args.get("packing", "knapsack"),
                budget_mode=args.get("budget_mode", "exact"),
            )
            return bundle.to_dict()

        if name == "forget":
            res = self._memory.forget(
                node_id=args.get("node_id"),
                subject=args.get("subject"),
                predicate=args.get("predicate"),
                branch=self._branch(args),
                hard=bool(args.get("hard", False)),
                force=bool(args.get("force", False)),
                reason=str(args.get("reason", "")),
                as_of=args.get("as_of"),
            )
            return res.to_dict()

        if name == "checkpoint":
            chk = self._memory.checkpoint(
                project=str(args.get("project", "")),
                goal=str(args.get("goal", "")),
                completed_tasks=tuple(args.get("completed_tasks") or ()),
                pending_tasks=tuple(args.get("pending_tasks") or ()),
                known_issues=tuple(args.get("known_issues") or ()),
                failed_attempts=tuple(args.get("failed_attempts") or ()),
                relevant_files=tuple(args.get("relevant_files") or ()),
                next_steps=tuple(args.get("next_steps") or ()),
                summary=str(args.get("summary", "")),
                agent=str(args.get("agent", "")),
                branch=self._branch(args),
                created_at=args.get("created_at"),
                checkpoint_id=args.get("checkpoint_id"),
                metadata=dict(args.get("metadata", {})) if args.get("metadata") else None,
                record_node=bool(args.get("record_node", True)),
            )
            return {"checkpoint": chk.to_dict()}

        if name == "handoff":
            pkt = self._memory.handoff(
                project=str(args.get("project", "")),
                workspace=str(args.get("workspace", "")),
                session=str(args.get("session", "")),
                branch=self._branch(args),
                from_agent=str(args.get("from_agent", "")),
                to_agent=str(args.get("to_agent", "")),
                checkpoint_id=args.get("checkpoint_id"),
                max_tokens=int(args.get("max_tokens", 1024)),
                as_of=args.get("as_of"),
                budget_mode=args.get("budget_mode", "exact"),
                output_format=args.get("format", "yaml"),
            )
            return pkt.to_dict()

        if name == "resume":
            rpkt = self._memory.resume(
                project=str(args.get("project", "")),
                workspace=str(args.get("workspace", "")),
                session=str(args.get("session", "")),
                query=str(args.get("query", "")),
                branch=self._branch(args),
                agent=str(args.get("agent", "")),
                checkpoint_id=args.get("checkpoint_id"),
                max_tokens=int(args.get("max_tokens", 1024)),
                as_of=args.get("as_of"),
                budget_mode=args.get("budget_mode", "exact"),
                packing=args.get("packing", "knapsack"),
                output_format=args.get("format", "yaml"),
            )
            return rpkt.to_dict()

        if name == "history":
            subject = args.get("subject")
            if not isinstance(subject, str) or not subject.strip():
                raise ValueError("history requires a non-empty 'subject'")
            hist = self._memory.history(
                subject,
                predicate=args.get("predicate"),
                branch=self._branch(args),
                scope=args.get("scope"),
                scope_id=args.get("scope_id"),
                as_of=args.get("as_of"),
                limit=int(args["limit"]) if args.get("limit") is not None else None,
            )
            return hist.to_dict()

        if name == "verify":
            node_id = args.get("node_id")
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError("verify requires a non-empty 'node_id'")
            updated = self._memory.verify(
                node_id,
                branch=self._branch(args),
                verified_at=args.get("verified_at"),
                confidence=float(args["confidence"]) if args.get("confidence") is not None else None,
                promote_source=args.get("promote_source"),
                reconcile=bool(args.get("reconcile", True)),
            )
            return {"node": updated.to_dict()}

        if name == "conflicts":
            items = self._memory.conflicts(
                branch=self._branch(args),
                scope=args.get("scope"),
                scope_id=args.get("scope_id"),
                subject=args.get("subject"),
                as_of=args.get("as_of"),
            )
            return {"conflict_count": len(items), "conflicts": [c.to_dict() for c in items]}

        if name == "extract":
            transcript = args.get("transcript")
            if not isinstance(transcript, str) or not transcript.strip():
                raise ValueError("extract requires a non-empty 'transcript'")
            rep = self._memory.extract_transcript(
                transcript,
                scope=args.get("scope", "project"),
                scope_id=str(args.get("scope_id", "")),
                project=str(args.get("project", "")),
                workspace=str(args.get("workspace", "")),
                session=str(args.get("session", "")),
                source=args.get("source", "agent_inferred"),
                agent=str(args.get("agent", "")),
                branch=self._branch(args),
                valid_from=args.get("valid_from"),
                recorded_at=args.get("recorded_at"),
                dry_run=bool(args.get("dry_run", False)),
            )
            return rep.to_dict()

        raise ValueError(f"Unknown tool: {name!r}")

    @staticmethod
    def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    @staticmethod
    def _tool_error(
        error_type: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"error": error_type, "message": message}
        if details:
            body["details"] = details
        return {
            "content": [{"type": "text", "text": json.dumps(body, indent=2, ensure_ascii=True)}],
            "structuredContent": body,
            "isError": True,
        }

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> None:
        """Serve MCP JSON-RPC 2.0 requests over stdio (supports newline JSON and Content-Length)."""
        reader = in_stream if in_stream is not None else sys.stdin.buffer
        writer = out_stream if out_stream is not None else sys.stdout.buffer

        while True:
            raw_line = reader.readline()
            if not raw_line:
                break
            stripped = raw_line.strip()
            if not stripped:
                continue

            use_content_length = stripped.lower().startswith(b"content-length:")
            if use_content_length:
                payload_bytes = self._read_content_length_body(raw_line, reader)
                if payload_bytes is None:
                    break
            else:
                payload_bytes = stripped

            try:
                decoded = json.loads(payload_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                err_resp = self._jsonrpc_error(None, -32700, f"Parse error: {exc}")
                self._write_response(writer, err_resp, use_content_length=use_content_length)
                continue

            response = self.handle_message(decoded)
            if response is not None:
                self._write_response(writer, response, use_content_length=use_content_length)

    @staticmethod
    def _read_content_length_body(first_header: bytes, reader: BinaryIO) -> bytes | None:
        headers: dict[str, str] = {}
        line = first_header
        while True:
            text = line.decode("ascii", errors="replace").strip()
            if not text:
                break
            if ":" in text:
                key, val = text.split(":", 1)
                headers[key.strip().lower()] = val.strip()
            line = reader.readline()
            if not line:
                return None
        length_str = headers.get("content-length")
        if length_str is None:
            return None
        try:
            content_length = int(length_str)
        except ValueError:
            return None
        if content_length < 0:
            return None
        data = reader.read(content_length)
        return data if len(data) == content_length else None

    @staticmethod
    def _write_response(
        writer: BinaryIO,
        payload: dict[str, Any],
        *,
        use_content_length: bool,
    ) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        if use_content_length:
            header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
            writer.write(header + encoded)
        else:
            writer.write(encoded + b"\n")
        writer.flush()
