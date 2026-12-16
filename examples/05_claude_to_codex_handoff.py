#!/usr/bin/env python3
"""Example 5: End-to-end Claude Code -> Codex cross-agent handoff over shared SQLite MCP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return env


def _rpc(
    proc: subprocess.Popen[bytes],
    payload: dict[str, object],
) -> dict[str, object] | None:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()
    if "id" not in payload:
        return None
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"MCP server closed unexpectedly: {stderr}")
    return json.loads(line.decode("utf-8"))


def _call_tool(
    proc: subprocess.Popen[bytes],
    req_id: int,
    name: str,
    arguments: dict[str, object],
) -> dict[str, object]:
    resp = _rpc(
        proc,
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    assert resp is not None
    result = resp["result"]
    assert isinstance(result, dict)
    if result.get("isError"):
        raise RuntimeError(f"Tool {name} failed: {result.get('structuredContent')}")
    structured = result["structuredContent"]
    assert isinstance(structured, dict)
    return structured


def _start_mcp(db_path: Path, client_name: str) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_sub_env(),
    )
    _rpc(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "clientInfo": {"name": client_name, "version": "1.0"},
            },
        },
    )
    _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    return proc


def _stop_mcp(proc: subprocess.Popen[bytes]) -> None:
    if proc.stdin:
        proc.stdin.close()
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    proc.wait(timeout=5)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "my-app-memory.db"

        # ------------------------------------------------------------------
        # Day 1: Claude Code session records constraints, decisions, failures,
        #        open bugs, and saves a structured checkpoint + handoff packet.
        # ------------------------------------------------------------------
        print("=== Day 1: Claude Code Session (MCP) ===")
        claude = _start_mcp(db_path, "claude-code")
        try:
            _call_tool(
                claude,
                2,
                "remember",
                {
                    "content": "Prefer pure stdlib Python 3.11+ with strict mypy typing and focused modules.",
                    "scope": "global",
                    "kind": "preference",
                    "subject": "user.style",
                    "predicate": "python_conventions",
                    "value": "stdlib-strict-typing",
                    "pinned": True,
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T08:30:00Z",
                    "recorded_at": "2026-12-14T08:30:00Z",
                },
            )
            _call_tool(
                claude,
                3,
                "remember",
                {
                    "content": "All app state must stay local on disk with zero external DB daemons.",
                    "project": "my-app",
                    "kind": "constraint",
                    "subject": "my-app.constraint",
                    "predicate": "storage_mode",
                    "value": "local-only",
                    "pinned": True,
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T08:45:00Z",
                    "recorded_at": "2026-12-14T08:45:00Z",
                },
            )
            _call_tool(
                claude,
                4,
                "remember",
                {
                    "content": "Initial plan considered PostgreSQL for storage.",
                    "project": "my-app",
                    "kind": "decision",
                    "subject": "my-app.storage",
                    "predicate": "engine",
                    "value": "postgresql",
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T09:00:00Z",
                    "recorded_at": "2026-12-14T09:00:00Z",
                },
            )
            friction = _call_tool(
                claude,
                5,
                "remember",
                {
                    "content": "PostgreSQL required Docker setup and broke offline single-command CLI onboarding.",
                    "project": "my-app",
                    "kind": "episode",
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T10:15:00Z",
                    "recorded_at": "2026-12-14T10:15:00Z",
                },
            )
            friction_id = friction["node"]["node_id"]  # type: ignore[index]

            decision = _call_tool(
                claude,
                6,
                "remember",
                {
                    "content": "Use single-file SQLite WAL + FTS5 instead of PostgreSQL for offline portability.",
                    "project": "my-app",
                    "kind": "decision",
                    "subject": "my-app.storage",
                    "predicate": "engine",
                    "value": "sqlite",
                    "derived_from": [friction_id],
                    "files": ["src/episodag/storage.py"],
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T10:30:00Z",
                    "recorded_at": "2026-12-14T10:30:00Z",
                },
            )
            decision_id = decision["node"]["node_id"]  # type: ignore[index]

            _call_tool(
                claude,
                7,
                "remember",
                {
                    "content": "Redis cache sidecar rejected: violates offline zero-daemon requirement.",
                    "project": "my-app",
                    "kind": "failed_attempt",
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T11:00:00Z",
                    "recorded_at": "2026-12-14T11:00:00Z",
                },
            )
            _call_tool(
                claude,
                8,
                "remember",
                {
                    "content": "ASCII-only regex strips CJK tokens during FTS5 search.",
                    "project": "my-app",
                    "kind": "issue",
                    "files": ["src/episodag/storage.py", "src/episodag/scoring.py"],
                    "agent": "claude-code",
                    "valid_from": "2026-12-14T15:00:00Z",
                    "recorded_at": "2026-12-14T15:00:00Z",
                },
            )
            chk = _call_tool(
                claude,
                9,
                "checkpoint",
                {
                    "project": "my-app",
                    "agent": "claude-code",
                    "goal": "Ship deterministic local-first search with full CJK support",
                    "completed_tasks": [
                        "Migrated storage plan from PostgreSQL to single-file SQLite WAL + FTS5",
                        "Fixed concurrent WAL reader timeout (busy_timeout=5000)",
                    ],
                    "pending_tasks": [
                        "Add CJK bigram tokenization to FTS5 sanitizer and TF-IDF scorer",
                        "Write boundary tests for Chinese, JSON, code, and Emoji inputs",
                    ],
                    "relevant_files": ["src/episodag/storage.py", "src/episodag/scoring.py"],
                    "next_steps": [
                        "Update FTS tokenizer and TF-IDF regex to preserve CJK tokens and add regression tests",
                    ],
                    "created_at": "2026-12-14T18:30:00Z",
                },
            )
            chk_id = chk["checkpoint"]["checkpoint_id"]  # type: ignore[index]
            print(f"Claude Code saved decision {decision_id} and checkpoint {chk_id}.")

            handoff = _call_tool(
                claude,
                10,
                "handoff",
                {
                    "project": "my-app",
                    "from_agent": "claude-code",
                    "to_agent": "codex",
                    "max_tokens": 512,
                    "as_of": "2026-12-14T18:35:00Z",
                },
            )
            print(
                f"Generated handoff packet ({handoff['used_tokens']}/{handoff['max_tokens']} tokens, "
                f"hash={str(handoff['determinism_hash'])[:16]}):\n"
            )
            print(handoff["text"])
        finally:
            _stop_mcp(claude)

        # ------------------------------------------------------------------
        # Day 2: Fresh Codex MCP process connects to the EXACT same SQLite DB
        #        and resumes with zero re-explanation.
        # ------------------------------------------------------------------
        print("\n=== Day 2: Codex Resumes From Shared SQLite Store (MCP) ===")
        codex = _start_mcp(db_path, "codex")
        try:
            resumed = _call_tool(
                codex,
                2,
                "resume",
                {
                    "project": "my-app",
                    "agent": "codex",
                    "max_tokens": 768,
                    "as_of": "2026-12-15T09:00:00Z",
                },
            )
            assert int(resumed["used_tokens"]) <= 768  # type: ignore[arg-type]
            print(
                f"Codex resumed continuity ({resumed['used_tokens']}/{resumed['max_tokens']} tokens, "
                f"hash={str(resumed['determinism_hash'])[:16]}):\n"
            )
            print(resumed["text"])

            # Codex inspects full bi-temporal history of storage decision.
            hist = _call_tool(
                codex,
                3,
                "history",
                {"subject": "my-app.storage", "as_of": "2026-12-15T09:00:00Z"},
            )
            statuses = [(e["value"], e["status"]) for e in hist["entries"]]  # type: ignore[index]
            print("\nStorage belief history:", statuses)
            assert statuses == [("postgresql", "superseded"), ("sqlite", "active")]

            # Codex explains why SQLite is active in one call.
            qexp = _call_tool(
                codex,
                4,
                "explain",
                {
                    "query": "why SQLite instead of PostgreSQL",
                    "project": "my-app",
                    "max_tokens": 512,
                    "as_of": "2026-12-15T09:00:00Z",
                },
            )
            selected_ids = [s["node_id"] for s in qexp["selected"]]  # type: ignore[index]
            excluded_reasons = {e["reason"] for e in qexp["excluded"]}  # type: ignore[index]
            assert decision_id in selected_ids
            assert "superseded" in excluded_reasons
            print(
                f"Explain verified: {len(selected_ids)} selected, "
                f"excluded reasons={sorted(excluded_reasons)}"
            )
        finally:
            _stop_mcp(codex)


if __name__ == "__main__":
    main()
