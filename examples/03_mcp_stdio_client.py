#!/usr/bin/env python3
"""Example 3: Real stdio JSON-RPC 2.0 MCP client talking to ``episodag serve-mcp``."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def rpc(proc: subprocess.Popen[bytes], payload: dict[str, object]) -> dict[str, object] | None:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()
    if "id" not in payload:
        return None
    line = proc.stdout.readline()
    return json.loads(line.decode("utf-8"))


def main() -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mcp_demo.db"
        proc = subprocess.Popen(
            [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            init = rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "example"}},
                },
            )
            rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            assert init is not None and tools is not None
            print("Connected to:", init["result"]["serverInfo"])  # type: ignore[index]
            print("Exposed tools:", [t["name"] for t in tools["result"]["tools"]])  # type: ignore[index]

            ing = rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_ingest",
                        "arguments": {
                            "content": "Deployment pipeline requires signed container digests.",
                            "layer": "semantic",
                            "subject": "deploy.containers",
                            "predicate": "policy",
                            "value": "signed-digests",
                            "pinned": True,
                        },
                    },
                },
            )
            assert ing is not None
            node_id = ing["result"]["structuredContent"]["node"]["node_id"]  # type: ignore[index]
            print("Ingested node via MCP:", node_id)

            comp = rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_compile",
                        "arguments": {"query": "signed container deployment", "max_tokens": 128},
                    },
                },
            )
            assert comp is not None
            bundle = comp["result"]["structuredContent"]  # type: ignore[index]
            print(
                f"Compiled via MCP ({bundle['used_tokens']}/{bundle['max_tokens']} tokens, "
                f"hash={bundle['receipt']['determinism_hash'][:16]}):"
            )
            print(bundle["text"])
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
