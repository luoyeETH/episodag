"""End-to-end subprocess integration tests for the MCP stdio server and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return env


def _send_jsonl(proc: subprocess.Popen[bytes], payload: dict[str, object]) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()


def _recv_jsonl(proc: subprocess.Popen[bytes]) -> dict[str, object]:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"MCP server closed stdout unexpectedly. stderr={stderr}")
    return json.loads(line.decode("utf-8"))


def _send_framed(proc: subprocess.Popen[bytes], payload: dict[str, object]) -> None:
    assert proc.stdin is not None
    raw = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
    proc.stdin.write(header + raw)
    proc.stdin.flush()


def _recv_framed(proc: subprocess.Popen[bytes]) -> dict[str, object]:
    assert proc.stdout is not None
    headers: dict[str, str] = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("EOF while reading Content-Length headers")
        text = line.decode("ascii").strip()
        if not text:
            break
        k, v = text.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    length = int(headers["content-length"])
    body = proc.stdout.read(length)
    return json.loads(body.decode("utf-8"))


class TestMCPStdioSubprocess(unittest.TestCase):
    def test_mcp_stdio_newline_jsonrpc_full_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mcp.db"
            proc = subprocess.Popen(
                [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_sub_env(),
            )
            try:
                # 1. initialize + notification + ping
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test"}},
                    },
                )
                init_resp = _recv_jsonl(proc)
                self.assertEqual(init_resp["id"], 1)
                self.assertEqual(init_resp["result"]["serverInfo"]["name"], "episodag")  # type: ignore[index]

                _send_jsonl(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
                _send_jsonl(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
                ping_resp = _recv_jsonl(proc)
                self.assertEqual(ping_resp["result"], {})

                # 2. tools/list
                _send_jsonl(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
                list_resp = _recv_jsonl(proc)
                tool_names = [t["name"] for t in list_resp["result"]["tools"]]  # type: ignore[index]
                self.assertEqual(
                    tool_names,
                    [
                        "memory_ingest",
                        "memory_link",
                        "memory_compile",
                        "memory_explain",
                        "memory_branch",
                        "memory_diff",
                        "memory_stats",
                        "remember",
                        "recall",
                        "forget",
                        "checkpoint",
                        "handoff",
                        "resume",
                        "explain",
                        "history",
                        "verify",
                        "conflicts",
                        "extract",
                    ],
                )

                # 3. memory_ingest x2 + memory_link + cycle rejection check
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_ingest",
                            "arguments": {
                                "content": "Upstream TLS cert expired on edge-1",
                                "layer": "episodic",
                                "valid_from": "2026-01-01T10:00:00Z",
                                "recorded_at": "2026-01-01T10:00:00Z",
                            },
                        },
                    },
                )
                r4 = _recv_jsonl(proc)["result"]
                self.assertFalse(r4["isError"])  # type: ignore[index]
                epi_id = r4["structuredContent"]["node"]["node_id"]  # type: ignore[index]

                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_ingest",
                            "arguments": {
                                "content": "Traffic shifted to edge-2",
                                "layer": "semantic",
                                "subject": "edge.primary",
                                "predicate": "is",
                                "value": "edge-2",
                                "valid_from": "2026-01-01T10:05:00Z",
                                "recorded_at": "2026-01-01T10:05:00Z",
                            },
                        },
                    },
                )
                r5 = _recv_jsonl(proc)["result"]
                sem_id = r5["structuredContent"]["node"]["node_id"]  # type: ignore[index]

                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_link",
                            "arguments": {
                                "source_id": sem_id,
                                "target_id": epi_id,
                                "edge_type": "caused_by",
                            },
                        },
                    },
                )
                self.assertFalse(_recv_jsonl(proc)["result"]["isError"])  # type: ignore[index]

                # Attempting reverse causal edge must report structured CycleError.
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_link",
                            "arguments": {
                                "source_id": epi_id,
                                "target_id": sem_id,
                                "edge_type": "caused_by",
                            },
                        },
                    },
                )
                r7 = _recv_jsonl(proc)["result"]
                self.assertTrue(r7["isError"])  # type: ignore[index]
                self.assertEqual(r7["structuredContent"]["error"], "CycleError")  # type: ignore[index]

                # 4. memory_explain & memory_compile
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 8,
                        "method": "tools/call",
                        "params": {"name": "memory_explain", "arguments": {"node_id": sem_id}},
                    },
                )
                r8 = _recv_jsonl(proc)["result"]["structuredContent"]  # type: ignore[index]
                self.assertEqual([n["node_id"] for n in r8["causal_chain"]], [epi_id, sem_id])

                # Query-level memory_explain via MCP
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 81,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_explain",
                            "arguments": {
                                "query": "edge traffic TLS",
                                "max_tokens": 128,
                                "as_of": "2026-01-01T11:00:00Z",
                            },
                        },
                    },
                )
                r81 = _recv_jsonl(proc)["result"]["structuredContent"]  # type: ignore[index]
                self.assertEqual(r81["query"], "edge traffic TLS")
                self.assertLessEqual(r81["used_tokens"], 128)
                self.assertIn(sem_id, [s["node_id"] for s in r81["selected"]])

                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_compile",
                            "arguments": {
                                "query": "edge traffic TLS",
                                "max_tokens": 96,
                                "as_of": "2026-01-01T11:00:00Z",
                                "budget_mode": "exact",
                            },
                        },
                    },
                )
                r9 = _recv_jsonl(proc)["result"]["structuredContent"]  # type: ignore[index]
                self.assertLessEqual(r9["used_tokens"], 96)
                self.assertEqual(r9["used_tokens"], r9["rendered_tokens"])
                self.assertEqual(r9["budget_mode"], "exact")
                self.assertIn(sem_id, r9["text"])

                # 5. memory_branch fork + memory_diff + memory_stats
                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_branch",
                            "arguments": {"action": "fork", "branch": "exp", "from_branch": "main"},
                        },
                    },
                )
                self.assertFalse(_recv_jsonl(proc)["result"]["isError"])  # type: ignore[index]

                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_diff",
                            "arguments": {"branch_a": "main", "branch_b": "exp"},
                        },
                    },
                )
                r11 = _recv_jsonl(proc)["result"]["structuredContent"]  # type: ignore[index]
                self.assertEqual(r11["summary"]["added_nodes"], 0)

                _send_jsonl(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": "memory_stats", "arguments": {}},
                    },
                )
                r12 = _recv_jsonl(proc)["result"]["structuredContent"]  # type: ignore[index]
                self.assertEqual(r12["branch_count"], 2)
                self.assertEqual(r12["total_nodes"], 2)

                # Unknown method -> JSON-RPC -32601 error
                _send_jsonl(proc, {"jsonrpc": "2.0", "id": 13, "method": "nonexistent/method"})
                r13 = _recv_jsonl(proc)
                self.assertEqual(r13["error"]["code"], -32601)  # type: ignore[index]
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)

    def test_mcp_stdio_content_length_framing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "framed.db"
            proc = subprocess.Popen(
                [sys.executable, "-m", "episodag", "serve-mcp", "--db", str(db_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_sub_env(),
            )
            try:
                _send_framed(
                    proc,
                    {"jsonrpc": "2.0", "id": "init-1", "method": "initialize", "params": {}},
                )
                resp = _recv_framed(proc)
                self.assertEqual(resp["id"], "init-1")
                self.assertEqual(resp["result"]["serverInfo"]["name"], "episodag")  # type: ignore[index]
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)


class TestCLIEndToEnd(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "episodag", *args],
            capture_output=True,
            text=True,
            env=_sub_env(),
            check=False,
        )

    def test_cli_full_lifecycle_and_error_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli.db")

            r_init = self._run_cli("init", "--db", db, "--json")
            self.assertEqual(r_init.returncode, 0, r_init.stderr)
            self.assertEqual(json.loads(r_init.stdout)["schema_version"], 5)

            r_e1 = self._run_cli(
                "ingest",
                "Cache miss storm on cluster A",
                "--db",
                db,
                "--layer",
                "episodic",
                "--valid-from",
                "2026-01-01T00:00:00Z",
                "--recorded-at",
                "2026-01-01T00:00:00Z",
                "--json",
            )
            self.assertEqual(r_e1.returncode, 0, r_e1.stderr)
            e1_id = json.loads(r_e1.stdout)["node_id"]

            r_b1 = self._run_cli(
                "ingest",
                "Cache backend is redis",
                "--db",
                db,
                "--layer",
                "semantic",
                "--subject",
                "cache.backend",
                "--predicate",
                "is",
                "--value",
                "redis",
                "--valid-from",
                "2026-01-01T01:00:00Z",
                "--recorded-at",
                "2026-01-01T01:00:00Z",
                "--derived-from",
                e1_id,
                "--json",
            )
            self.assertEqual(r_b1.returncode, 0, r_b1.stderr)
            b1_id = json.loads(r_b1.stdout)["node_id"]

            # Attempting a cycle via CLI returns exit code 1.
            r_cyc = self._run_cli("link", e1_id, b1_id, "--type", "caused_by", "--db", db)
            self.assertEqual(r_cyc.returncode, 1)
            self.assertIn("cycle", r_cyc.stderr.lower())

            # Compile with --receipt and explain.
            r_comp = self._run_cli(
                "compile", "cache backend", "--db", db, "--max-tokens", "64", "--receipt"
            )
            self.assertEqual(r_comp.returncode, 0, r_comp.stderr)
            self.assertIn("Provenance Receipt", r_comp.stdout)
            self.assertIn("determinism_hash=", r_comp.stdout)

            r_exp = self._run_cli("explain", b1_id, "--db", db, "--json")
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)
            self.assertEqual(
                [n["node_id"] for n in json.loads(r_exp.stdout)["causal_chain"]],
                [e1_id, b1_id],
            )

            # Query-level explain via CLI (auto-detected natural-language query + YAML output).
            r_qexp = self._run_cli("explain", "cache backend storm", "--db", db, "--max-tokens", "256")
            self.assertEqual(r_qexp.returncode, 0, r_qexp.stderr)
            self.assertIn("query: cache backend storm", r_qexp.stdout)
            self.assertIn("selected:", r_qexp.stdout)
            self.assertIn("excluded:", r_qexp.stdout)

            # Forced --node on nonexistent ID returns non-zero exit code.
            r_bad_node = self._run_cli("explain", "does_not_exist", "--node", "--db", db)
            self.assertEqual(r_bad_node.returncode, 1)

            # Branch fork + divergent semantic belief + conflict exit code 1 + merge theirs + gc.
            self.assertEqual(self._run_cli("branch", "fork", "exp", "--db", db).returncode, 0)
            self.assertEqual(
                self._run_cli(
                    "ingest",
                    "Cache backend is dragon-fly",
                    "--db",
                    db,
                    "--branch",
                    "main",
                    "--layer",
                    "semantic",
                    "--subject",
                    "cache.backend",
                    "--predicate",
                    "is",
                    "--value",
                    "dragonfly",
                    "--valid-from",
                    "2026-01-02T00:00:00Z",
                    "--recorded-at",
                    "2026-01-02T00:00:00Z",
                ).returncode,
                0,
            )
            self.assertEqual(
                self._run_cli(
                    "ingest",
                    "Cache backend is valkey",
                    "--db",
                    db,
                    "--branch",
                    "exp",
                    "--layer",
                    "semantic",
                    "--subject",
                    "cache.backend",
                    "--predicate",
                    "is",
                    "--value",
                    "valkey",
                    "--valid-from",
                    "2026-01-02T01:00:00Z",
                    "--recorded-at",
                    "2026-01-02T01:00:00Z",
                ).returncode,
                0,
            )

            r_diff = self._run_cli("diff", "main", "exp", "--db", db, "--json")
            self.assertEqual(r_diff.returncode, 0)
            self.assertEqual(json.loads(r_diff.stdout)["summary"]["potential_conflicts"], 1)

            r_merge_fail = self._run_cli("merge", "exp", "--into", "main", "--db", db)
            self.assertEqual(r_merge_fail.returncode, 1)

            r_merge_ok = self._run_cli(
                "merge", "exp", "--into", "main", "--strategy", "theirs", "--db", db, "--json"
            )
            self.assertEqual(r_merge_ok.returncode, 0, r_merge_ok.stderr)
            snap_id = json.loads(r_merge_ok.stdout)["pre_merge_snapshot_id"]

            r_rb = self._run_cli("branch", "rollback", snap_id, "--db", db)
            self.assertEqual(r_rb.returncode, 0, r_rb.stderr)

            r_gc = self._run_cli("gc", "--db", db, "--prune-superseded", "--dry-run", "--json")
            self.assertEqual(r_gc.returncode, 0, r_gc.stderr)
            self.assertTrue(json.loads(r_gc.stdout)["dry_run"])

            r_demo = self._run_cli("demo", "--json")
            self.assertEqual(r_demo.returncode, 0, r_demo.stderr)
            demo_data = json.loads(r_demo.stdout)
            self.assertTrue(demo_data["compile"]["deterministic_verified"])


if __name__ == "__main__":
    unittest.main()
