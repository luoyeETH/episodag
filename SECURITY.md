# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Threat Model & Boundaries

`episodag` is a local-first SQLite memory store and stdio MCP server with zero network listeners or external cloud calls:

- **SQL injection & FTS5 query hardening**: All SQL statements use parameterized bindings; arbitrary user retrieval queries are sanitized before passing to SQLite FTS5 `MATCH`.
- **Database file permissions**: SQLite database files (`.db`, `.db-wal`, `.db-shm`) store agent memory in plaintext on local disk. Protect the database directory using standard OS filesystem permissions if storing sensitive operational data.
- **MCP stdio transport**: `episodag serve-mcp` communicates exclusively over `stdin`/`stdout` with its parent process and never opens network sockets.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Instead, report security concerns privately to **dev@luoye.de** with:

1. A clear description of the vulnerability and affected component (`storage`, `compiler`, `branching`, `mcp_server`, or `cli`).
2. Minimal reproduction steps or a proof-of-concept script.
3. Any suggested remediation.

You can expect an acknowledgment within 72 hours and a coordinated disclosure timeline once a fix is verified.
