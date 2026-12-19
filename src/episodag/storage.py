"""SQLite WAL + FTS5 storage engine with versioned schema migrations."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from episodag.models import (
    BranchError,
    CausalEdge,
    Checkpoint,
    EdgeType,
    MemoryLayer,
    MemoryNode,
    MemoryScope,
    MemorySource,
    MemoryType,
    NodeNotFoundError,
    SchemaMigrationError,
    StoreStats,
    infer_memory_type,
    now_utc,
    parse_memory_scope,
    parse_memory_source,
)

SCHEMA_VERSION = 5

_FTS_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
_CJK_QUERY_STOP_BIGRAMS: frozenset[str] = frozenset(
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


def extract_cjk_terms(text: str, *, include_unigrams: bool = False) -> list[str]:
    """Extract deterministic CJK character bigrams (and optional unigrams) from ``text``."""
    terms: list[str] = []
    for run in _CJK_RUN_RE.findall(text):
        n = len(run)
        if n == 1:
            terms.append(run)
        else:
            for i in range(n - 1):
                terms.append(run[i : i + 2])
            if include_unigrams:
                terms.extend(run)
    return terms


def build_cjk_search_terms(*parts: str) -> str:
    """Build space-separated CJK bigram/unigram search text for SQLite FTS5 indexing.

    Returns ``""`` for pure ASCII/Latin inputs so English-only stores incur zero overhead.
    """
    combined = " ".join(p for p in parts if p)
    if not _CJK_RUN_RE.search(combined):
        return ""
    tokens = list(dict.fromkeys(extract_cjk_terms(combined, include_unigrams=True)))
    return " ".join(tokens)


def sanitize_fts_query(query: str) -> str:
    """Convert arbitrary multilingual user text into a safe SQLite FTS5 MATCH expression."""
    ascii_tokens = _FTS_ASCII_TOKEN_RE.findall(query.lower())
    cjk_bigrams = extract_cjk_terms(query, include_unigrams=False)

    seen: list[str] = []
    seen_set: set[str] = set()

    for tok in ascii_tokens:
        if len(tok) == 1 and not tok.isdigit():
            continue
        if tok not in seen_set:
            seen_set.add(tok)
            seen.append(f'"{tok}"')

    filtered_cjk = [t for t in cjk_bigrams if t not in _CJK_QUERY_STOP_BIGRAMS]
    use_cjk = filtered_cjk if (filtered_cjk or seen) else cjk_bigrams
    for tok in use_cjk:
        if tok not in seen_set:
            seen_set.add(tok)
            seen.append(f'"{tok}"')

    if not seen:
        fallback = list(dict.fromkeys([*ascii_tokens, *cjk_bigrams]))
        seen = [f'"{tok}"' for tok in fallback]
    if not seen:
        return ""
    return " OR ".join(seen[:32])


def _row_to_node(row: sqlite3.Row) -> MemoryNode:
    tags_raw = json.loads(row["tags_json"]) if row["tags_json"] else []
    meta_raw = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    keys = row.keys()
    layer = MemoryLayer(row["layer"])
    scope = (
        parse_memory_scope(row["scope"])
        if "scope" in keys and row["scope"]
        else MemoryScope.GLOBAL
    )
    scope_id = str(row["scope_id"]) if "scope_id" in keys and row["scope_id"] is not None else ""
    source = (
        parse_memory_source(row["source"])
        if "source" in keys and row["source"]
        else MemorySource.EXPLICIT_USER_STATEMENT
    )
    mem_type = (
        infer_memory_type(row["memory_type"], layer=layer)
        if "memory_type" in keys and row["memory_type"]
        else infer_memory_type(layer=layer)
    )
    last_verified = (
        float(row["last_verified"])
        if "last_verified" in keys and row["last_verified"] is not None
        else None
    )
    return MemoryNode(
        node_id=row["node_id"],
        layer=layer,
        content=row["content"],
        branch=row["branch"],
        subject=row["subject"],
        predicate=row["predicate"],
        value=row["value"],
        confidence=float(row["confidence"]),
        pinned=bool(row["pinned"]),
        token_count=int(row["token_count"]),
        valid_from=float(row["valid_from"]),
        valid_to=float(row["valid_to"]) if row["valid_to"] is not None else None,
        recorded_at=float(row["recorded_at"]),
        tags=tuple(str(t) for t in tags_raw),
        metadata=meta_raw,
        content_hash=row["content_hash"],
        superseded_by=row["superseded_by"],
        scope=scope,
        scope_id=scope_id,
        source=source,
        memory_type=mem_type,
        last_verified=last_verified,
    )


def _row_to_edge(row: sqlite3.Row) -> CausalEdge:
    meta_raw = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    return CausalEdge(
        edge_id=row["edge_id"],
        source_id=row["source_id"],
        target_id=row["target_id"],
        edge_type=EdgeType(row["edge_type"]),
        branch=row["branch"],
        weight=float(row["weight"]),
        recorded_at=float(row["recorded_at"]),
        metadata=meta_raw,
    )


def _row_to_checkpoint(row: sqlite3.Row) -> Checkpoint:
    def _load_list(col: str) -> tuple[str, ...]:
        raw = json.loads(row[col]) if row[col] else []
        return tuple(str(x) for x in raw)

    meta_raw = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    return Checkpoint(
        checkpoint_id=str(row["checkpoint_id"]),
        branch=str(row["branch"]),
        project=str(row["project"]),
        agent=str(row["agent"]),
        goal=str(row["goal"]),
        completed_tasks=_load_list("completed_tasks_json"),
        pending_tasks=_load_list("pending_tasks_json"),
        known_issues=_load_list("known_issues_json"),
        failed_attempts=_load_list("failed_attempts_json"),
        relevant_files=_load_list("relevant_files_json"),
        next_steps=_load_list("next_steps_json"),
        summary=str(row["summary"]),
        node_id=str(row["node_id"]) if row["node_id"] is not None else None,
        created_at=float(row["created_at"]),
        metadata=meta_raw,
    )


class Storage:
    """Local-first SQLite WAL + FTS5 persistence layer for episodag."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            parent = Path(self.db_path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._tx_depth = 0
        self._configure_pragmas()
        self._migrate()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA temp_store = MEMORY")
        self._conn.execute("PRAGMA busy_timeout = 5000")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements inside an atomic transaction (supports nesting via savepoints)."""
        if self._tx_depth == 0:
            self._conn.execute("BEGIN")
        else:
            self._conn.execute(f"SAVEPOINT sp_{self._tx_depth}")
        self._tx_depth += 1
        try:
            yield self._conn
        except Exception:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self._conn.execute("ROLLBACK")
            else:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT sp_{self._tx_depth}")
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._tx_depth}")
            raise
        else:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self._conn.execute("COMMIT")
            else:
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._tx_depth}")

    def schema_version(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
        ).fetchone()
        return int(row["v"]) if row is not None else 0

    def _migrate(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at REAL NOT NULL,
                description TEXT NOT NULL
            )
            """
        )
        current = self.schema_version()
        if current > SCHEMA_VERSION:
            raise SchemaMigrationError(
                f"Database schema version {current} is newer than supported version {SCHEMA_VERSION}"
            )
        if current < 1:
            self._apply_migration_v1()
        if current < 2:
            self._apply_migration_v2()
        if current < 3:
            self._apply_migration_v3()
        if current < 4:
            self._apply_migration_v4()
        if current < 5:
            self._apply_migration_v5()

    def _apply_migration_v1(self) -> None:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS branches (
                name TEXT PRIMARY KEY,
                parent_branch TEXT,
                forked_at REAL NOT NULL,
                description TEXT NOT NULL DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                branch TEXT NOT NULL REFERENCES branches(name) ON DELETE CASCADE,
                node_id TEXT NOT NULL,
                layer TEXT NOT NULL CHECK (layer IN ('working', 'episodic', 'semantic')),
                content TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT '',
                predicate TEXT NOT NULL DEFAULT '',
                value TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
                pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
                token_count INTEGER NOT NULL DEFAULT 1 CHECK (token_count >= 1),
                valid_from REAL NOT NULL,
                valid_to REAL,
                recorded_at REAL NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                tags_text TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                content_hash TEXT NOT NULL,
                superseded_by TEXT,
                UNIQUE(branch, node_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                branch TEXT NOT NULL REFERENCES branches(name) ON DELETE CASCADE,
                edge_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL CHECK (
                    edge_type IN ('caused_by', 'supports', 'contradicts', 'supersedes', 'derived_from')
                ),
                weight REAL NOT NULL DEFAULT 1.0,
                recorded_at REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(branch, edge_id),
                UNIQUE(branch, source_id, target_id, edge_type),
                FOREIGN KEY (branch, source_id) REFERENCES nodes(branch, node_id) ON DELETE CASCADE,
                FOREIGN KEY (branch, target_id) REFERENCES nodes(branch, node_id) ON DELETE CASCADE
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_temporal ON nodes(branch, valid_from, valid_to)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_layer_valid ON nodes(branch, layer, valid_to, valid_from)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_subject ON nodes(branch, subject, predicate, valid_to)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_pinned ON nodes(branch, pinned, valid_to)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_layer_rec ON nodes(branch, layer, recorded_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_hash ON nodes(branch, content_hash)",
            "CREATE INDEX IF NOT EXISTS idx_nodes_branch_recorded ON nodes(branch, recorded_at)",
            "CREATE INDEX IF NOT EXISTS idx_edges_branch_source ON edges(branch, source_id, edge_type)",
            "CREATE INDEX IF NOT EXISTS idx_edges_branch_target ON edges(branch, target_id, edge_type)",
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                content,
                subject,
                predicate,
                value,
                tags_text,
                content='nodes',
                content_rowid='id',
                tokenize='porter unicode61'
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
                INSERT INTO nodes_fts(rowid, content, subject, predicate, value, tags_text)
                VALUES (new.id, new.content, new.subject, new.predicate, new.value, new.tags_text);
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, content, subject, predicate, value, tags_text)
                VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.value, old.tags_text);
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS nodes_au AFTER UPDATE ON nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, content, subject, predicate, value, tags_text)
                VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.value, old.tags_text);
                INSERT INTO nodes_fts(rowid, content, subject, predicate, value, tags_text)
                VALUES (new.id, new.content, new.subject, new.predicate, new.value, new.tags_text);
            END
            """,
            """
            CREATE VIEW IF NOT EXISTS v_active_nodes AS
            SELECT * FROM nodes WHERE valid_to IS NULL
            """,
            """
            CREATE VIEW IF NOT EXISTS v_semantic_beliefs AS
            SELECT * FROM nodes
            WHERE layer = 'semantic'
            ORDER BY branch ASC, subject ASC, predicate ASC, valid_from ASC, node_id ASC
            """,
            """
            CREATE VIEW IF NOT EXISTS v_branch_summary AS
            SELECT
                b.name AS branch,
                b.parent_branch,
                b.forked_at,
                b.description,
                (SELECT COUNT(*) FROM nodes n WHERE n.branch = b.name) AS node_count,
                (SELECT COUNT(*) FROM nodes n WHERE n.branch = b.name AND n.valid_to IS NULL) AS active_count,
                (SELECT COUNT(*) FROM edges e WHERE e.branch = b.name) AS edge_count
            FROM branches b
            """,
        ]
        with self.transaction():
            for stmt in ddl_statements:
                self._conn.execute(stmt)
            now = now_utc()
            self._conn.execute(
                """
                INSERT OR IGNORE INTO branches(name, parent_branch, forked_at, description)
                VALUES ('main', NULL, ?, 'Default primary memory branch')
                """,
                (now,),
            )
            self._conn.execute(
                """
                INSERT INTO schema_migrations(version, applied_at, description)
                VALUES (1, ?, 'Core nodes, causal edges, FTS5 index, and branch-scoped views')
                """,
                (now,),
            )

    def _apply_migration_v2(self) -> None:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS snapshots (
                snapshot_id TEXT PRIMARY KEY,
                branch TEXT NOT NULL,
                created_at REAL NOT NULL,
                label TEXT NOT NULL DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS snapshot_nodes (
                snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                node_id TEXT NOT NULL,
                layer TEXT NOT NULL,
                content TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value TEXT NOT NULL,
                confidence REAL NOT NULL,
                pinned INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                valid_from REAL NOT NULL,
                valid_to REAL,
                recorded_at REAL NOT NULL,
                tags_json TEXT NOT NULL,
                tags_text TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                superseded_by TEXT,
                PRIMARY KEY (snapshot_id, node_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS snapshot_edges (
                snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                edge_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL NOT NULL,
                recorded_at REAL NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (snapshot_id, edge_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS node_embeddings (
                branch TEXT NOT NULL,
                node_id TEXT NOT NULL,
                model TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY (branch, node_id, model),
                FOREIGN KEY (branch, node_id) REFERENCES nodes(branch, node_id) ON DELETE CASCADE
            )
            """,
        ]
        with self.transaction():
            for stmt in ddl_statements:
                self._conn.execute(stmt)
            now = now_utc()
            self._conn.execute(
                "INSERT OR IGNORE INTO kv_state(key, value) VALUES ('current_branch', 'main')"
            )
            self._conn.execute(
                """
                INSERT INTO schema_migrations(version, applied_at, description)
                VALUES (2, ?, 'Branch checkout state, immutable snapshots, and embedding cache')
                """,
                (now,),
            )

    def _apply_migration_v3(self) -> None:
        with self.transaction():
            node_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()
            }
            if "search_terms" not in node_cols:
                self._conn.execute(
                    "ALTER TABLE nodes ADD COLUMN search_terms TEXT NOT NULL DEFAULT ''"
                )

            snap_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(snapshot_nodes)").fetchall()
            }
            if "search_terms" not in snap_cols:
                self._conn.execute(
                    "ALTER TABLE snapshot_nodes ADD COLUMN search_terms TEXT NOT NULL DEFAULT ''"
                )

            # Drop legacy triggers and FTS5 table before rebuilding with search_terms column.
            self._conn.execute("DROP TRIGGER IF EXISTS nodes_ai")
            self._conn.execute("DROP TRIGGER IF EXISTS nodes_ad")
            self._conn.execute("DROP TRIGGER IF EXISTS nodes_au")
            self._conn.execute("DROP TABLE IF EXISTS nodes_fts")

            # Backfill CJK search terms for any pre-existing v2 rows.
            existing_rows = self._conn.execute(
                "SELECT id, content, subject, predicate, value, tags_text FROM nodes"
            ).fetchall()
            updates: list[tuple[str, int]] = []
            for row in existing_rows:
                st = build_cjk_search_terms(
                    str(row["content"]),
                    str(row["subject"]),
                    str(row["predicate"]),
                    str(row["value"]),
                    str(row["tags_text"]),
                )
                if st:
                    updates.append((st, int(row["id"])))
            if updates:
                self._conn.executemany(
                    "UPDATE nodes SET search_terms = ? WHERE id = ?",
                    updates,
                )

            self._conn.execute(
                """
                CREATE VIRTUAL TABLE nodes_fts USING fts5(
                    content,
                    subject,
                    predicate,
                    value,
                    tags_text,
                    search_terms,
                    content='nodes',
                    content_rowid='id',
                    tokenize='porter unicode61'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
                    INSERT INTO nodes_fts(rowid, content, subject, predicate, value, tags_text, search_terms)
                    VALUES (new.id, new.content, new.subject, new.predicate, new.value, new.tags_text, new.search_terms);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
                    INSERT INTO nodes_fts(nodes_fts, rowid, content, subject, predicate, value, tags_text, search_terms)
                    VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.value, old.tags_text, old.search_terms);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER nodes_au AFTER UPDATE ON nodes BEGIN
                    INSERT INTO nodes_fts(nodes_fts, rowid, content, subject, predicate, value, tags_text, search_terms)
                    VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.value, old.tags_text, old.search_terms);
                    INSERT INTO nodes_fts(rowid, content, subject, predicate, value, tags_text, search_terms)
                    VALUES (new.id, new.content, new.subject, new.predicate, new.value, new.tags_text, new.search_terms);
                END
                """
            )
            self._conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES ('rebuild')")
            now = now_utc()
            self._conn.execute(
                """
                INSERT INTO schema_migrations(version, applied_at, description)
                VALUES (3, ?, 'Multilingual CJK FTS5 search_terms indexing')
                """,
                (now,),
            )

    def _apply_migration_v4(self) -> None:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                branch TEXT NOT NULL REFERENCES branches(name) ON DELETE CASCADE,
                checkpoint_id TEXT NOT NULL,
                project TEXT NOT NULL DEFAULT '',
                agent TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL DEFAULT '',
                completed_tasks_json TEXT NOT NULL DEFAULT '[]',
                pending_tasks_json TEXT NOT NULL DEFAULT '[]',
                known_issues_json TEXT NOT NULL DEFAULT '[]',
                failed_attempts_json TEXT NOT NULL DEFAULT '[]',
                relevant_files_json TEXT NOT NULL DEFAULT '[]',
                next_steps_json TEXT NOT NULL DEFAULT '[]',
                summary TEXT NOT NULL DEFAULT '',
                node_id TEXT,
                created_at REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (branch, checkpoint_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_checkpoints_branch_project_created
            ON checkpoints(branch, project, created_at DESC, checkpoint_id ASC)
            """,
            """
            CREATE TABLE IF NOT EXISTS snapshot_checkpoints (
                snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                checkpoint_id TEXT NOT NULL,
                project TEXT NOT NULL DEFAULT '',
                agent TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL DEFAULT '',
                completed_tasks_json TEXT NOT NULL DEFAULT '[]',
                pending_tasks_json TEXT NOT NULL DEFAULT '[]',
                known_issues_json TEXT NOT NULL DEFAULT '[]',
                failed_attempts_json TEXT NOT NULL DEFAULT '[]',
                relevant_files_json TEXT NOT NULL DEFAULT '[]',
                next_steps_json TEXT NOT NULL DEFAULT '[]',
                summary TEXT NOT NULL DEFAULT '',
                node_id TEXT,
                created_at REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (snapshot_id, checkpoint_id)
            )
            """,
        ]
        with self.transaction():
            for stmt in ddl_statements:
                self._conn.execute(stmt)
            now = now_utc()
            self._conn.execute(
                """
                INSERT INTO schema_migrations(version, applied_at, description)
                VALUES (4, ?, 'Cross-agent working-state checkpoints and snapshot checkpoint history')
                """,
                (now,),
            )

    def _apply_migration_v5(self) -> None:
        with self.transaction():
            node_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()
            }
            if "scope" not in node_cols:
                self._conn.execute(
                    "ALTER TABLE nodes ADD COLUMN scope TEXT NOT NULL DEFAULT 'global'"
                )
            if "scope_id" not in node_cols:
                self._conn.execute(
                    "ALTER TABLE nodes ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''"
                )
            if "source" not in node_cols:
                self._conn.execute(
                    "ALTER TABLE nodes ADD COLUMN source TEXT NOT NULL DEFAULT 'explicit_user_statement'"
                )
            if "memory_type" not in node_cols:
                self._conn.execute(
                    "ALTER TABLE nodes ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episode'"
                )
            if "last_verified" not in node_cols:
                self._conn.execute("ALTER TABLE nodes ADD COLUMN last_verified REAL")

            snap_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(snapshot_nodes)").fetchall()
            }
            if "scope" not in snap_cols:
                self._conn.execute(
                    "ALTER TABLE snapshot_nodes ADD COLUMN scope TEXT NOT NULL DEFAULT 'global'"
                )
            if "scope_id" not in snap_cols:
                self._conn.execute(
                    "ALTER TABLE snapshot_nodes ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''"
                )
            if "source" not in snap_cols:
                self._conn.execute(
                    "ALTER TABLE snapshot_nodes ADD COLUMN source TEXT NOT NULL DEFAULT 'explicit_user_statement'"
                )
            if "memory_type" not in snap_cols:
                self._conn.execute(
                    "ALTER TABLE snapshot_nodes ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episode'"
                )
            if "last_verified" not in snap_cols:
                self._conn.execute("ALTER TABLE snapshot_nodes ADD COLUMN last_verified REAL")

            # Backfill legacy v1-v4 rows from layer, tags, and metadata cleanly.
            existing_rows = self._conn.execute(
                "SELECT id, layer, tags_json, metadata_json FROM nodes"
            ).fetchall()
            updates: list[tuple[str, str, str, str, int]] = []
            for row in existing_rows:
                layer = MemoryLayer(str(row["layer"]))
                meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
                tags = json.loads(row["tags_json"]) if row["tags_json"] else []

                raw_scope = str(meta.get("scope", "")).strip().lower()
                raw_proj = str(meta.get("project", "")).strip()
                if not raw_proj:
                    for t in tags:
                        t_str = str(t).strip()
                        if t_str.lower().startswith("project:"):
                            raw_proj = t_str.split(":", 1)[1].strip()
                            if raw_proj:
                                break

                scope_val = "global"
                scope_id_val = ""
                if raw_scope in ("global", "workspace", "project", "session"):
                    scope_val = raw_scope
                    if raw_scope == "project":
                        scope_id_val = str(meta.get("scope_id", raw_proj)).strip()
                    elif raw_scope == "workspace":
                        scope_id_val = str(meta.get("scope_id", meta.get("workspace", ""))).strip()
                    elif raw_scope == "session":
                        scope_id_val = str(meta.get("scope_id", meta.get("session", ""))).strip()
                elif raw_proj:
                    scope_val = "project"
                    scope_id_val = raw_proj

                raw_src = str(meta.get("source", "")).strip()
                try:
                    source_val = parse_memory_source(raw_src).value if raw_src else "explicit_user_statement"
                except ValueError:
                    source_val = "explicit_user_statement"

                kind_val = str(meta.get("kind", "")).strip()
                mem_type_val = infer_memory_type(kind=kind_val, layer=layer).value
                updates.append((scope_val, scope_id_val, source_val, mem_type_val, int(row["id"])))

            if updates:
                self._conn.executemany(
                    """
                    UPDATE nodes
                    SET scope = ?, scope_id = ?, source = ?, memory_type = ?
                    WHERE id = ?
                    """,
                    updates,
                )

            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_nodes_branch_scope_subject
                ON nodes(branch, scope, scope_id, subject, predicate, valid_to)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_nodes_branch_scope_valid
                ON nodes(branch, scope, scope_id, valid_to)
                """
            )
            now = now_utc()
            self._conn.execute(
                """
                INSERT INTO schema_migrations(version, applied_at, description)
                VALUES (5, ?, 'Four-level scopes (global/workspace/project/session), trust source provenance, memory_type, and last_verified')
                """,
                (now,),
            )

    def get_kv(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_kv(self, key: str, value: str) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO kv_state(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def branch_exists(self, branch: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM branches WHERE name = ?", (branch,)).fetchone()
        return row is not None

    def branch_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM branches").fetchone()
        return int(row["c"]) if row is not None else 0

    def ensure_branch_exists(self, branch: str) -> None:
        if not self.branch_exists(branch):
            raise BranchError(f"Branch does not exist: {branch!r}")

    def insert_node(self, node: MemoryNode) -> MemoryNode:
        """Persist a memory node on its branch (idempotent on exact branch+node_id)."""
        self.ensure_branch_exists(node.branch)
        tags_json = json.dumps(list(node.tags), ensure_ascii=True)
        tags_text = " ".join(node.tags)
        search_terms = build_cjk_search_terms(
            node.content, node.subject, node.predicate, node.value, tags_text
        )
        meta_json = json.dumps(node.metadata, sort_keys=True, ensure_ascii=True)
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO nodes(
                    branch, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch, node_id) DO UPDATE SET
                    layer = excluded.layer,
                    content = excluded.content,
                    subject = excluded.subject,
                    predicate = excluded.predicate,
                    value = excluded.value,
                    confidence = excluded.confidence,
                    pinned = excluded.pinned,
                    token_count = excluded.token_count,
                    valid_from = excluded.valid_from,
                    valid_to = excluded.valid_to,
                    recorded_at = excluded.recorded_at,
                    tags_json = excluded.tags_json,
                    tags_text = excluded.tags_text,
                    search_terms = excluded.search_terms,
                    metadata_json = excluded.metadata_json,
                    content_hash = excluded.content_hash,
                    superseded_by = excluded.superseded_by,
                    scope = excluded.scope,
                    scope_id = excluded.scope_id,
                    source = excluded.source,
                    memory_type = excluded.memory_type,
                    last_verified = excluded.last_verified
                """,
                (
                    node.branch,
                    node.node_id,
                    node.layer.value,
                    node.content,
                    node.subject,
                    node.predicate,
                    node.value,
                    node.confidence,
                    1 if node.pinned else 0,
                    max(1, node.token_count),
                    node.valid_from,
                    node.valid_to,
                    node.recorded_at,
                    tags_json,
                    tags_text,
                    search_terms,
                    meta_json,
                    node.content_hash,
                    node.superseded_by,
                    node.scope.value,
                    node.scope_id,
                    node.source.value,
                    node.memory_type.value,
                    node.last_verified,
                ),
            )
        return node

    def insert_nodes_batch(self, nodes: Sequence[MemoryNode]) -> int:
        """Persist a batch of memory nodes inside a single SQLite transaction."""
        if not nodes:
            return 0
        branches = {n.branch for n in nodes}
        for b in branches:
            self.ensure_branch_exists(b)
        rows = []
        for n in nodes:
            tags_text = " ".join(n.tags)
            rows.append(
                (
                    n.branch,
                    n.node_id,
                    n.layer.value,
                    n.content,
                    n.subject,
                    n.predicate,
                    n.value,
                    n.confidence,
                    1 if n.pinned else 0,
                    max(1, n.token_count),
                    n.valid_from,
                    n.valid_to,
                    n.recorded_at,
                    json.dumps(list(n.tags), ensure_ascii=True),
                    tags_text,
                    build_cjk_search_terms(
                        n.content, n.subject, n.predicate, n.value, tags_text
                    ),
                    json.dumps(n.metadata, sort_keys=True, ensure_ascii=True),
                    n.content_hash,
                    n.superseded_by,
                    n.scope.value,
                    n.scope_id,
                    n.source.value,
                    n.memory_type.value,
                    n.last_verified,
                )
            )
        with self.transaction():
            self._conn.executemany(
                """
                INSERT INTO nodes(
                    branch, node_id, layer, content, subject, predicate, value,
                    confidence, pinned, token_count, valid_from, valid_to, recorded_at,
                    tags_json, tags_text, search_terms, metadata_json, content_hash, superseded_by,
                    scope, scope_id, source, memory_type, last_verified
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch, node_id) DO UPDATE SET
                    layer = excluded.layer,
                    content = excluded.content,
                    subject = excluded.subject,
                    predicate = excluded.predicate,
                    value = excluded.value,
                    confidence = excluded.confidence,
                    pinned = excluded.pinned,
                    token_count = excluded.token_count,
                    valid_from = excluded.valid_from,
                    valid_to = excluded.valid_to,
                    recorded_at = excluded.recorded_at,
                    tags_json = excluded.tags_json,
                    tags_text = excluded.tags_text,
                    search_terms = excluded.search_terms,
                    metadata_json = excluded.metadata_json,
                    content_hash = excluded.content_hash,
                    superseded_by = excluded.superseded_by,
                    scope = excluded.scope,
                    scope_id = excluded.scope_id,
                    source = excluded.source,
                    memory_type = excluded.memory_type,
                    last_verified = excluded.last_verified
                """,
                rows,
            )
        return len(rows)

    def get_node(self, node_id: str, branch: str = "main") -> MemoryNode | None:
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE branch = ? AND node_id = ?",
            (branch, node_id),
        ).fetchone()
        return _row_to_node(row) if row is not None else None

    def require_node(self, node_id: str, branch: str = "main") -> MemoryNode:
        node = self.get_node(node_id, branch=branch)
        if node is None:
            raise NodeNotFoundError(f"Node {node_id!r} not found on branch {branch!r}")
        return node

    def get_nodes_by_ids(
        self,
        node_ids: Sequence[str],
        branch: str = "main",
    ) -> dict[str, MemoryNode]:
        if not node_ids:
            return {}
        unique_ids = list(dict.fromkeys(node_ids))
        result: dict[str, MemoryNode] = {}
        chunk_size = 500
        for i in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT * FROM nodes WHERE branch = ? AND node_id IN ({placeholders})",
                [branch, *chunk],
            ).fetchall()
            for row in rows:
                node = _row_to_node(row)
                result[node.node_id] = node
        return result

    def update_node_validity(
        self,
        node_id: str,
        branch: str,
        valid_to: float | None,
        superseded_by: str | None,
    ) -> None:
        with self.transaction():
            cur = self._conn.execute(
                """
                UPDATE nodes
                SET valid_to = ?, superseded_by = ?
                WHERE branch = ? AND node_id = ?
                """,
                (valid_to, superseded_by, branch, node_id),
            )
            if cur.rowcount == 0:
                raise NodeNotFoundError(f"Node {node_id!r} not found on branch {branch!r}")

    def update_node_metadata(
        self,
        node_id: str,
        branch: str,
        metadata: dict[str, Any],
    ) -> None:
        meta_json = json.dumps(metadata, sort_keys=True, ensure_ascii=True)
        with self.transaction():
            cur = self._conn.execute(
                """
                UPDATE nodes
                SET metadata_json = ?
                WHERE branch = ? AND node_id = ?
                """,
                (meta_json, branch, node_id),
            )
            if cur.rowcount == 0:
                raise NodeNotFoundError(f"Node {node_id!r} not found on branch {branch!r}")

    def update_node_verification(
        self,
        node_id: str,
        branch: str,
        *,
        last_verified: float,
        confidence: float | None = None,
        source: MemorySource | None = None,
    ) -> MemoryNode:
        """Update verification freshness and optional confidence/source trust tier."""
        existing = self.require_node(node_id, branch=branch)
        new_conf = float(confidence) if confidence is not None else existing.confidence
        new_source = source if source is not None else existing.source
        with self.transaction():
            self._conn.execute(
                """
                UPDATE nodes
                SET last_verified = ?, confidence = ?, source = ?
                WHERE branch = ? AND node_id = ?
                """,
                (last_verified, new_conf, new_source.value, branch, node_id),
            )
        return self.require_node(node_id, branch=branch)

    def delete_nodes(self, node_ids: Sequence[str], branch: str) -> tuple[int, int]:
        """Delete specified nodes and cascade their incident edges on ``branch``."""
        if not node_ids:
            return (0, 0)
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self.transaction():
            edge_count_row = self._conn.execute(
                f"""
                SELECT COUNT(*) AS cnt FROM edges
                WHERE branch = ? AND (source_id IN ({placeholders}) OR target_id IN ({placeholders}))
                """,
                [branch, *unique_ids, *unique_ids],
            ).fetchone()
            pruned_edges = int(edge_count_row["cnt"]) if edge_count_row else 0
            cur = self._conn.execute(
                f"DELETE FROM nodes WHERE branch = ? AND node_id IN ({placeholders})",
                [branch, *unique_ids],
            )
            return (cur.rowcount, pruned_edges)

    def list_nodes(
        self,
        branch: str = "main",
        *,
        layer: MemoryLayer | None = None,
        scope: MemoryScope | None = None,
        scope_id: str | None = None,
        source: MemorySource | None = None,
        memory_type: MemoryType | None = None,
        as_of: float | None = None,
        recorded_as_of: float | None = None,
        include_superseded: bool = False,
        subject: str | None = None,
        predicate: str | None = None,
        pinned_only: bool = False,
        limit: int | None = None,
    ) -> list[MemoryNode]:
        """Query nodes on a branch with optional bi-temporal, scope, and provenance filtering."""
        self.ensure_branch_exists(branch)
        clauses = ["branch = ?"]
        params: list[Any] = [branch]

        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer.value)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope.value)
        if scope_id is not None:
            clauses.append("LOWER(scope_id) = LOWER(?)")
            params.append(scope_id.strip())
        if source is not None:
            clauses.append("source = ?")
            params.append(source.value)
        if memory_type is not None:
            clauses.append("memory_type = ?")
            params.append(memory_type.value)
        if subject is not None:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(subject)
        if predicate is not None:
            clauses.append("LOWER(predicate) = LOWER(?)")
            params.append(predicate)
        if pinned_only:
            clauses.append("pinned = 1")
        if recorded_as_of is not None:
            clauses.append("recorded_at <= ?")
            params.append(recorded_as_of)

        if as_of is not None:
            clauses.append("valid_from <= ?")
            params.append(as_of)
            if not include_superseded:
                clauses.append("(valid_to IS NULL OR valid_to > ?)")
                params.append(as_of)
        elif not include_superseded:
            clauses.append("valid_to IS NULL")

        order_clause = (
            "ORDER BY node_id ASC"
            if (pinned_only and limit is None)
            else "ORDER BY recorded_at DESC, node_id ASC"
        )
        sql = f"SELECT * FROM nodes WHERE {' AND '.join(clauses)} {order_clause}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_node(r) for r in rows]

    def find_active_beliefs(
        self,
        branch: str,
        subject: str,
        predicate: str | None = None,
        as_of: float | None = None,
        *,
        scope: MemoryScope | None = None,
        scope_id: str | None = None,
    ) -> list[MemoryNode]:
        """Find currently active semantic beliefs matching a subject, predicate, and optional scope."""
        if not subject.strip():
            return []
        return self.list_nodes(
            branch=branch,
            layer=MemoryLayer.SEMANTIC,
            scope=scope,
            scope_id=scope_id,
            subject=subject,
            predicate=predicate if predicate else None,
            as_of=as_of,
            include_superseded=False,
        )

    def fts_search(
        self,
        query: str,
        branch: str = "main",
        limit: int = 256,
    ) -> list[tuple[MemoryNode, float]]:
        """Run an FTS5 BM25 search restricted to ``branch`` (includes both active and superseded)."""
        fts_expr = sanitize_fts_query(query)
        if not fts_expr:
            return []
        rows = self._conn.execute(
            """
            SELECT n.*, bm25(nodes_fts, 1.0, 2.0, 1.5, 1.5, 1.2, 1.0) AS bm25_rank
            FROM nodes_fts
            JOIN nodes n ON n.id = nodes_fts.rowid
            WHERE nodes_fts MATCH ? AND n.branch = ?
            ORDER BY bm25_rank ASC, n.node_id ASC
            LIMIT ?
            """,
            (fts_expr, branch, limit),
        ).fetchall()
        return [(_row_to_node(r), float(r["bm25_rank"])) for r in rows]

    def fts_search_other_branches(
        self,
        query: str,
        exclude_branch: str,
        limit: int = 64,
    ) -> list[tuple[MemoryNode, float]]:
        """Find query-matching nodes located on other branches for provenance auditing."""
        fts_expr = sanitize_fts_query(query)
        if not fts_expr:
            return []
        rows = self._conn.execute(
            """
            SELECT n.*, bm25(nodes_fts, 1.0, 2.0, 1.5, 1.5, 1.2, 1.0) AS bm25_rank
            FROM nodes_fts
            JOIN nodes n ON n.id = nodes_fts.rowid
            WHERE nodes_fts MATCH ? AND n.branch != ?
            ORDER BY bm25_rank ASC, n.branch ASC, n.node_id ASC
            LIMIT ?
            """,
            (fts_expr, exclude_branch, limit),
        ).fetchall()
        return [(_row_to_node(r), float(r["bm25_rank"])) for r in rows]

    def count_nodes(self, branch: str, active_only: bool = True, as_of: float | None = None) -> int:
        if as_of is not None:
            if active_only:
                row = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM nodes
                    WHERE branch = ? AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                    """,
                    (branch, as_of, as_of),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM nodes WHERE branch = ? AND valid_from <= ?",
                    (branch, as_of),
                ).fetchone()
        elif active_only:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM nodes WHERE branch = ? AND valid_to IS NULL",
                (branch,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM nodes WHERE branch = ?",
                (branch,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def insert_edge(self, edge: CausalEdge) -> CausalEdge:
        self.ensure_branch_exists(edge.branch)
        meta_json = json.dumps(edge.metadata, sort_keys=True, ensure_ascii=True)
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO edges(
                    branch, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch, source_id, target_id, edge_type) DO UPDATE SET
                    weight = excluded.weight,
                    recorded_at = excluded.recorded_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    edge.branch,
                    edge.edge_id,
                    edge.source_id,
                    edge.target_id,
                    edge.edge_type.value,
                    edge.weight,
                    edge.recorded_at,
                    meta_json,
                ),
            )
        return edge

    def insert_edges_batch(self, edges: Sequence[CausalEdge]) -> int:
        if not edges:
            return 0
        rows = [
            (
                e.branch,
                e.edge_id,
                e.source_id,
                e.target_id,
                e.edge_type.value,
                e.weight,
                e.recorded_at,
                json.dumps(e.metadata, sort_keys=True, ensure_ascii=True),
            )
            for e in edges
        ]
        with self.transaction():
            self._conn.executemany(
                """
                INSERT INTO edges(
                    branch, edge_id, source_id, target_id, edge_type,
                    weight, recorded_at, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch, source_id, target_id, edge_type) DO UPDATE SET
                    weight = excluded.weight,
                    recorded_at = excluded.recorded_at,
                    metadata_json = excluded.metadata_json
                """,
                rows,
            )
        return len(rows)

    def get_edges_from(
        self,
        node_id: str,
        branch: str = "main",
        edge_types: Sequence[EdgeType] | None = None,
    ) -> list[CausalEdge]:
        if edge_types:
            placeholders = ",".join("?" for _ in edge_types)
            rows = self._conn.execute(
                f"""
                SELECT * FROM edges
                WHERE branch = ? AND source_id = ? AND edge_type IN ({placeholders})
                ORDER BY edge_type ASC, target_id ASC, edge_id ASC
                """,
                [branch, node_id, *(e.value for e in edge_types)],
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM edges
                WHERE branch = ? AND source_id = ?
                ORDER BY edge_type ASC, target_id ASC, edge_id ASC
                """,
                (branch, node_id),
            ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_edges_from_many(
        self,
        node_ids: Sequence[str],
        branch: str = "main",
        edge_types: Sequence[EdgeType] | None = None,
    ) -> list[CausalEdge]:
        """Return all outgoing edges from any node in ``node_ids`` in a single query."""
        if not node_ids:
            return []
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        params: list[Any] = [branch, *unique_ids]
        type_clause = ""
        if edge_types:
            t_placeholders = ",".join("?" for _ in edge_types)
            type_clause = f" AND edge_type IN ({t_placeholders})"
            params.extend(e.value for e in edge_types)
        rows = self._conn.execute(
            f"""
            SELECT * FROM edges
            WHERE branch = ? AND source_id IN ({placeholders}){type_clause}
            ORDER BY source_id ASC, edge_type ASC, target_id ASC, edge_id ASC
            """,
            params,
        ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_edges_to(
        self,
        node_id: str,
        branch: str = "main",
        edge_types: Sequence[EdgeType] | None = None,
    ) -> list[CausalEdge]:
        if edge_types:
            placeholders = ",".join("?" for _ in edge_types)
            rows = self._conn.execute(
                f"""
                SELECT * FROM edges
                WHERE branch = ? AND target_id = ? AND edge_type IN ({placeholders})
                ORDER BY edge_type ASC, source_id ASC, edge_id ASC
                """,
                [branch, node_id, *(e.value for e in edge_types)],
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM edges
                WHERE branch = ? AND target_id = ?
                ORDER BY edge_type ASC, source_id ASC, edge_id ASC
                """,
                (branch, node_id),
            ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_edges_between(
        self,
        node_ids: Sequence[str],
        branch: str = "main",
    ) -> list[CausalEdge]:
        """Return all edges whose source AND target both belong to ``node_ids``."""
        if not node_ids:
            return []
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self._conn.execute(
            f"""
            SELECT * FROM edges
            WHERE branch = ? AND source_id IN ({placeholders}) AND target_id IN ({placeholders})
            ORDER BY source_id ASC, edge_type ASC, target_id ASC
            """,
            [branch, *unique_ids, *unique_ids],
        ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_edges_incident(
        self,
        node_ids: Sequence[str],
        branch: str = "main",
        edge_types: Sequence[EdgeType] | None = None,
    ) -> list[CausalEdge]:
        """Return all edges incident to any node in ``node_ids``."""
        if not node_ids:
            return []
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        params: list[Any] = [branch, *unique_ids, *unique_ids]
        type_clause = ""
        if edge_types:
            t_placeholders = ",".join("?" for _ in edge_types)
            type_clause = f" AND edge_type IN ({t_placeholders})"
            params.extend(e.value for e in edge_types)
        rows = self._conn.execute(
            f"""
            SELECT * FROM edges
            WHERE branch = ?
              AND (source_id IN ({placeholders}) OR target_id IN ({placeholders}))
              {type_clause}
            ORDER BY source_id ASC, edge_type ASC, target_id ASC
            """,
            params,
        ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def list_edges(
        self,
        branch: str = "main",
        edge_type: EdgeType | None = None,
    ) -> list[CausalEdge]:
        self.ensure_branch_exists(branch)
        if edge_type is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM edges
                WHERE branch = ? AND edge_type = ?
                ORDER BY source_id ASC, target_id ASC, edge_id ASC
                """,
                (branch, edge_type.value),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM edges
                WHERE branch = ?
                ORDER BY source_id ASC, edge_type ASC, target_id ASC
                """,
                (branch,),
            ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_embedding(self, branch: str, node_id: str, model: str) -> list[float] | None:
        row = self._conn.execute(
            """
            SELECT vector_json FROM node_embeddings
            WHERE branch = ? AND node_id = ? AND model = ?
            """,
            (branch, node_id, model),
        ).fetchone()
        if row is None:
            return None
        return [float(x) for x in json.loads(row["vector_json"])]

    def upsert_embedding(
        self,
        branch: str,
        node_id: str,
        model: str,
        vector: Sequence[float],
    ) -> None:
        payload = json.dumps([float(x) for x in vector])
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO node_embeddings(branch, node_id, model, vector_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(branch, node_id, model) DO UPDATE SET vector_json = excluded.vector_json
                """,
                (branch, node_id, model, payload),
            )

    def insert_checkpoint(self, checkpoint: Checkpoint) -> Checkpoint:
        """Persist a branch-scoped working-state checkpoint."""
        self.ensure_branch_exists(checkpoint.branch)
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO checkpoints(
                    branch, checkpoint_id, project, agent, goal,
                    completed_tasks_json, pending_tasks_json, known_issues_json,
                    failed_attempts_json, relevant_files_json, next_steps_json,
                    summary, node_id, created_at, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch, checkpoint_id) DO UPDATE SET
                    project = excluded.project,
                    agent = excluded.agent,
                    goal = excluded.goal,
                    completed_tasks_json = excluded.completed_tasks_json,
                    pending_tasks_json = excluded.pending_tasks_json,
                    known_issues_json = excluded.known_issues_json,
                    failed_attempts_json = excluded.failed_attempts_json,
                    relevant_files_json = excluded.relevant_files_json,
                    next_steps_json = excluded.next_steps_json,
                    summary = excluded.summary,
                    node_id = excluded.node_id,
                    created_at = excluded.created_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    checkpoint.branch,
                    checkpoint.checkpoint_id,
                    checkpoint.project,
                    checkpoint.agent,
                    checkpoint.goal,
                    json.dumps(list(checkpoint.completed_tasks), ensure_ascii=True),
                    json.dumps(list(checkpoint.pending_tasks), ensure_ascii=True),
                    json.dumps(list(checkpoint.known_issues), ensure_ascii=True),
                    json.dumps(list(checkpoint.failed_attempts), ensure_ascii=True),
                    json.dumps(list(checkpoint.relevant_files), ensure_ascii=True),
                    json.dumps(list(checkpoint.next_steps), ensure_ascii=True),
                    checkpoint.summary,
                    checkpoint.node_id,
                    checkpoint.created_at,
                    json.dumps(checkpoint.metadata, sort_keys=True, ensure_ascii=True),
                ),
            )
        return checkpoint

    def get_checkpoint(self, checkpoint_id: str, branch: str = "main") -> Checkpoint | None:
        self.ensure_branch_exists(branch)
        row = self._conn.execute(
            "SELECT * FROM checkpoints WHERE branch = ? AND checkpoint_id = ?",
            (branch, checkpoint_id),
        ).fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    def get_latest_checkpoint(
        self,
        branch: str = "main",
        *,
        project: str | None = None,
        as_of: float | None = None,
    ) -> Checkpoint | None:
        self.ensure_branch_exists(branch)
        clauses = ["branch = ?"]
        params: list[Any] = [branch]
        if project is not None and project.strip():
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        if as_of is not None:
            clauses.append("created_at <= ?")
            params.append(as_of)
        sql = (
            f"SELECT * FROM checkpoints WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, checkpoint_id DESC LIMIT 1"
        )
        row = self._conn.execute(sql, params).fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(
        self,
        branch: str = "main",
        *,
        project: str | None = None,
        limit: int | None = None,
    ) -> list[Checkpoint]:
        self.ensure_branch_exists(branch)
        clauses = ["branch = ?"]
        params: list[Any] = [branch]
        if project is not None and project.strip():
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        sql = (
            f"SELECT * FROM checkpoints WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, checkpoint_id DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_checkpoint(r) for r in rows]

    def optimize(self, vacuum: bool = False) -> bool:
        """Run SQLite query-planner optimization and optional VACUUM."""
        self._conn.execute("PRAGMA optimize")
        if vacuum and self.db_path != ":memory:":
            self._conn.execute("VACUUM")
            return True
        return False

    def stats(self, branch: str | None = None) -> StoreStats:
        """Return aggregate storage and graph metrics for a branch (or current branch)."""
        current = self.get_kv("current_branch", "main") or "main"
        target_branch = branch or current
        self.ensure_branch_exists(target_branch)

        branch_count = int(
            self._conn.execute("SELECT COUNT(*) AS c FROM branches").fetchone()["c"]
        )
        snapshot_count = int(
            self._conn.execute("SELECT COUNT(*) AS c FROM snapshots").fetchone()["c"]
        )
        checkpoint_count = int(
            self._conn.execute(
                "SELECT COUNT(*) AS c FROM checkpoints WHERE branch = ?",
                (target_branch,),
            ).fetchone()["c"]
        )
        node_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END), 0) AS active,
                COALESCE(SUM(CASE WHEN valid_to IS NOT NULL THEN 1 ELSE 0 END), 0) AS superseded,
                COALESCE(SUM(CASE WHEN pinned = 1 AND valid_to IS NULL THEN 1 ELSE 0 END), 0) AS pinned
            FROM nodes
            WHERE branch = ?
            """,
            (target_branch,),
        ).fetchone()

        layer_rows = self._conn.execute(
            "SELECT layer, COUNT(*) AS c FROM nodes WHERE branch = ? GROUP BY layer ORDER BY layer",
            (target_branch,),
        ).fetchall()
        nodes_by_layer = {str(r["layer"]): int(r["c"]) for r in layer_rows}

        scope_rows = self._conn.execute(
            "SELECT scope, COUNT(*) AS c FROM nodes WHERE branch = ? GROUP BY scope ORDER BY scope",
            (target_branch,),
        ).fetchall()
        nodes_by_scope = {str(r["scope"]): int(r["c"]) for r in scope_rows}

        edge_rows = self._conn.execute(
            """
            SELECT edge_type, COUNT(*) AS c
            FROM edges
            WHERE branch = ?
            GROUP BY edge_type
            ORDER BY edge_type
            """,
            (target_branch,),
        ).fetchall()
        edges_by_type = {str(r["edge_type"]): int(r["c"]) for r in edge_rows}
        total_edges = sum(edges_by_type.values())

        db_size = 0
        if self.db_path != ":memory:" and os.path.exists(self.db_path):
            db_size = os.path.getsize(self.db_path)

        return StoreStats(
            db_path=self.db_path,
            schema_version=self.schema_version(),
            current_branch=current,
            branch_count=branch_count,
            snapshot_count=snapshot_count,
            total_nodes=int(node_row["total"]),
            active_nodes=int(node_row["active"]),
            superseded_nodes=int(node_row["superseded"]),
            pinned_nodes=int(node_row["pinned"]),
            total_edges=total_edges,
            nodes_by_layer=nodes_by_layer,
            edges_by_type=edges_by_type,
            db_size_bytes=db_size,
            checkpoint_count=checkpoint_count,
            nodes_by_scope=nodes_by_scope,
        )
