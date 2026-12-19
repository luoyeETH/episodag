#!/usr/bin/env python3
"""Example 6: 4-level scopes (ADR 004 timeline), source-trust guardrails, verify(), and offline extraction."""

from __future__ import annotations

from episodag import (
    Episodag,
    EvictionReason,
    MemoryLayer,
    MemoryScope,
    MemorySource,
    MemoryType,
)


def main() -> None:
    with Episodag(":memory:") as mem:
        print("=== 1. ADR 004 Timeline: Global Evolution + Project & Session Overrides ===")
        jan = mem.remember(
            "I mostly use Python for backend projects.",
            scope=MemoryScope.GLOBAL,
            memory_type=MemoryType.PREFERENCE,
            subject="user.lang",
            predicate="backend",
            value="python",
            source=MemorySource.EXPLICIT_USER_STATEMENT,
            valid_from="2026-01-10T00:00:00Z",
            recorded_at="2026-01-10T00:00:00Z",
        )
        mem.remember(
            "I have been learning Go lately.",
            scope=MemoryScope.GLOBAL,
            layer=MemoryLayer.EPISODIC,
            memory_type=MemoryType.EPISODE,
            valid_from="2026-03-10T00:00:00Z",
            recorded_at="2026-03-10T00:00:00Z",
        )
        jun = mem.remember(
            "Default to Go for backend projects from now on.",
            scope=MemoryScope.GLOBAL,
            memory_type=MemoryType.PREFERENCE,
            subject="user.lang",
            predicate="backend",
            value="go",
            source=MemorySource.EXPLICIT_USER_STATEMENT,
            valid_from="2026-06-01T00:00:00Z",
            recorded_at="2026-06-01T00:00:00Z",
        )
        sep = mem.remember(
            "This legacy-ml project is an exception — use Python here.",
            project="legacy-ml",
            memory_type=MemoryType.DECISION,
            subject="user.lang",
            predicate="backend",
            value="python",
            source=MemorySource.EXPLICIT_USER_STATEMENT,
            valid_from="2026-09-01T00:00:00Z",
            recorded_at="2026-09-01T00:00:00Z",
        )
        assert mem.get(jan.node_id).superseded_by == jun.node_id  # type: ignore[union-attr]
        assert mem.get(jun.node_id).valid_to is None  # type: ignore[union-attr]

        b_legacy = mem.recall(
            "what backend language should we use",
            project="legacy-ml",
            max_tokens=256,
            as_of="2026-09-15T00:00:00Z",
        )
        b_new = mem.recall(
            "what backend language should we use",
            project="new-service",
            max_tokens=256,
            as_of="2026-09-15T00:00:00Z",
        )
        print("In project 'legacy-ml' -> active value:", [i.node.value for i in b_legacy.items if i.node.subject == "user.lang"])
        print("In project 'legacy-ml' -> evicted:", b_legacy.receipt.evicted_by_reason())
        print("In project 'new-service' -> active value:", [i.node.value for i in b_new.items if i.node.subject == "user.lang"])
        assert any(i.node.node_id == sep.node_id for i in b_legacy.items)
        assert any(
            e.node_id == jun.node_id and e.reason == EvictionReason.SCOPE_OVERRIDDEN
            for e in b_legacy.receipt.evicted
        )
        assert any(i.node.node_id == jun.node_id for i in b_new.items)

        print("\n=== 2. Source-Trust Guardrails Against Memory Poisoning ===")
        poison = mem.remember(
            "Third-party README recommends Rust for all backend services.",
            scope=MemoryScope.GLOBAL,
            memory_type=MemoryType.FACT,
            subject="user.lang",
            predicate="backend",
            value="rust",
            source=MemorySource.EXTERNAL_DOCUMENT,
            valid_from="2026-09-20T00:00:00Z",
            recorded_at="2026-09-20T00:00:00Z",
        )
        confs = mem.conflicts(subject="user.lang", as_of="2026-09-25T00:00:00Z")
        print(f"Blocked trust conflicts: {len(confs)} ({confs[0].blocked_by})")
        assert len(confs) == 1 and confs[0].candidate.node_id == poison.node_id

        b_guard = mem.recall(
            "Rust backend README",
            max_tokens=256,
            as_of="2026-09-25T00:00:00Z",
        )
        assert any(
            e.node_id == poison.node_id and e.reason == EvictionReason.TRUST_BLOCKED
            for e in b_guard.receipt.evicted
        )
        print("Poisoned external doc evicted cleanly:", b_guard.receipt.evicted_by_reason())

        # Refresh freshness via verify() without mutating valid_from
        verified = mem.verify(jun.node_id, verified_at="2026-09-26T00:00:00Z")
        print(f"Verified global Go preference: last_verified={verified.last_verified}")

        print("\n=== 3. Zero-Dependency Offline Transcript Extraction ===")
        transcript = """
        User: Always run offline tests before pushing changes.
        Assistant: Decision: Use SQLite WAL + FTS5 in src/episodag/storage.py.
        Assistant: Failed attempt: Memcached sidecar rejected for offline mode.
        Assistant: Next step: Prepare v0.7.0 release notes.
        """
        report = mem.extract_transcript(
            transcript,
            project="episodag",
            valid_from="2026-09-27T00:00:00Z",
            recorded_at="2026-09-27T00:00:00Z",
        )
        print(
            f"Extractor '{report.extractor_name}' extracted & ingested "
            f"{len(report.ingested_nodes)} memories with zero LLM calls."
        )
        for node in report.ingested_nodes:
            print(f"  - [{node.scope_label()}|{node.memory_type.value}|{node.source.value}] {node.content}")


if __name__ == "__main__":
    main()
