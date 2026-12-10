#!/usr/bin/env python3
"""Example 2: Speculative agent planning with Git-like fork, diff, merge conflict, and rollback."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodag import Episodag, MergeConflictError, MergeStrategy


def main() -> None:
    with Episodag(":memory:") as mem:
        mem.add_belief(
            "Caching tier uses Redis 7 cluster.",
            subject="infra.cache",
            predicate="engine",
            value="redis-7",
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
        )

        # Fork two isolated speculative planning branches from main.
        mem.fork("plan/valkey", from_branch="main", description="Evaluate Valkey migration")
        mem.fork("plan/dragonfly", from_branch="main", description="Evaluate Dragonfly migration")

        # Each branch explores a competing hypothesis without polluting main.
        mem.add_belief(
            "Caching tier uses Valkey 8 cluster.",
            branch="plan/valkey",
            subject="infra.cache",
            predicate="engine",
            value="valkey-8",
            valid_from="2026-01-05T10:00:00Z",
            recorded_at="2026-01-05T10:00:00Z",
        )
        mem.add_belief(
            "Caching tier uses Dragonfly.",
            branch="plan/dragonfly",
            subject="infra.cache",
            predicate="engine",
            value="dragonfly",
            valid_from="2026-01-05T11:00:00Z",
            recorded_at="2026-01-05T11:00:00Z",
        )

        # Cleanly merge plan/valkey into main (fast-forward supersession).
        r1 = mem.merge("plan/valkey", target="main", strategy=MergeStrategy.FAIL_ON_CONFLICT)
        print("Merged plan/valkey -> main:", r1.to_dict())

        # Now plan/dragonfly conflicts with main's active Valkey belief!
        diff = mem.diff("main", "plan/dragonfly")
        print("Diff main -> plan/dragonfly:", diff.to_dict()["summary"])
        for conflict in diff.potential_conflicts:
            print(f"  Conflict detected: [{conflict.kind}] {conflict.detail}")

        try:
            mem.merge("plan/dragonfly", target="main", strategy=MergeStrategy.FAIL_ON_CONFLICT)
        except MergeConflictError as exc:
            print("FAIL_ON_CONFLICT safely aborted merge:", exc)

        # Resolve explicitly with THEIRS, then demonstrate atomic rollback via pre-merge snapshot.
        r2 = mem.merge("plan/dragonfly", target="main", strategy=MergeStrategy.THEIRS)
        active_after = [n.value for n in mem.list_nodes(branch="main", subject="infra.cache")]
        print("After merge(THEIRS), active main belief:", active_after)

        mem.rollback(r2.pre_merge_snapshot_id)
        active_rolled_back = [n.value for n in mem.list_nodes(branch="main", subject="infra.cache")]
        print("After rollback, active main belief:", active_rolled_back)
        assert active_rolled_back == ["valkey-8"]


if __name__ == "__main__":
    main()
