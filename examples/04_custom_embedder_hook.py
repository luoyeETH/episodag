#!/usr/bin/env python3
"""Example 4: Plugging a custom deterministic Embedder and Tokenizer into Episodag."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from episodag import Episodag, ScoringConfig


class DomainConceptEmbedder:
    """Zero-dependency semantic concept embedder implementing the Embedder protocol."""

    model_name = "domain-concepts-v1"

    CONCEPTS: tuple[tuple[str, ...], ...] = (
        ("database", "postgres", "replica", "sql", "storage"),
        ("auth", "oauth", "jwt", "session", "security", "key"),
        ("latency", "p99", "timeout", "failover", "incident"),
        ("budget", "cost", "token", "quota", "billing"),
    )

    def embed(self, text: str) -> Sequence[float]:
        low = text.lower()
        return [
            1.0 if any(term in low for term in group) else 0.0
            for group in self.CONCEPTS
        ]


class WhitespaceTokenizer:
    """Custom Tokenizer counting whitespace-delimited words."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def main() -> None:
    with Episodag(
        ":memory:",
        tokenizer=WhitespaceTokenizer(),
        embedder=DomainConceptEmbedder(),
        scoring_config=ScoringConfig(vector_weight=0.5),
    ) as mem:
        mem.add_belief(
            "Rotate JWT signing keys every 7 days.",
            subject="auth.jwt",
            predicate="rotation",
            value="7d",
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
        )
        mem.add_belief(
            "Monthly cloud spend cap is 5000 USD.",
            subject="finops.cap",
            predicate="monthly_usd",
            value="5000",
            valid_from="2026-01-01T00:00:00Z",
            recorded_at="2026-01-01T00:00:00Z",
        )

        # Query uses conceptual synonym ("oauth security") without exact "JWT" word overlap.
        bundle = mem.compile(
            "oauth security key policy",
            max_tokens=32,
            as_of="2026-01-02T00:00:00Z",
        )
        top = bundle.items[0]
        print(f"Top match: {top.node.node_id} -> {top.node.content}")
        print("Score breakdown:", top.score.to_dict())
        assert "JWT" in top.node.content


if __name__ == "__main__":
    main()
