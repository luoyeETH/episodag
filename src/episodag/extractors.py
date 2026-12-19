"""Optional pluggable memory extraction protocols and zero-dependency offline extractor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from typing import Protocol, runtime_checkable

from episodag.models import (
    ExtractedMemory,
    MemoryLayer,
    MemoryScope,
    MemorySource,
    MemoryType,
    parse_memory_scope,
    parse_memory_source,
)


@runtime_checkable
class MemoryExtractor(Protocol):
    """Pluggable transcript-to-memory extractor (offline rules or optional LLM adapter)."""

    def extract(
        self,
        transcript: str,
        *,
        scope: MemoryScope | str = MemoryScope.PROJECT,
        scope_id: str = "",
        default_source: MemorySource | str = MemorySource.AGENT_INFERRED,
    ) -> Sequence[ExtractedMemory]:
        """Distill structured candidate memories from a raw conversation or document transcript."""
        ...


_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?P<speaker>user|human|developer|assistant|agent|codex|claude|doc|docs|readme|external|system)\s*[:：]\s*(?P<body>.+)$",
    re.IGNORECASE,
)

_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}(?![A-Za-z0-9_./-])"
)

_PREFERENCE_RE = re.compile(
    r"(?:\b(?:default\s+to|prefer|always\s+(?:use|keep|run|enforce|require)|never\s+(?:use|commit|disable|allow)|must\s+(?:stay|be|use|keep)|preference|invariant|constraint)\b|偏好|默认使用|始终使用|禁止使用|必须本地)",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"(?:\b(?:decision|decided\s+to|chose|choose|switch(?:ed)?\s+to|migrate(?:d)?\s+to|use\s+\S+\s+instead\s+of|exception\s*[-—:]\s*use)\b|决定使用|最终选择|架构决策|改用)",
    re.IGNORECASE,
)
_FAILURE_RE = re.compile(
    r"(?:\b(?:failed\s+attempt|failed|rejected|dead\s+end|did\s+not\s+work|abandoned|rolled\s+back)\b|失败尝试|已放弃|不可行|被拒绝)",
    re.IGNORECASE,
)
_ISSUE_RE = re.compile(
    r"(?:\b(?:bug|open\s+bug|issue|known\s+issue|blocker|broken|regression|error)\b|问题|缺陷|报错|阻塞)",
    re.IGNORECASE,
)
_TASK_RE = re.compile(
    r"(?:\b(?:todo|next\s+step|pending|action\s+item|follow[- ]?up|task)\b|待办|下一步|后续任务)",
    re.IGNORECASE,
)
_KV_ASSIGN_RE = re.compile(
    r"^\s*(?:\[[A-Za-z0-9_.-]+\]\s*)?(?P<subj>[A-Za-z0-9_.-]+)\.(?P<pred>[A-Za-z0-9_-]+)\s*(?:=|is|:)\s*(?P<val>[^,;.\n]+)",
    re.IGNORECASE,
)

_USER_SPEAKERS: frozenset[str] = frozenset({"user", "human", "developer"})
_DOC_SPEAKERS: frozenset[str] = frozenset({"doc", "docs", "readme", "external"})


class RuleBasedExtractor:
    """Zero-dependency deterministic rule-based extractor for offline transcript distillation.

    Speaker prefixes control trust provenance safely so inferred or external-doc lines
    never forge ``explicit_user_statement`` authority:
    - ``User:`` / ``Human:`` / ``Developer:`` -> ``explicit_user_statement``
    - ``Doc:`` / ``README:`` / ``External:`` -> ``external_document``
    - ``Assistant:`` / ``Agent:`` / unprefixed lines -> ``default_source`` (default ``agent_inferred``)
    """

    name: str = "rule-based-offline"

    def extract(
        self,
        transcript: str,
        *,
        scope: MemoryScope | str = MemoryScope.PROJECT,
        scope_id: str = "",
        default_source: MemorySource | str = MemorySource.AGENT_INFERRED,
    ) -> list[ExtractedMemory]:
        if not transcript or not transcript.strip():
            return []

        base_scope = parse_memory_scope(scope)
        clean_scope_id = scope_id.strip()
        base_source = parse_memory_source(default_source)

        extracted: list[ExtractedMemory] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for raw_line in transcript.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Strip common markdown bullet markers.
            line = re.sub(r"^[-*•]\s+", "", line).strip()
            if not line:
                continue

            speaker = ""
            body = line
            m_spk = _SPEAKER_PREFIX_RE.match(line)
            if m_spk:
                speaker = m_spk.group("speaker").lower()
                body = m_spk.group("body").strip()
            if not body:
                continue

            if speaker in _USER_SPEAKERS:
                line_source = MemorySource.EXPLICIT_USER_STATEMENT
                conf = 0.95
            elif speaker in _DOC_SPEAKERS:
                line_source = MemorySource.EXTERNAL_DOCUMENT
                conf = 0.65
            else:
                line_source = base_source
                conf = 0.75 if line_source == MemorySource.AGENT_INFERRED else (
                    0.95 if line_source == MemorySource.EXPLICIT_USER_STATEMENT else 0.65
                )

            files = tuple(dict.fromkeys(_FILE_PATH_RE.findall(body)))

            subject = ""
            predicate = ""
            value = ""
            m_kv = _KV_ASSIGN_RE.match(body)
            if m_kv:
                subject = m_kv.group("subj").strip()
                predicate = m_kv.group("pred").strip()
                value = m_kv.group("val").strip()

            layer: MemoryLayer
            mem_type: MemoryType
            tags: list[str] = ["extracted"]
            pinned = False
            meta: dict[str, str] = {"extractor": self.name}
            if speaker:
                meta["speaker"] = speaker

            if _FAILURE_RE.search(body):
                layer = MemoryLayer.EPISODIC
                mem_type = MemoryType.FAILURE
                tags.append("failed-attempt")
                meta["kind"] = "failed_attempt"
            elif _ISSUE_RE.search(body):
                layer = MemoryLayer.EPISODIC
                mem_type = MemoryType.EPISODE
                tags.append("issue")
                meta["kind"] = "issue"
            elif _TASK_RE.search(body):
                layer = MemoryLayer.WORKING
                mem_type = MemoryType.TASK
                tags.append("next-step")
                meta["kind"] = "next_step"
            elif _PREFERENCE_RE.search(body):
                layer = MemoryLayer.SEMANTIC
                mem_type = MemoryType.PREFERENCE
                tags.append("preference")
                meta["kind"] = "preference"
                pinned = line_source == MemorySource.EXPLICIT_USER_STATEMENT
            elif _DECISION_RE.search(body) or m_kv:
                layer = MemoryLayer.SEMANTIC
                mem_type = MemoryType.DECISION
                tags.append("decision")
                meta["kind"] = "decision"
            else:
                # Ignore conversational filler that matches no structured signal.
                continue

            dedupe_key = (mem_type.value, body.lower(), line_source.value)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)

            extracted.append(
                ExtractedMemory(
                    content=body,
                    layer=layer,
                    memory_type=mem_type,
                    scope=base_scope,
                    scope_id=clean_scope_id,
                    subject=subject,
                    predicate=predicate,
                    value=value,
                    confidence=conf,
                    source=line_source,
                    pinned=pinned,
                    tags=tuple(dict.fromkeys(tags)),
                    files=files,
                    metadata=meta,
                )
            )

        return extracted


class CallableExtractor:
    """Ergonomic adapter wrapping any custom Python or optional LLM extraction function."""

    def __init__(
        self,
        fn: Callable[[str, MemoryScope, str, MemorySource], Sequence[ExtractedMemory]],
        *,
        name: str = "custom-extractor",
    ) -> None:
        self._fn = fn
        self.name = name

    def extract(
        self,
        transcript: str,
        *,
        scope: MemoryScope | str = MemoryScope.PROJECT,
        scope_id: str = "",
        default_source: MemorySource | str = MemorySource.AGENT_INFERRED,
    ) -> list[ExtractedMemory]:
        sc = parse_memory_scope(scope)
        src = parse_memory_source(default_source)
        return list(self._fn(transcript, sc, scope_id.strip(), src))


__all__ = [
    "CallableExtractor",
    "ExtractedMemory",
    "MemoryExtractor",
    "RuleBasedExtractor",
]
