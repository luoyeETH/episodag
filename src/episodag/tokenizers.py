"""Pluggable tokenizers: zero-dep calibrated estimator and optional exact adapters."""

from __future__ import annotations

from collections.abc import Callable
import math
import re
from typing import Literal, Protocol, runtime_checkable

TokenizerMode = Literal["estimated", "exact"]
BudgetMode = Literal["exact", "estimated"]

# Token classes for zero-dependency BPE-approximating estimation:
# - newlines (counted individually so multi-line code/JSON isn't underestimated)
# - CJK ideographs / Kana / Hangul runs (estimated ~1.5 BPE tokens/char)
# - ASCII word runs (short words=1 token, long words split at ~4 chars/token)
# - ASCII numeric runs (BPE commonly packs up to 3 digits per token)
# - non-BMP characters (Emoji etc., typically ~2 BPE tokens per codepoint)
# - remaining non-whitespace punctuation/symbols/formatters (1 token each)
_ESTIMATE_PIECE_RE = re.compile(
    r"\n"
    r"|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+"
    r"|[A-Za-z]+"
    r"|[0-9]+"
    r"|[\U00010000-\U0010ffff]"
    r"|[^\sA-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\U00010000-\U0010ffff]"
)


@runtime_checkable
class Tokenizer(Protocol):
    """Pluggable tokenizer interface for deterministic token-budget accounting."""

    def count_tokens(self, text: str) -> int:
        """Return the deterministic token count for ``text``."""
        ...


class DefaultTokenizer:
    """Deterministic, zero-dependency subword-approximating tokenizer (estimated mode).

    Calibrated to track BPE tokenizers (cl100k_base / o200k_base) closely without
    external vocabularies or downloads across English prose, Chinese/Japanese/Korean
    (CJK), source code, minified JSON, and multi-codepoint Emoji sequences.
    """

    name: str = "default-estimated"
    mode: TokenizerMode = "estimated"
    is_exact: bool = False

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if not text.strip():
            # Pure whitespace/newlines: count newlines explicitly if present, else 0.
            return text.count("\n")

        total = 0
        for piece in _ESTIMATE_PIECE_RE.findall(text):
            ch0 = piece[0]
            cp = ord(ch0)
            if ch0 == "\n":
                total += 1
            elif cp > 0xFFFF:
                # Non-BMP characters (most Emoji) encode as 4 UTF-8 bytes (~2 BPE tokens).
                total += 2
            elif (
                0x3400 <= cp <= 0x4DBF
                or 0x4E00 <= cp <= 0x9FFF
                or 0xF900 <= cp <= 0xFAFF
                or 0x3040 <= cp <= 0x30FF
                or 0xAC00 <= cp <= 0xD7AF
            ):
                # CJK ideographs / Kana / Hangul typically expand to ~1.5 BPE tokens/char.
                total += math.ceil(len(piece) * 1.5)
            elif ch0.isdigit():
                total += max(1, math.ceil(len(piece) / 3.0))
            elif ch0.isascii() and ch0.isalpha():
                n = len(piece)
                total += 1 if n <= 6 else max(1, math.ceil(n / 4.0))
            else:
                total += 1
        return max(1, total)


class CallableTokenizer:
    """Ergonomic wrapper turning any ``(str) -> int`` callable into a ``Tokenizer``."""

    def __init__(
        self,
        fn: Callable[[str], int],
        *,
        name: str = "custom",
        mode: TokenizerMode = "exact",
    ) -> None:
        self._fn = fn
        self.name = name
        self.mode: TokenizerMode = mode
        self.is_exact: bool = mode == "exact"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(0, int(self._fn(text)))


class TiktokenTokenizer:
    """Optional exact BPE tokenizer backed by ``tiktoken`` (``pip install 'episodag[tiktoken]'``).

    Core ``episodag`` remains 100% pure Python stdlib; ``tiktoken`` is imported lazily
    only when this adapter is instantiated.
    """

    mode: TokenizerMode = "exact"
    is_exact: bool = True

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        *,
        model: str | None = None,
    ) -> None:
        try:
            import tiktoken  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "TiktokenTokenizer requires optional dependency 'tiktoken'. "
                "Install it with: pip install 'episodag[tiktoken]'"
            ) from exc

        if model is not None:
            self._encoding = tiktoken.encoding_for_model(model)
            self.name = f"tiktoken:{model}"
        else:
            self._encoding = tiktoken.get_encoding(encoding_name)
            self.name = f"tiktoken:{encoding_name}"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))


def resolve_tokenizer_info(tokenizer: Tokenizer) -> tuple[str, TokenizerMode]:
    """Return ``(tokenizer_name, tokenizer_mode)`` for any pluggable ``Tokenizer``."""
    name = str(getattr(tokenizer, "name", type(tokenizer).__name__))
    raw_mode = getattr(tokenizer, "mode", None)
    if raw_mode in ("exact", "estimated"):
        return (name, raw_mode)
    is_exact = getattr(tokenizer, "is_exact", None)
    if isinstance(is_exact, bool):
        return (name, "exact" if is_exact else "estimated")
    if isinstance(tokenizer, DefaultTokenizer):
        return (name, "estimated")
    # Custom user-supplied tokenizers default to "exact" unless tagged otherwise.
    return (name, "exact")
