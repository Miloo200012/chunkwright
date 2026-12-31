"""CJK-aware token counting.

Why this module exists
----------------------
English-centric token counters miscount Chinese text badly. The common
"1 token ~ 4 characters" heuristic undercounts Chinese by 2-3x: one CJK
character is typically 1-2 tokens under modern BPE tokenizers
(cl100k / o200k), and full-width punctuation adds more.

ChunkWright ships a dependency-free heuristic by default and uses
`tiktoken` for exact counts when installed. The heuristic deliberately
leans conservative so chunk size limits hold even on tokens it cannot see.
"""

from __future__ import annotations

import functools


def _char_token_cost(ch: str) -> float:
    """Estimated token cost of a single character.

    Calibrated roughly against cl100k/o200k behavior:
    - CJK ideographs (incl. Ext-A/B), kana, bopomofo, CJK punctuation: ~1.0
    - Full-width ASCII / digits: ~1.0
    - Astral characters (emoji, CJK Ext-B..): ~2.0 (rare tokens split heavily)
    - Whitespace: usually merged into an adjacent token, near-free
    - ASCII: ~0.25 (4 chars ~ 1 token)

    This is an approximation. For billing-grade accuracy install tiktoken.
    """
    code = ord(ch)
    # CJK Unified Ideographs + Extension A
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return 1.0
    # CJK symbols and punctuation (。、《》【】), bopomofo, Hiragana and
    # Katakana — one contiguous block (the kana range 0x3040–0x30FF sits
    # entirely inside it, so no separate branch is needed).
    if 0x3000 <= code <= 0x312F:
        return 1.0
    # Full-width forms (ＡＢＣ１２３，！)
    if 0xFF00 <= code <= 0xFFEF:
        return 1.0
    # Hangul syllables
    if 0xAC00 <= code <= 0xD7AF:
        return 1.0
    # Astral plane (U+10000+): emoji, CJK Ext-B and beyond. Encoded as a
    # UTF-16 surrogate pair and split into many tokens by BPE tokenizers.
    if code > 0xFFFF:
        return 2.0
    # Whitespace: near-free, usually absorbed into an adjacent token
    if ch.isspace():
        return 0.1
    # ASCII letters / digits / punctuation
    return 0.25


@functools.lru_cache(maxsize=1)
def _load_encoder():  # noqa: ANN202 - optional dependency, type varies
    """Load tiktoken encoder lazily with a hard timeout.

    tiktoken downloads encoding files on first use, which can hang for a
    long time on restricted networks. Run the load in a daemon thread and
    give up after ``_LOAD_TIMEOUT`` seconds, falling back to the
    heuristic. Set CHUNKWRIGHT_NO_TIKTOKEN=1 to skip exact counting.
    """
    import os
    import threading

    if os.environ.get("CHUNKWRIGHT_NO_TIKTOKEN"):
        return None
    try:
        import tiktoken
    except ImportError:
        return None

    result: dict = {}

    def _load() -> None:
        try:
            result["encoder"] = tiktoken.get_encoding("o200k_base")
        except Exception:  # pragma: no cover - network/model-file issues
            try:
                result["encoder"] = tiktoken.get_encoding("cl100k_base")
            except Exception:
                result["encoder"] = None

    worker = threading.Thread(target=_load, daemon=True)
    worker.start()
    worker.join(timeout=5.0)
    if worker.is_alive():
        # Download still running: do not block the CLI, use heuristic.
        return None
    return result.get("encoder")


class TokenCounter:
    """CJK-aware token counter.

    Uses exact counting via tiktoken when available, falls back to a
    dependency-free heuristic. Never raises on odd input.
    """

    def __init__(self, prefer_exact: bool = True) -> None:
        self._encoder = _load_encoder() if prefer_exact else None
        self.method = "tiktoken" if self._encoder is not None else "heuristic"

    def count(self, text: str) -> int:
        """Return the token count of ``text``."""
        if not text:
            return 0
        if self._encoder is not None:
            try:
                return len(self._encoder.encode(text))
            except Exception:  # pragma: no cover - encoder failure
                pass
        return self._heuristic(text)

    @staticmethod
    def _heuristic(text: str) -> int:
        # A non-empty string is never 0 tokens: rounding "abc" (0.75)
        # down to 0 would make the token column meaningless for tiny chunks.
        return max(1, round(sum(_char_token_cost(c) for c in text)))
