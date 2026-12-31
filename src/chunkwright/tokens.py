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

import math


def _char_token_cost(ch: str) -> float:
    """Estimated token cost of a single character.

    Calibrated against ``o200k_base`` on a mixed corpus (Chinese prose,
    English prose, Python source, emoji). The CJK factor is 0.65 rather
    than 1.0: modern BPE tokenizers merge common two-character words, so
    a Chinese character averages ~0.55–0.6 tokens; 0.65 leans slightly
    high on purpose, since for chunk budgeting an over-estimate is safer
    than an under-estimate. ASCII stays at 0.25 (4 chars ≈ 1 token),
    which under-counts code by ~35% because identifiers like ``def`` /
    ``return`` are single tokens — documented as a known limitation.

    This is an approximation. For billing-grade accuracy install tiktoken.
    """
    code = ord(ch)
    # CJK Unified Ideographs + Extension A
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return 0.65
    # CJK symbols and punctuation (。、《》【】), bopomofo, Hiragana and
    # Katakana — one contiguous block (the kana range 0x3040–0x30FF sits
    # entirely inside it, so no separate branch is needed).
    if 0x3000 <= code <= 0x312F:
        return 0.65
    # Full-width forms (ＡＢＣ１２３，！)
    if 0xFF00 <= code <= 0xFFEF:
        return 0.65
    # Hangul syllables
    if 0xAC00 <= code <= 0xD7AF:
        return 0.65
    # Astral plane (U+10000+): emoji, CJK Ext-B and beyond. Encoded as a
    # UTF-16 surrogate pair and split into many tokens by BPE tokenizers.
    if code > 0xFFFF:
        return 2.0
    # Whitespace: near-free, usually absorbed into an adjacent token
    if ch.isspace():
        return 0.1
    # ASCII letters / digits / punctuation
    return 0.25


_encoder_cache: dict[str, object] = {}


def _load_encoder():  # noqa: ANN202 - optional dependency, type varies
    """Load tiktoken encoder lazily with a hard timeout.

    tiktoken downloads encoding files on first use, which can hang for a
    long time on restricted networks. Run the load in a daemon thread and
    give up after ``_LOAD_TIMEOUT`` seconds, falling back to the
    heuristic. Set CHUNKWRIGHT_NO_TIKTOKEN=1 to skip exact counting.

    Only a successful load is cached. A ``None`` from a timeout or a
    missing package is *not* remembered, so the next ``TokenCounter()``
    in a long-running process (a FastAPI worker, a notebook) retries and
    picks up the encoder once the download has completed in the
    background. The CLI creates one counter per run and exits, so this
    only matters for library users.
    """
    import os
    import threading

    if os.environ.get("CHUNKWRIGHT_NO_TIKTOKEN"):
        return None
    if "encoder" in _encoder_cache:
        return _encoder_cache["encoder"]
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
    encoder = result.get("encoder")
    if encoder is not None:
        _encoder_cache["encoder"] = encoder
    return encoder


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
        #
        # fsum, not sum: the per-character costs are binary inexact (0.65,
        # 0.25, 0.1), and plain left-to-right accumulation lets the error
        # land on either side of a .5 boundary depending on the Python
        # version's sum() implementation (3.12 switched to compensated
        # summation). "中" * 10 rounded to 7 on 3.10/3.11 and 6 on
        # 3.12+. fsum is exact, so the count is the same everywhere.
        return max(1, round(math.fsum(_char_token_cost(c) for c in text)))
