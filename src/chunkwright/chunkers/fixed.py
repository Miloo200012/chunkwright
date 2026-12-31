"""Fixed-length chunking with optional overlap.

The simplest baseline: cut every ``chunk_size`` characters, stepping back
``overlap`` characters between consecutive chunks. No linguistic
awareness at all — useful as a control group when comparing strategies.
"""

from __future__ import annotations

from chunkwright.chunkers.base import BaseChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk


class FixedChunker(BaseChunker):
    name = "fixed"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        chunks: list[Chunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end]
            if piece.strip():
                chunks.append(build_chunk(idx, piece, start, self.name, counter))
                idx += 1
            if end >= len(text):
                break
            start = end - self.overlap
        return self._make_result(chunks, counter)


class SlidingWindowChunker(FixedChunker):
    """Alias of :class:`FixedChunker` with the classic name."""

    name = "sliding"
