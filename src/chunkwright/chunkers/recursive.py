"""Recursive chunking with a CJK-aware separator ladder.

The general-purpose default. Separators are tried in priority order; a
piece only falls through to the next separator when it still exceeds
``chunk_size``.

The ladder is Chinese-first: paragraphs (\\n\\n), line breaks (\\n), CJK
sentence terminators (。！？；), clause markers (，、), ASCII sentence ends
(. ), spaces, and finally raw characters. English-centric ladders treat a
Chinese run as one giant "word" and drop to character splitting
immediately — losing every linguistic boundary.

Overlap is realized at piece granularity: each chunk after the first
starts with the trailing pieces of the previous chunk (at least
``overlap`` characters' worth when available).
"""

from __future__ import annotations

from chunkwright.chunkers.base import BaseChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk

# Separator ladder, Chinese-first priority order.
_SEPARATORS: list[str] = [
    "\n\n",  # paragraph
    "\n",  # hard newline
    "。",  # CJK sentence end
    "！",
    "？",
    "；",
    "，",  # clause
    "、",
    ". ",  # ASCII sentence end
    " ",  # word
]


class RecursiveChunker(BaseChunker):
    name = "recursive"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        pieces = self._split_pieces(text)
        chunks: list[Chunk] = []
        idx = 0

        i = 0
        n = len(pieces)
        while i < n:
            # Pack pieces greedily until adding the next would exceed chunk_size.
            j = i
            while j + 1 < n and pieces[j + 1][1] - pieces[i][0] <= self.chunk_size:
                j += 1

            start, end = pieces[i][0], pieces[j][1]
            piece = text[start:end]
            if piece.strip():
                chunks.append(build_chunk(idx, piece, start, self.name, counter))
                idx += 1

            if j >= n - 1:
                break

            # Choose the start of the next window.
            # - overlap == 0: no overlap at all, start at the next piece.
            # - overlap  > 0: start at the trailing piece of the current
            #   window so the two windows share at least `overlap` chars,
            #   but always advance at least one piece to terminate.
            if self.overlap <= 0:
                i = j + 1
            else:
                k = j
                covered = 0
                while k - 1 > i and covered < self.overlap:
                    k -= 1
                    covered += pieces[k][1] - pieces[k][0]
                i = max(k, i + 1)

        return self._make_result(chunks, counter)

    def _split_pieces(self, text: str) -> list[tuple[int, int]]:
        """Split the whole document into atomic (start, end) pieces.

        Pieces never exceed ``chunk_size`` unless they are unsplittable
        (a single token longer than chunk_size), in which case they are
        hard-split by character.
        """
        if len(text) <= self.chunk_size:
            return [(0, len(text))]
        return self._recursive_split(text, 0, offset=0)

    def _recursive_split(
        self, text: str, sep_idx: int, offset: int
    ) -> list[tuple[int, int]]:
        if len(text) <= self.chunk_size:
            return [(offset, offset + len(text))]

        if sep_idx >= len(_SEPARATORS):
            return self._char_split(text, offset)

        sep = _SEPARATORS[sep_idx]
        parts = self._split_keep(text, sep)
        if len(parts) <= 1:
            return self._recursive_split(text, sep_idx + 1, offset)

        out: list[tuple[int, int]] = []
        for part_start, part_text in parts:
            out.extend(self._recursive_split(part_text, sep_idx + 1, offset + part_start))
        return out

    def _split_keep(self, text: str, sep: str) -> list[tuple[int, str]]:
        """Split on ``sep`` keeping it attached to the preceding piece.

        Returns (offset, piece) pairs that exactly cover the input.
        """
        parts: list[tuple[int, str]] = []
        start = 0
        idx = text.find(sep)
        while idx != -1:
            end = idx + len(sep)
            parts.append((start, text[start:end]))
            start = end
            idx = text.find(sep, start)
        parts.append((start, text[start:]))
        return parts

    def _char_split(self, text: str, offset: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            out.append((offset + start, offset + end))
            start = end
        return out
