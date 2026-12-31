"""Markdown heading-based chunking.

Splits on ATX headings (# .. ######). Each chunk starts at its heading
and contains everything until the next heading of any level — content
never bleeds across heading boundaries. Optionally, a chunk larger than
``chunk_size`` is further split with the recursive strategy so no chunk
grows unbounded.

This is the right default for wikis, READMEs, design docs, and any
document whose author already declared its structure.
"""

from __future__ import annotations

import re

from chunkwright.chunkers.base import BaseChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+\S.*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,}).*$", re.MULTILINE)


def _fenced_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of fenced code blocks.

    Handles ``` and ~~~ fences; the closing fence must use the same
    character and be at least as long as the opening one. Content inside
    a fence is code, not Markdown, so ``#`` lines in it are comments.
    """
    spans: list[tuple[int, int]] = []
    open_match: re.Match | None = None
    for m in _FENCE_RE.finditer(text):
        marker = m.group(1)
        if open_match is None:
            open_match = m
        elif marker[0] == open_match.group(1)[0] and len(marker) >= len(open_match.group(1)):
            spans.append((open_match.start(), m.end()))
            open_match = None
    if open_match is not None:
        # Unterminated fence: treat the rest of the document as code.
        spans.append((open_match.start(), len(text)))
    return spans


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in spans)


class MarkdownChunker(BaseChunker):
    name = "markdown"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        fenced = _fenced_spans(text)
        matches = [m for m in _ATX_HEADING_RE.finditer(text) if not _in_spans(m.start(), fenced)]
        if not matches:
            # No headings: fall back to recursive over the whole text.
            return self._fallback(text, counter)

        sections: list[tuple[int, int]] = []
        # Preamble before the first heading is its own chunk (if non-empty).
        if matches[0].start() > 0:
            sections.append((0, matches[0].start()))

        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append((start, end))

        chunks: list[Chunk] = []
        idx = 0
        for start, end in sections:
            piece = text[start:end]
            if not piece.strip():
                continue
            if len(piece) <= self.chunk_size:
                chunks.append(build_chunk(idx, piece, start, self.name, counter))
                idx += 1
            else:
                # Oversized section: split with recursive, keep offsets.
                sub = RecursiveChunker(self.chunk_size, self.overlap).chunk(piece, counter)
                for c in sub.chunks:
                    chunks.append(
                        build_chunk(
                            idx,
                            c.text,
                            start + c.start,
                            self.name,
                            counter,
                        )
                    )
                    idx += 1
        return self._make_result(chunks, counter)

    def _fallback(self, text: str, counter: TokenCounter) -> StrategyResult:
        sub = RecursiveChunker(self.chunk_size, self.overlap).chunk(text, counter)
        chunks = [
            build_chunk(i, c.text, c.start, self.name, counter) for i, c in enumerate(sub.chunks)
        ]
        return self._make_result(chunks, counter)
