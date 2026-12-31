"""Markdown heading-based chunking.

Splits on ATX headings (# .. ######), including the CommonMark-permitted
0–3 leading spaces. Each chunk starts at its heading and contains
everything until the next heading of any level — content never bleeds
across heading boundaries. Optionally, a chunk larger than
``chunk_size`` is further split with the recursive strategy so no chunk
grows unbounded; every sub-chunk keeps the section heading as context
(``Chunk.heading``), which is what a RAG pipeline wants to embed alongside
the body.

A heading immediately followed by a deeper heading (no body of its own)
is not emitted as an orphan chunk: it is prepended to the next section
instead, so "## 2. Components" followed by "### 2.1 ..." keeps the parent
title attached to its first child.

Setext headings (``===`` / ``---`` underlines) are not recognised; use
ATX headings. The ``--strategy recursive`` fallback handles such files.
"""

from __future__ import annotations

import re

from chunkwright.chunkers.base import BaseChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk

# Up to 3 leading spaces are allowed before the hashes (CommonMark).
# `[ \t]+` rather than `\s+`: `\s` also matches a newline, so "#\n标题"
# (a bare hash on one line) would wrongly be taken as a heading.
_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+\S.*$", re.MULTILINE)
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


def _heading_level(m: re.Match) -> int:
    return len(m.group(1))


def _heading_line(text: str, m: re.Match) -> str:
    """The heading line itself, stripped of its line break, CR and trailing spaces."""
    end = text.find("\n", m.start())
    line = text[m.start() :] if end == -1 else text[m.start() : end]
    return line.rstrip()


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

        chunks: list[Chunk] = []

        # Preamble before the first heading: split like any other section
        # when oversized (a long untitled intro must not become one giant
        # chunk). No heading metadata applies here.
        if matches[0].start() > 0:
            self._emit(text, 0, matches[0].start(), None, chunks, counter)

        # Build sections, folding a body-less heading into the next one.
        sections: list[tuple[int, int, str]] = []
        i = 0
        n = len(matches)
        pending: list[re.Match] = []  # body-less parent heading matches
        while i < n:
            m = matches[i]
            start = m.start()
            end = matches[i + 1].start() if i + 1 < n else len(text)
            body_start = m.end()
            body = text[body_start:end]
            level = _heading_level(m)

            # Body-less: the next heading is deeper or equal level and only
            # whitespace separates them. Attach this heading to the next
            # section instead of emitting a heading-only chunk.
            nxt = matches[i + 1] if i + 1 < n else None
            has_body = bool(body.strip())
            if not has_body and nxt is not None and _heading_level(nxt) >= level:
                pending.append(m)
                i += 1
                continue

            full_start = pending[0].start() if pending else start
            # Heading context: every folded parent line plus this heading,
            # each stripped of line breaks / CR so the value is a clean
            # newline-separated path regardless of CRLF vs LF input.
            heading = "\n".join(_heading_line(text, pm) for pm in pending + [m])
            pending = []
            sections.append((full_start, end, heading))
            i += 1

        for start, end, heading in sections:
            self._emit(text, start, end, heading, chunks, counter)
        return self._make_result(chunks, counter)

    def _emit(
        self,
        text: str,
        start: int,
        end: int,
        heading: str | None,
        chunks: list[Chunk],
        counter: TokenCounter,
    ) -> None:
        """Append one section (or its recursive sub-chunks) to ``chunks``.

        Sections that fit ``chunk_size`` are emitted whole. Oversized
        ones are split with the recursive strategy; every sub-chunk keeps
        ``heading`` as context so a RAG consumer never loses the title.
        """
        piece = text[start:end]
        if not piece.strip():
            return
        idx = len(chunks)
        if len(piece) <= self.chunk_size:
            chunks.append(build_chunk(idx, piece, start, self.name, counter, heading=heading))
            return
        sub = RecursiveChunker(self.chunk_size, self.overlap).chunk(piece, counter)
        for c in sub.chunks:
            chunks.append(
                build_chunk(idx, c.text, start + c.start, self.name, counter, heading=heading)
            )
            idx += 1

    def _fallback(self, text: str, counter: TokenCounter) -> StrategyResult:
        sub = RecursiveChunker(self.chunk_size, self.overlap).chunk(text, counter)
        chunks = [
            build_chunk(i, c.text, c.start, self.name, counter) for i, c in enumerate(sub.chunks)
        ]
        return self._make_result(chunks, counter)
