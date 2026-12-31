"""Markdown heading-based chunking.

Splits on ATX headings (# .. ######), including the CommonMark-permitted
0–3 leading spaces. Each chunk starts at its heading and contains
everything until the next heading of any level — content never bleeds
across heading boundaries. Optionally, a chunk larger than
``chunk_size`` is further split with the recursive strategy so no chunk
grows unbounded; every sub-chunk keeps the section heading as context
(``Chunk.heading``), which is what a RAG pipeline wants to embed alongside
the body.

A heading immediately followed by another heading (no body of its own)
is not emitted as an orphan chunk: it is held and prepended to the next
section that has a body, whatever that section's level, so "## 2.
Components" followed by "### 2.1 ..." keeps the parent title attached to
its first child, and a run of same-level titles at the top of a document
becomes the heading path of the first real section. Only when the
document *ends* with body-less headings (nothing follows to adopt them)
do they form a title-only chunk, so the text is never dropped.

A body-less heading that follows a section *and* is followed by a
same-or-shallower heading is a trailing label of that previous section
(e.g. "## See also" right before "# Next chapter"): the previous section
is extended over it instead of inventing a child relationship.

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
    """The heading line itself, stripped of leading indent, CR and trailing spaces.

    CommonMark allows up to three leading spaces before the hashes; they
    are syntax, not content, so the metadata value drops them — otherwise
    ``context_text`` would start with whitespace the source never meant
    as part of the title.
    """
    end = text.find("\n", m.start())
    line = text[m.start() :] if end == -1 else text[m.start() : end]
    return line.strip()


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

        # Build sections. A heading with no body of its own is never
        # emitted as a heading-only chunk; where it goes depends on what
        # follows:
        #
        # - next heading is *deeper*  → it is a parent: fold it into the
        #   next section (heading becomes "parent\nchild").
        # - next heading is *same level or shallower*, or it is the last
        #   heading → it is a trailing label of the *previous* section
        #   (e.g. "## See also" followed by "# Next chapter"): extend the
        #   previous section over it instead of inventing a child
        #   relationship that does not exist. If there is no previous
        #   section it stays pending and becomes part of the next
        #   section's heading path.
        sections: list[tuple[int, int, str]] = []
        i = 0
        n = len(matches)
        pending: list[re.Match] = []  # body-less parent heading matches
        while i < n:
            m = matches[i]
            start = m.start()
            end = matches[i + 1].start() if i + 1 < n else len(text)
            body = text[m.end() : end]
            level = _heading_level(m)

            nxt = matches[i + 1] if i + 1 < n else None
            has_body = bool(body.strip())
            if not has_body and nxt is not None and _heading_level(nxt) > level:
                pending.append(m)
                i += 1
                continue

            if not has_body:
                # Trailing label: belongs to the previous section. Any
                # pending parents queued for it are trailing labels too —
                # their text lies between the previous section's end and
                # this heading, so extending the range covers them.
                if sections:
                    prev_start, _prev_end, prev_heading = sections[-1]
                    sections[-1] = (prev_start, end, prev_heading)
                    pending = []
                else:
                    # Nothing before it to attach to. Keep these headings
                    # pending so they become the heading path of the next
                    # section that has a body, instead of a chunk that is
                    # nothing but a title. Flushed at the end of the loop
                    # if no such section ever comes.
                    pending = [*pending, m]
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

        if pending:
            # The document ends with body-less headings and no section
            # followed to adopt them. Emit them as a section of their own
            # rather than drop the text; this is the one shape that still
            # yields a title-only chunk.
            first = pending[0]
            label = "\n".join(_heading_line(text, pm) for pm in pending)
            sections.append((first.start(), len(text), label))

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

        Sections whose *embeddable* text (heading + body) fits
        ``chunk_size`` are emitted whole. Oversized ones are split with the
        recursive strategy; every sub-chunk keeps ``heading`` as context so
        a RAG consumer never loses the title. The split budget subtracts
        the heading so that ``context_text`` of every sub-chunk — not just
        the body — stays within ``chunk_size``: a 150-char heading on a
        512 window would otherwise yield 660-char embeddings.

        A heading that is itself too long to serve as context (it would
        eat half the window or more) is *not* attached to the sub-chunks.
        It stays in the first sub-chunk's ``text`` — that is where it lives
        in the source — but prepending it to every sibling would push their
        ``context_text`` over ``chunk_size`` and leave no room for body.
        The budget floor of ``chunk_size // 2`` keeps the split granular
        in that case; without it, a 600-char heading on a 512 window drove
        the budget to 1 and the section was cut into single characters.
        """
        piece = text[start:end]
        if not piece.strip():
            return
        idx = len(chunks)
        # A section emitted whole starts with its heading line, so its
        # context_text == text and the full chunk_size is available.
        if len(piece) <= self.chunk_size:
            chunks.append(build_chunk(idx, piece, start, self.name, counter, heading=heading))
            return
        # Oversized: split with a budget that reserves room for the heading
        # (plus the joining newline), because every sub-chunk after the
        # first gets the heading prepended and its context_text must also
        # honour chunk_size. A 150-char heading on a 512 window would
        # otherwise yield 660-char embeddings.
        floor = max(1, self.chunk_size // 2)
        overhead = len(heading) + 1 if heading else 0
        if overhead > self.chunk_size - floor:
            # Heading alone would leave less than the floor for body: drop
            # it from the sub-chunks' context rather than cripple the split.
            heading = None
            overhead = 0
        budget = max(floor, self.chunk_size - overhead)
        sub_overlap = min(self.overlap, budget - 1) if budget > 1 else 0
        sub = RecursiveChunker(budget, sub_overlap).chunk(piece, counter)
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
