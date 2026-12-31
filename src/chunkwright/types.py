"""Core data structures shared across chunking strategies."""

from __future__ import annotations

from dataclasses import dataclass, field

from chunkwright.tokens import TokenCounter


def _embeds_heading(text: str, heading: str) -> bool:
    """True when ``text`` already starts with every line of ``heading``.

    ``heading`` may be a multi-line path (a folded parent plus its child,
    joined with ``"\\n"``), while the source separates the two heading
    lines with a blank line. Compare line by line and skip blank lines in
    ``text``, so ``"# A\\n## B"`` is recognised inside ``"# A\\n\\n## B\\n\\n..."``
    instead of being prepended a second time.
    """
    wanted = [line for line in heading.split("\n") if line.strip()]
    if not wanted:
        return False
    pos = 0
    for line in wanted:
        # Skip line breaks and leading indentation (CommonMark permits up
        # to three spaces before the hashes; the heading value drops them).
        while pos < len(text) and text[pos] in " \t\r\n":
            pos += 1
        if not text.startswith(line, pos):
            return False
        pos += len(line)
        # The heading value is stripped, so the source line may carry
        # trailing spaces / a tab ("# A  \n"). Skip them before the
        # end-of-line check, or the match fails and the heading is
        # prepended a second time (double context_text, inflated tokens).
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        # The heading line must occupy a whole line of text: the next char
        # is a line break or end-of-text, not more of a longer line.
        if pos < len(text) and text[pos] not in "\r\n":
            return False
    return True


@dataclass(frozen=True)
class Chunk:
    """One produced chunk with its position in the source text.

    ``heading`` carries the Markdown heading context the chunk belongs to
    (``None`` for non-heading strategies). When set, ``token_count``
    includes the heading, because that is the text a RAG pipeline would
    actually embed — while ``text``/``start``/``end`` still point at the
    exact source span so the report can highlight it.
    """

    index: int
    text: str
    start: int
    end: int
    token_count: int
    strategy: str
    heading: str | None = None

    @property
    def char_length(self) -> int:
        return self.end - self.start

    @property
    def context_text(self) -> str:
        """The text a downstream consumer should embed: heading + body."""
        if self.heading and not _embeds_heading(self.text, self.heading):
            return f"{self.heading}\n{self.text}"
        return self.text


@dataclass(frozen=True)
class StrategyResult:
    """Result of applying one strategy to one document."""

    name: str
    chunks: list[Chunk] = field(default_factory=list)
    token_method: str = "heuristic"

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def total_tokens(self) -> int:
        return sum(c.token_count for c in self.chunks)

    @property
    def avg_tokens(self) -> float:
        return self.total_tokens / self.chunk_count if self.chunks else 0.0

    @property
    def max_tokens(self) -> int:
        return max((c.token_count for c in self.chunks), default=0)

    @property
    def min_tokens(self) -> int:
        return min((c.token_count for c in self.chunks), default=0)

    @property
    def coverage_chars(self) -> int:
        """Characters covered by at least one chunk."""
        if not self.chunks:
            return 0
        covered = [False] * max(c.end for c in self.chunks)
        for c in self.chunks:
            for i in range(c.start, c.end):
                covered[i] = True
        return sum(covered)

    @property
    def duplicated_chars(self) -> int:
        """Characters appearing in more than one chunk (overlap regions)."""
        return sum(c.char_length for c in self.chunks) - self.coverage_chars


def build_chunk(
    index: int,
    text: str,
    start: int,
    strategy: str,
    counter: TokenCounter,
    heading: str | None = None,
) -> Chunk:
    """Build a Chunk, computing token count via ``counter``.

    When ``heading`` is given and not already part of ``text`` the heading
    is added to the token count, mirroring what a RAG consumer would embed
    (see :attr:`Chunk.context_text`).
    """
    token_text = text
    if heading and not _embeds_heading(text, heading):
        token_text = f"{heading}\n{text}"
    return Chunk(
        index=index,
        text=text,
        start=start,
        end=start + len(text),
        token_count=counter.count(token_text),
        strategy=strategy,
        heading=heading,
    )
