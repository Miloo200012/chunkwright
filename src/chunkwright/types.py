"""Core data structures shared across chunking strategies."""

from __future__ import annotations

from dataclasses import dataclass, field

from chunkwright.tokens import TokenCounter


@dataclass(frozen=True)
class Chunk:
    """One produced chunk with its position in the source text."""

    index: int
    text: str
    start: int
    end: int
    token_count: int
    strategy: str

    @property
    def char_length(self) -> int:
        return self.end - self.start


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

    @property
    def coverage_ratio(self) -> float:
        if not self.chunks:
            return 0.0
        doc_len = max(c.end for c in self.chunks)
        return self.coverage_chars / doc_len if doc_len else 0.0


def build_chunk(
    index: int,
    text: str,
    start: int,
    strategy: str,
    counter: TokenCounter,
) -> Chunk:
    """Build a Chunk, computing token count via ``counter``."""
    return Chunk(
        index=index,
        text=text,
        start=start,
        end=start + len(text),
        token_count=counter.count(text),
        strategy=strategy,
    )
