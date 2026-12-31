"""Abstract base class for chunking strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult


class BaseChunker(ABC):
    """Common interface for all chunking strategies."""

    name: str = "base"

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        # bool is a subclass of int: reject it explicitly so True/False
        # are not silently accepted as 1/0.
        for name, value in (("chunk_size", chunk_size), ("overlap", overlap)):
            if isinstance(value, bool) or not isinstance(value, int):
                msg = f"{name} must be an int, got {type(value).__name__}({value!r})"
                raise TypeError(msg)
        if chunk_size <= 0:
            msg = f"chunk_size must be positive, got {chunk_size}"
            raise ValueError(msg)
        if overlap < 0 or overlap >= chunk_size:
            msg = f"overlap must be in [0, chunk_size), got {overlap}"
            raise ValueError(msg)
        self.chunk_size = chunk_size
        self.overlap = overlap

    @abstractmethod
    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        """Split ``text`` into positioned chunks."""
        raise NotImplementedError

    def _make_result(self, chunks: list[Chunk], counter: TokenCounter) -> StrategyResult:
        return StrategyResult(name=self.name, chunks=chunks, token_method=counter.method)
