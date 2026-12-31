"""Chunking strategies for ChunkWright.

Every strategy implements :class:`BaseChunker`, taking source text and
returning positioned chunks. Strategies must never mutate input text and
must produce chunks whose ``(start, end)`` spans cover the intended
regions without exceeding the document length.
"""

from chunkwright.chunkers.base import BaseChunker
from chunkwright.chunkers.factory import (
    describe_strategies,
    get_chunker,
    list_strategies,
)

__all__ = ["BaseChunker", "describe_strategies", "get_chunker", "list_strategies"]
