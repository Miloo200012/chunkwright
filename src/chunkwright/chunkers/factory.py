"""Strategy registry and factory."""

from __future__ import annotations

from chunkwright.chunkers.base import BaseChunker
from chunkwright.chunkers.fixed import FixedChunker
from chunkwright.chunkers.markdown import MarkdownChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.chunkers.sentence import SentenceChunker

_STRATEGIES: dict[str, type[BaseChunker]] = {
    "fixed": FixedChunker,
    "recursive": RecursiveChunker,
    "sentence": SentenceChunker,
    "markdown": MarkdownChunker,
}


def list_strategies() -> list[str]:
    """Available strategy names."""
    return list(_STRATEGIES)


def get_chunker(name: str, chunk_size: int = 512, overlap: int = 50) -> BaseChunker:
    """Instantiate a strategy by name."""
    cls = _STRATEGIES.get(name)
    if cls is None:
        msg = f"unknown strategy '{name}'. Available: {', '.join(_STRATEGIES)}"
        raise ValueError(msg)
    return cls(chunk_size=chunk_size, overlap=overlap)


def describe_strategies() -> dict[str, str]:
    """One-line description per strategy, for CLI help and reports."""
    return {
        "fixed": "固定长度切分，无语言感知（基线）",
        "recursive": "中文感知的递归切分：段落→句子→子句→字符",
        "sentence": "按中英文句子边界打包成块",
        "markdown": "按 Markdown 标题层级切分，内容归属其标题",
    }
