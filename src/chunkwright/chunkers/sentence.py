"""Chinese-aware sentence splitting and sentence-based chunking.

Why not just regex on [。！？]
-------------------------------
Chinese prose mixes scripts and punctuation styles. Naive splitting
breaks on:

- Decimals and versions ("3.5", "v1.2") — a dot inside digits is not a boundary
- Abbreviations ("e.g.", "Node.js") — dot not followed by a real break
- Closing quotes/brackets that trail the terminator (「你好。」) — the
  punctuation sits inside the quotes
- Ellipses (……) and repeated terminators (！！！)
- Newlines, which usually indicate a boundary even without punctuation

This module handles those cases with a small scanner.
"""

from __future__ import annotations

import re

from chunkwright.chunkers.base import BaseChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk

# Sentence-ending punctuation: CJK + ASCII, excluding dots (scanner handles them)
_TERMINATORS = "。！？!?；;"
_CLOSERS = "」』】）)》\u201d\u2019\"'"
# Known abbreviations whose trailing dot is not a sentence boundary.
_ABBREVIATIONS = frozenset(
    {"e.g.", "i.e.", "vs.", "etc.", "mr.", "mrs.", "dr.", "prof.", "inc.", "ltd."}
)
_VERSION_TAIL_RE = re.compile(r"\d\.\d$")


def split_sentences(text: str) -> list[str]:
    """Split Chinese/mixed text into sentences, keeping terminators.

    Returns sentence strings whose concatenation equals the input.
    """
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    i = 0
    n = len(text)

    def emit(end: int) -> None:
        nonlocal start
        if end > start:
            sentences.append(text[start:end])
            start = end

    while i < n:
        ch = text[i]

        # Newlines are hard boundaries
        if ch == "\n":
            emit(i + 1)
            i += 1
            continue

        if ch in _TERMINATORS:
            i += 1
            # Absorb consecutive terminators (！！！, ？！)
            while i < n and text[i] in _TERMINATORS:
                i += 1
            # Absorb trailing closers (。」）)
            while i < n and text[i] in _CLOSERS:
                i += 1
            # A single space right after belongs to the boundary
            if i < n and text[i] == " ":
                i += 1
            emit(i)
            continue

        if ch == ".":
            i += 1
            # A dot is a boundary only when followed by whitespace, and the
            # text before it is not a known abbreviation or a version number.
            if i < n and text[i] in (" ", "\t"):
                tail = text[max(0, i - 8) : i].lower()
                # Extract the trailing word (letters/dots only) to compare
                # against the abbreviation whitelist.
                word_match = re.search(r"[a-z.]+$", tail)
                word = word_match.group(0) if word_match else ""
                if not _VERSION_TAIL_RE.search(tail) and word not in _ABBREVIATIONS:
                    emit(i + 1)
                    i += 1
            continue

        i += 1

    emit(n)
    return sentences


def _sentence_offsets(text: str, sentences: list[str]) -> list[tuple[int, int]]:
    """Compute (start, end) offsets of sentences within the source text."""
    offsets: list[tuple[int, int]] = []
    pos = 0
    for s in sentences:
        offsets.append((pos, pos + len(s)))
        pos += len(s)
    return offsets


class SentenceChunker(BaseChunker):
    """Pack sentences into chunks up to ``chunk_size`` chars, with overlap.

    Overlap is expressed in characters and realized at sentence
    granularity: when a chunk is closed, the next one starts with the
    trailing sentences that account for at least ``overlap`` characters.
    """

    name = "sentence"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        sentences = split_sentences(text)
        if not sentences:
            return self._make_result([], counter)

        offsets = _sentence_offsets(text, sentences)
        chunks: list[Chunk] = []
        idx = 0
        i = 0
        n = len(sentences)

        while i < n:
            # Greedily pack sentences until chunk_size is reached.
            j = i
            length = 0
            while j < n:
                add = offsets[j][1] - offsets[j][0]
                if length + add > self.chunk_size and j > i:
                    break
                length += add
                j += 1

            start_char = offsets[i][0]
            end_char = offsets[j - 1][1]
            piece = text[start_char:end_char]
            if piece.strip():
                if len(piece) <= self.chunk_size:
                    chunks.append(build_chunk(idx, piece, start_char, self.name, counter))
                    idx += 1
                else:
                    # A single sentence longer than chunk_size: fall back to
                    # the clause/char ladder to hard-split it (still labeled
                    # as the sentence strategy).
                    sub = RecursiveChunker(self.chunk_size, self.overlap).chunk(
                        piece, counter
                    )
                    for c in sub.chunks:
                        chunks.append(
                            build_chunk(
                                idx,
                                c.text,
                                start_char + c.start,
                                self.name,
                                counter,
                            )
                        )
                        idx += 1

            if j >= n:
                break

            # Choose the start of the next window.
            # - overlap == 0: no overlap, start at the next sentence.
            # - overlap  > 0: share trailing sentences worth >= overlap chars,
            #   always advancing at least one sentence to terminate.
            if self.overlap <= 0:
                i = j
            else:
                k = j - 1
                covered = 0
                while k - 1 > i and covered < self.overlap:
                    k -= 1
                    covered += offsets[k][1] - offsets[k][0]
                i = max(k, i + 1)

        return self._make_result(chunks, counter)
