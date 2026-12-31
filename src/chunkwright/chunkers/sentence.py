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

# Sentence-ending punctuation: CJK (incl. full-width ． U+FF0E) + ASCII,
# excluding the ASCII dot (scanner handles it).
_TERMINATORS = "。．！？!?；;"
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
    trailing sentences whose total length is closest to ``overlap``.
    """

    name = "sentence"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        # Atomic units: sentences, with any oversized sentence pre-split
        # into fine-grained pieces via the clause ladder. This gives the
        # overlap look-back room to work (a 400-char sentence would
        # otherwise make "overlap 20" jump by 400).
        units = self._atomic_units(text)
        if not units:
            return self._make_result([], counter)

        chunks: list[Chunk] = []
        idx = 0
        i = 0
        n = len(units)

        while i < n:
            # Greedily pack units until chunk_size is reached.
            j = i
            while j + 1 < n and units[j + 1][1] - units[i][0] <= self.chunk_size:
                j += 1

            start_char, end_char = units[i][0], units[j][1]
            piece = text[start_char:end_char]
            if piece.strip():
                chunks.append(build_chunk(idx, piece, start_char, self.name, counter))
                idx += 1

            if j >= n - 1:
                break

            # Choose the start of the next window.
            # - overlap == 0: no overlap, start at the next unit.
            # - overlap  > 0: share trailing units worth >= overlap chars,
            #   always advancing at least one unit to terminate.
            if self.overlap <= 0:
                i = j + 1
            else:
                # Walk back collecting units; stop at the set closest to
                # `overlap`. Granularity is one unit, so the attainable
                # value may land below or above the target.
                k = j
                covered = 0
                best_k = j
                best_diff = abs(covered - self.overlap)
                while k - 1 > i:
                    k -= 1
                    covered += units[k][1] - units[k][0]
                    diff = abs(covered - self.overlap)
                    if diff < best_diff:
                        best_diff = diff
                        best_k = k
                    if covered >= self.overlap:
                        break
                i = max(best_k, i + 1)

        return self._make_result(chunks, counter)

    def _atomic_units(self, text: str) -> list[tuple[int, int]]:
        """Return (start, end) spans of sentence-level units.

        Sentences longer than the piece target are replaced by their
        recursive sub-pieces so no unit is coarser than the overlap
        granularity needs. The target is clamped to half of chunk_size so
        that an oversized sentence is actually broken up (a target at or
        above chunk_size would let it pass through whole and exceed the
        limit).
        """
        cap = max(1, self.chunk_size // 2)
        target = max(1, min(cap, self.overlap * 2 or self.chunk_size // 4, self.chunk_size))
        units: list[tuple[int, int]] = []
        for s, e in _sentence_offsets(text, split_sentences(text)):
            if e - s <= target:
                units.append((s, e))
            else:
                # overlap=0 for the sub-split: only the piece boundaries are
                # needed here, overlap is applied by the outer window.
                sub = RecursiveChunker(target, 0).chunk(text[s:e], TokenCounter(prefer_exact=False))
                units.extend((s + c.start, s + c.end) for c in sub.chunks)
        return units
