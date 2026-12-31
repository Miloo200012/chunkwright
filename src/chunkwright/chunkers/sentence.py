"""Chinese-aware sentence splitting and sentence-based chunking.

Why not just regex on [。！？]
-------------------------------
Chinese prose mixes scripts and punctuation styles. Naive splitting
breaks on:

- Decimals and versions ("3.5", "v1.2") — a dot inside digits is not a boundary
- Abbreviations ("e.g.", "Node.js") — dot not followed by a real break
- Closing quotes/brackets that trail the terminator (「你好。」) — the
  punctuation sits inside the quotes
- Ellipses (……) — treated as a pause, *not* a boundary, so "等等……再说吧"
  stays one sentence; repeated terminators (！！！) are absorbed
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
# excluding the ASCII dot (scanner handles it). The ellipsis (… / ……)
# is deliberately *not* a terminator: in Chinese prose it is more often
# a pause inside a sentence ("等等……再说吧") than a sentence end, and
# cutting there would break the "whole sentence" promise of this strategy.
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
        # Unit start offsets whose split has already been attempted, so a
        # unit the ladder cannot cut is not retried on every pass.
        split_tried: set[int] = set()

        while i < n:
            # Never start a window on whitespace-only units (see the
            # matching rule in RecursiveChunker.chunk).
            while i < n and i < n - 1 and not text[units[i][0] : units[i][1]].strip():
                i += 1

            # Greedily pack units until chunk_size is reached.
            j = i
            while j + 1 < n and units[j + 1][1] - units[i][0] <= self.chunk_size:
                j += 1

            # A single unit filling the window (j == i) leaves the
            # look-back below with nothing to walk back over: it would
            # emit this sentence and start the next window after it with
            # zero overlap. When that happens and the unit is a sentence
            # we have not yet cut, cut it now on the clause ladder so the
            # next round has pieces small enough to share. (Oversized
            # sentences were already cut in _atomic_units; this catches
            # the (chunk_size/2, chunk_size] band that fits but crowds
            # out everything else.)
            if (
                j == i
                and self.overlap > 0
                and units[i][1] - units[i][0] > self.overlap
                and units[i][0] not in split_tried
            ):
                split_tried.add(units[i][0])
                sub_units = self._split_unit(text, units[i])
                if len(sub_units) > 1:
                    units[i : i + 1] = sub_units
                    n = len(units)
                    continue

            # The look-back can park the next window inside the previous
            # chunk with no way out: the window reaches only as far as the
            # previous end (so it would be a subset and be skipped), and
            # the *next* unit is still a whole sentence too long to fit
            # in what is left of the window. Every further step of the
            # look-back lands in the same spot until it walks past the
            # sentence, and the chunk after that starts with zero overlap.
            # Cutting that blocking sentence lets the window extend past
            # the previous end. Only a window no longer than ``overlap``
            # qualifies: a longer one still has somewhere to go (the
            # look-back will eventually reach a start from which the next
            # sentence fits), and cutting there would only inflate the
            # realised overlap.
            if (
                j + 1 < n
                and self.overlap > 0
                and chunks
                and units[j][1] == chunks[-1].end
                and units[j][1] - units[i][0] <= self.overlap
                and units[j + 1][1] - units[j + 1][0] > self.overlap
                and units[j + 1][0] not in split_tried
            ):
                split_tried.add(units[j + 1][0])
                sub_units = self._split_unit(text, units[j + 1])
                if len(sub_units) > 1:
                    units[j + 1 : j + 2] = sub_units
                    n = len(units)
                    j = i
                    while j + 1 < n and units[j + 1][1] - units[i][0] <= self.chunk_size:
                        j += 1

            start_char, end_char = units[i][0], units[j][1]
            piece = text[start_char:end_char]
            # Skip a window that is a strict subset of the previous chunk
            # (same end, later start): it adds nothing a RAG consumer does
            # not already have, and it is what the look-back produces when
            # a long unit crowds out the window.
            prev = chunks[-1] if chunks else None
            is_subset = prev is not None and end_char == prev.end and start_char > prev.start
            if piece.strip() and not is_subset:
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
                #
                # The next window starts at unit `k`, so the overlap is
                # units[k..j] inclusive — unit j is in both windows. Seed
                # the accumulator with unit j's length, not 0.
                k = j
                covered = units[j][1] - units[j][0]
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

    def _split_unit(self, text: str, unit: tuple[int, int]) -> list[tuple[int, int]]:
        """Cut one sentence unit on the clause ladder into sub-units.

        Used in two places where a whole sentence would otherwise kill
        the overlap: when it alone fills the window, and when it is the
        unit *blocking* a look-back window from reaching past the previous
        chunk. The ladder is the recursive strategy's, so the cut lands on
        clause punctuation (，、；) when present.
        Returns ``[unit]`` unchanged when the ladder cannot split it.
        """
        s, e = unit
        sub = RecursiveChunker(self.chunk_size, self.overlap)
        pieces = sub._split_pieces(text[s:e])
        if len(pieces) <= 1:
            return [unit]
        return [(s + ps, s + pe) for ps, pe in pieces]

    def _atomic_units(self, text: str) -> list[tuple[int, int]]:
        """Return (start, end) spans of sentence-level units.

        A sentence that fits ``chunk_size`` is kept whole — that is the
        granularity this strategy promises, and the outer window packs
        units without ever splitting one. The overlap look-back therefore
        moves in whole sentences and the realised overlap lands on the
        sentence boundary nearest the target; that is the documented
        trade-off of this strategy versus ``recursive``.

        A sentence longer than ``chunk_size`` (a run with no full stop, a
        long enumeration, OCR output) is cut with the recursive separator
        ladder so its pieces fit the window. The ladder prefers clause
        punctuation and spaces, so the cut lands on a linguistic boundary
        whenever one exists and only falls to raw characters when the run
        truly has none. The ladder's *piece* boundaries are used directly
        rather than re-packing them into sub-chunks, which would put
        packing breaks at arbitrary piece joins.
        """
        units: list[tuple[int, int]] = []
        # Pass the real overlap so the ladder's piece target matches it:
        # with overlap=0 the target would fall back to chunk_size // 4 and
        # a punctuation-free run would be cut in 64-char slabs, far too
        # coarse for the look-back to approach a small overlap target.
        sub = RecursiveChunker(self.chunk_size, self.overlap)
        for s, e in _sentence_offsets(text, split_sentences(text)):
            if e - s <= self.chunk_size:
                units.append((s, e))
                continue
            units.extend((s + ps, s + pe) for ps, pe in sub._split_pieces(text[s:e]))
        return units
