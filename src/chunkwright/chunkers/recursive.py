"""Recursive chunking with a CJK-aware separator ladder.

The general-purpose default. Separators are tried in priority order; a
piece only falls through to the next separator when it still exceeds
``chunk_size``.

The ladder is Chinese-first: paragraphs (\\n\\n), line breaks (\\n), CJK
sentence terminators (。！？；), clause markers (，、), ASCII sentence ends
(. ), spaces, and finally raw characters. English-centric ladders treat a
Chinese run as one giant "word" and drop to character splitting
immediately — losing every linguistic boundary.

Overlap is realized at piece granularity: each chunk after the first
starts with the trailing pieces of the previous chunk whose total length
is closest to ``overlap`` (one piece of slack either way).
"""

from __future__ import annotations

from chunkwright.chunkers.base import BaseChunker
from chunkwright.tokens import TokenCounter
from chunkwright.types import Chunk, StrategyResult, build_chunk

# Separator ladder, Chinese-first priority order. NBSP / ideographic space
# are explicit rungs so English pasted from a web page or Word document
# (where regular spaces are often replaced) is still cut at word
# boundaries instead of mid-word. CRLF variants precede their LF forms so
# a Windows-saved file splits at the same paragraph/line boundaries as
# its LF twin instead of dropping one rung to the bare "\n".
_SEPARATORS: list[str] = [
    "\r\n\r\n",  # paragraph (CRLF)
    "\n\n",  # paragraph
    "\r\n",  # hard newline (CRLF)
    "\n",  # hard newline
    "。",  # CJK sentence end
    "．",  # full-width full stop (U+FF0E), used in traditional/Japanese typesetting
    "！",
    "？",
    "；",
    "，",  # clause
    "、",
    ". ",  # ASCII sentence end
    " ",  # word
    "\u00a0",  # NBSP
    "\u3000",  # ideographic space
]


class RecursiveChunker(BaseChunker):
    name = "recursive"

    def chunk(self, text: str, counter: TokenCounter) -> StrategyResult:
        if not text:
            return self._make_result([], counter)

        pieces = self._split_pieces(text)
        chunks: list[Chunk] = []
        idx = 0

        i = 0
        n = len(pieces)
        while i < n:
            # Never start a window on whitespace-only pieces: a chunk
            # that opens with a screenful of blank lines (indentation,
            # table padding) is noise for a RAG consumer and shifts the
            # effective content window. The whitespace stays in the
            # document and renders as a gap in the report.
            while i < n and i < n - 1 and not text[pieces[i][0] : pieces[i][1]].strip():
                i += 1

            # Pack pieces greedily until adding the next would exceed chunk_size.
            j = i
            while j + 1 < n and pieces[j + 1][1] - pieces[i][0] <= self.chunk_size:
                j += 1

            start, end = pieces[i][0], pieces[j][1]
            piece = text[start:end]
            # Skip a window that is a strict subset of the previous chunk
            # (same end, later start): it adds nothing a RAG consumer does
            # not already have, and it is what the look-back produces when
            # a long piece crowds out the window. Same rule as ``sentence``.
            prev = chunks[-1] if chunks else None
            is_subset = prev is not None and end == prev.end and start > prev.start
            if piece.strip() and not is_subset:
                chunks.append(build_chunk(idx, piece, start, self.name, counter))
                idx += 1

            if j >= n - 1:
                break

            # Choose the start of the next window.
            # - overlap == 0: no overlap at all, start at the next piece.
            # - overlap  > 0: start at the trailing piece of the current
            #   window so the two windows share at least `overlap` chars,
            #   but always advance at least one piece to terminate.
            if self.overlap <= 0:
                i = j + 1
            else:
                # Walk back collecting pieces; stop at the piece set whose
                # total is closest to `overlap`. Granularity is one piece,
                # so the attainable value may land below or above the
                # target; the report shows the real overlap.
                #
                # The next window starts at piece `k`, so the overlap is
                # pieces[k..j] *inclusive* — piece j itself is part of both
                # windows. Start the accumulator with piece j's length, not
                # 0, or the chosen overlap under-counts by exactly one
                # piece (e.g. "30" believed, 69 realised).
                k = j
                covered = pieces[j][1] - pieces[j][0]
                best_k = j
                best_diff = abs(covered - self.overlap)
                while k - 1 > i:
                    k -= 1
                    covered += pieces[k][1] - pieces[k][0]
                    diff = abs(covered - self.overlap)
                    if diff < best_diff:
                        best_diff = diff
                        best_k = k
                    if covered >= self.overlap:
                        break
                i = max(best_k, i + 1)

        return self._make_result(chunks, counter)

    def _split_pieces(self, text: str) -> list[tuple[int, int]]:
        """Split the whole document into atomic (start, end) pieces.

        Pieces target a length no larger than ``_piece_target`` so the
        overlap step-back in :meth:`chunk` has fine granularity. A piece
        only exceeds it when no separator can split it further (an
        unsplittable run), in which case it is hard-split by character.
        """
        if len(text) <= self._piece_target():
            return [(0, len(text))]
        return self._recursive_split(text, 0, offset=0)

    def _piece_target(self) -> int:
        """Max length of an atomic piece.

        Kept well below chunk_size so that overlap look-back can approach
        the requested value instead of jumping by whole paragraphs, and so
        that an oversized sentence can actually be broken up.

        The target equals ``overlap`` itself (not a multiple of it): the
        look-back can only land on a whole number of pieces, so with pieces
        up to N chars the best attainable overlap lies in [N/2, 3N/2].
        Setting N = overlap keeps that band centred on the requested value;
        the earlier ``overlap * 2`` put the floor at the target and made
        every realised overlap 1.5–2x too large.

        The target is additionally capped at half of chunk_size (so a
        piece can never crowd out the window) and never exceeds
        chunk_size itself. (An earlier hard floor of 32 made pieces
        *larger* than a small chunk_size, which silently disabled overlap
        and let a single sentence exceed the limit.)
        """
        cap = max(1, self.chunk_size // 2)
        wanted = self.overlap or self.chunk_size // 4
        return max(1, min(cap, wanted, self.chunk_size))

    def _recursive_split(self, text: str, sep_idx: int, offset: int) -> list[tuple[int, int]]:
        target = self._piece_target()
        if len(text) <= target:
            return [(offset, offset + len(text))]

        if sep_idx >= len(_SEPARATORS):
            return self._char_split(text, offset)

        sep = _SEPARATORS[sep_idx]
        parts = self._split_keep(text, sep)
        if len(parts) <= 1:
            return self._recursive_split(text, sep_idx + 1, offset)

        out: list[tuple[int, int]] = []
        for part_start, part_text in parts:
            out.extend(self._recursive_split(part_text, sep_idx + 1, offset + part_start))
        return out

    def _split_keep(self, text: str, sep: str) -> list[tuple[int, str]]:
        """Split on ``sep`` keeping it attached to the preceding piece.

        Returns (offset, piece) pairs that exactly cover the input. A
        trailing empty piece (the text ends with ``sep``) is omitted: it
        covers nothing and would only add a zero-length unit for the
        window packer and the overlap look-back to step over.
        """
        parts: list[tuple[int, str]] = []
        start = 0
        idx = text.find(sep)
        while idx != -1:
            end = idx + len(sep)
            parts.append((start, text[start:end]))
            start = end
            idx = text.find(sep, start)
        if start < len(text):
            parts.append((start, text[start:]))
        return parts

    def _char_split(self, text: str, offset: int) -> list[tuple[int, int]]:
        # Fine-grained hard split so overlap look-back has room to work
        # even on punctuation-free runs (OCR output, transcripts, ...).
        step = max(1, self._piece_target() // 2)
        out: list[tuple[int, int]] = []
        start = 0
        while start < len(text):
            end = min(start + step, len(text))
            out.append((offset + start, offset + end))
            start = end
        return out
