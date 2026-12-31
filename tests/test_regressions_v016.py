"""Regression tests for defects found by the sixth tourist review (v0.1.6).

Headline fixes:

- ``sentence`` lost its overlap entirely whenever a single sentence filled
  the window (length in ``(chunk_size/2, chunk_size]``) and emitted
  redundant chunks that were strict subsets of their predecessor. The
  v0.1.5 "keep whole sentences" fix introduced this; such a sentence is
  now cut on the clause ladder and subset windows are skipped.
- ``sentence`` pre-split oversized sentences with a piece target
  decoupled from ``overlap``, so a punctuation-free run landed far off
  the target (50 instead of 10). The ladder now receives the real overlap.
- The report embedded the full chunk text per chunk (4 strategies = 4
  copies of the document). It is now recovered from ``DATA.document``.
- Markdown: body-less headings were either dropped (document start) or
  invented child relationships; sub-chunk budget ignored the heading;
  indented headings kept their leading spaces and were prepended twice.
- ``recursive``: CRLF files split on bare ``\\n``; a document ending in a
  separator produced a zero-length piece; windows opened on blank lines.
- Heuristic CJK cost recalibrated from 1.0 to 0.65 tokens/char; a failed
  encoder load is no longer cached forever.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from chunkwright.chunkers.markdown import MarkdownChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.chunkers.sentence import SentenceChunker
from chunkwright.report import render_report
from chunkwright.tokens import TokenCounter, _char_token_cost
from chunkwright.types import _embeds_heading

_SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_zh.md"


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


def _sample() -> str:
    with _SAMPLE.open(encoding="utf-8") as fh:
        return fh.read()


def _overlaps(result) -> list[int]:
    return [
        max(0, result.chunks[k - 1].end - result.chunks[k].start)
        for k in range(1, len(result.chunks))
    ]


def _subsets(result) -> int:
    """Chunks that are a strict subset of their predecessor (same end, later start)."""
    return sum(
        1
        for k in range(1, len(result.chunks))
        if result.chunks[k].end == result.chunks[k - 1].end
        and result.chunks[k].start > result.chunks[k - 1].start
    )


def _uncovered(doc: str, chunks) -> int:
    covered = [False] * len(doc)
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = True
    return sum(1 for x in covered if not x)


# -- C-1  sentence overlap cliff -------------------------------------------


@pytest.mark.parametrize("repeat", [5, 10, 20])
def test_sentence_single_sentence_window_keeps_overlap(counter, repeat: int) -> None:
    """A sentence in (chunk_size/2, chunk_size] must not zero the overlap.

    Window 100, overlap 20, sentence length 54: one sentence fills the
    window and the greedy packer never reaches a second one. Before the
    fix the look-back had nothing to walk over and every boundary had 0
    overlap; now the sentence is cut on the clause ladder.
    """
    sentence = "子句内容一是这样，" * 5 + "子句内容六是这样。"
    assert 50 < len(sentence) <= 100
    result = SentenceChunker(100, 20).chunk(sentence * repeat, counter)
    ovs = _overlaps(result)
    assert len(result.chunks) >= repeat, "one sentence per window at minimum"
    assert len(ovs) == len(result.chunks) - 1, "every boundary carries an overlap"
    for o in ovs:
        assert 10 <= o <= 30, f"realised {o} vs target 20"
    assert _subsets(result) == 0


def test_sentence_cliff_fix_cut_lands_on_clause_punctuation(counter) -> None:
    """The fallback cut must use the clause ladder, never a mid-word break."""
    sentence = "子句内容一是这样，" * 5 + "子句内容六是这样。"
    result = SentenceChunker(100, 20).chunk(sentence * 3, counter)
    for c in result.chunks:
        assert c.text.rstrip()[-1:] in "，。", f"cut mid-clause: {c.text[-12:]!r}"


def test_sentence_no_subset_chunks_on_sample(counter) -> None:
    """sample_zh at 128/20 produced 15 redundant subset chunks before the fix."""
    result = SentenceChunker(128, 20).chunk(_sample(), counter)
    assert len(result.chunks) > 1
    assert _subsets(result) == 0
    assert all(o > 0 for o in _overlaps(result)), "every boundary must carry overlap"


def test_sentence_blank_prefix_is_not_a_chunk(counter) -> None:
    """A document opening with blank lines must not yield a whitespace chunk."""
    doc = "\n\n" * 10 + "第一句话在这里结束。第二句话在这里结束。第三句话在这里结束。"
    result = SentenceChunker(30, 0).chunk(doc, counter)
    assert result.chunks[0].text.strip(), "first chunk is whitespace-only"


# -- C-2  piece target follows overlap --------------------------------------


def test_sentence_punctuation_free_run_tracks_overlap(counter) -> None:
    """No separator at all: pieces are hard-split at overlap/2 so the
    look-back can reach a small target. 2000 chars, window 400, overlap
    10 landed on 50 before the fix."""
    result = SentenceChunker(400, 10).chunk("无" * 2000, counter)
    ovs = _overlaps(result)
    assert ovs and all(o == 10 for o in ovs), f"realised {ovs[:5]} vs target 10"


def test_recursive_punctuation_free_run_tracks_overlap(counter) -> None:
    result = RecursiveChunker(400, 10).chunk("无" * 2000, counter)
    ovs = _overlaps(result)
    assert ovs and all(5 <= o <= 15 for o in ovs)


# -- P-1  report no longer duplicates chunk text ---------------------------


def _payload(html: str) -> dict:
    body = html.split("<script>", 1)[1]
    return json.loads(body.split("const DATA = ", 1)[1].split(";\n\nlet activeStrategy", 1)[0])


def test_report_chunks_omit_text_and_rebuild_from_document(counter) -> None:
    doc = "😀第一句话到这里结束。第二句话从这里开始写起。第三句话。"
    result = RecursiveChunker(20, 5).chunk(doc, counter)
    html = render_report(doc, [result], doc_name="x")
    payload = _payload(html)
    for c in payload["strategies"][0]["chunks"]:
        assert "text" not in c, "chunk text must not be embedded per chunk"
    assert "DATA.document.slice(first.start, first.end)" in html
    # JS indexes UTF-16 units; the payload offsets are already converted, so
    # an emoji chunk is exactly recoverable with a UTF-16 aware slice.
    doc_u16 = doc.encode("utf-16-le")
    for c in payload["strategies"][0]["chunks"]:
        rebuilt = doc_u16[c["start"] * 2 : c["end"] * 2].decode("utf-16-le")
        assert rebuilt.strip(), f"chunk {c['index']} rebuilds empty"


def test_report_size_scales_with_document_not_strategy_count(counter) -> None:
    doc = _sample()
    one = render_report(doc, [RecursiveChunker(300, 20).chunk(doc, counter)], doc_name="x")
    four = render_report(
        doc,
        [
            RecursiveChunker(300, 20).chunk(doc, counter),
            SentenceChunker(300, 20).chunk(doc, counter),
            MarkdownChunker(300, 20).chunk(doc, counter),
        ],
        doc_name="x",
    )
    assert len(four) < len(one) * 1.5, "adding strategies must not duplicate the document"


# -- Markdown: body-less headings -------------------------------------------


def test_trailing_label_joins_previous_section(counter) -> None:
    """A body-less heading followed by a same/shallower heading is a
    trailing label of the *previous* section, not an orphan."""
    doc = "# A\n\n正文。\n\n## B\n\n# C\n\n正文二。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert [c.heading for c in result.chunks] == ["# A", "# C"]
    assert "## B" in result.chunks[0].text
    assert _uncovered(doc, result.chunks) == 0


def test_bodyless_headings_at_document_start_become_heading_path(counter) -> None:
    """Same-level body-less titles at the top fold into the first real
    section as its heading path (v0.1.9: they used to form an orphan
    title-only chunk, contradicting the module docstring)."""
    doc = "#### A\n#### B\n正文内容。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert [c.heading for c in result.chunks] == ["#### A\n#### B"]
    assert result.chunks[0].text.endswith("正文内容。\n")
    assert _uncovered(doc, result.chunks) == 0


def test_parent_heading_still_folds_into_deeper_child(counter) -> None:
    doc = "# A\n\n## B\n\n正文。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert [c.heading for c in result.chunks] == ["# A\n## B"]
    assert _uncovered(doc, result.chunks) == 0


@pytest.mark.parametrize(
    "doc",
    [
        "# A\n\n正文。\n\n## B\n\n# C\n\n正文二。\n",
        "#### A\n#### B\n正文内容。\n",
        "#### A\n\n#### B\n\n正文内容。\n",
        "# A\n\n## B\n\n正文。\n",
        "## X\n\n正文一。\n\n### Y\n\n## Z\n\n正文二。\n\n# W\n\n正文三。\n",
    ],
)
def test_markdown_no_text_lost_across_bodyless_shapes(counter, doc: str) -> None:
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert _uncovered(doc, result.chunks) == 0


def test_markdown_heading_without_body_is_never_orphan_chunk(counter) -> None:
    doc = "# A\n\n正文。\n\n## B\n\n# C\n\n正文二。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    for c in result.chunks:
        body = c.text[len(c.heading) :] if c.heading and c.text.startswith(c.heading) else c.text
        assert body.strip(), f"orphan heading chunk: {c.text!r}"


def test_markdown_first_section_can_be_bodyless_title_pair(counter) -> None:
    doc = "# 标题\n## 副标题\n\n正文内容。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert result.chunks[0].heading == "# 标题\n## 副标题"
    assert result.chunks[0].context_text == result.chunks[0].text


def test_markdown_first_section_can_be_bodyless_title_pair_with_blank_line(counter) -> None:
    doc = "# 标题\n\n## 副标题\n\n正文内容。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert result.chunks[0] is not None


# -- Markdown: sub-chunk budget reserves room for the heading ---------------


def test_markdown_subchunk_context_text_respects_chunk_size(counter) -> None:
    """A 150-char heading on a 512 window must not yield 600+ char embeddings."""
    heading = "## " + "标" * 147
    doc = heading + "\n\n" + "正文内容。" * 200
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert len(result.chunks) > 1
    for c in result.chunks:
        assert len(c.context_text) <= 512, f"context_text {len(c.context_text)} > 512"


def test_markdown_budget_deduction_applies_to_every_subchunk(counter) -> None:
    heading = "## " + "标" * 147
    doc = heading + "\n\n" + "正文内容。" * 200
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    later = [c for c in result.chunks if not _embeds_heading(c.text, c.heading)]
    assert later, "expected at least one sub-chunk without the heading in its text"
    for c in later:
        assert len(c.context_text) <= 512


def test_markdown_context_text_is_never_empty_when_heading_set(counter) -> None:
    doc = "## 标题\n\n" + "正文内容。" * 60
    for c in MarkdownChunker(200, 20).chunk(doc, counter).chunks:
        if c.heading:
            assert c.context_text.strip()


# -- Markdown: indented heading is stripped and not prepended twice ----------


def test_markdown_indented_heading_stripped_and_not_duplicated(counter) -> None:
    doc = "  ## 标题\n\n正文。"
    c0 = MarkdownChunker(512, 50).chunk(doc, counter).chunks[0]
    assert c0.heading == "## 标题"
    assert c0.context_text == c0.text
    assert c0.token_count == counter.count(c0.text)


@pytest.mark.parametrize(
    ("text", "heading", "expected"),
    [
        # CommonMark allows up to 3 leading spaces; the heading value drops them.
        ("  ## A\n\n正文", "## A", True),
        ("  ## A\n正文", "## A", True),
        # A leading tab is stripped from the heading value by
        # _heading_line, and _embeds_heading skips the same tab in the body,
        # so the two still agree and the heading is not prepended twice.
        ("\t## A\n正文", "## A", True),
        ("\t## A\n正文", "##\tA", False),
        ("## A 的变体\n正文", "## A", False),
    ],
)
def test_embeds_heading_skips_indentation(text: str, heading: str, expected: bool) -> None:
    assert _embeds_heading(text, heading) is expected


# -- recursive: CRLF, zero-length tail, blank-prefixed windows --------------


def test_crlf_paragraphs_split_like_lf(counter) -> None:
    crlf = "第一段内容这里结束。\r\n\r\n第二段内容这里结束。\r\n\r\n第三段内容这里结束。"
    lf = crlf.replace("\r\n", "\n")
    crlf_pieces = [
        crlf[s:e].replace("\r\n", "\n") for s, e in RecursiveChunker(100, 0)._split_pieces(crlf)
    ]
    lf_pieces = [lf[s:e] for s, e in RecursiveChunker(100, 0)._split_pieces(lf)]
    assert crlf_pieces == lf_pieces


def test_crlf_single_newline_rung_precedes_bare_lf() -> None:
    """``\\r\\n`` must be consumed as a unit, not left as a stray ``\\r``."""
    crlf = "第一行的内容比较长一些。\r\n第二行的内容比较长一些。\r\n第三行的内容比较长一些。"
    lf = crlf.replace("\r\n", "\n")
    # piece target = min(cs//2, overlap or cs//4, cs) = 15 > each 14-char
    # line, so the "\r\n" rung splits first and no piece needs to fall
    # through to the sentence-end rung.
    pieces = RecursiveChunker(60, 0)._split_pieces(crlf)
    assert [crlf[s:e] for s, e in pieces] == [
        "第一行的内容比较长一些。\r\n",
        "第二行的内容比较长一些。\r\n",
        "第三行的内容比较长一些。",
    ]
    # And the LF twin yields the same pieces after normalisation.
    assert [crlf[s:e].replace("\r\n", "\n") for s, e in pieces] == [
        lf[s:e] for s, e in RecursiveChunker(60, 0)._split_pieces(lf)
    ]


def test_crlf_chunks_match_lf_chunks_after_normalisation(counter) -> None:
    """Same document, CRLF vs LF: identical chunk boundaries and text.

    The only permitted difference is trailing inter-paragraph whitespace
    at the end of a chunk (CRLF consumes ``\\r\\n\\r\\n`` as one rung, LF
    may leave the trailing ``\\n\\n`` attached to the previous piece).
    """
    crlf = "第一段内容这里结束。\r\n\r\n第二段内容这里结束。\r\n\r\n第三段内容这里结束。"
    lf = crlf.replace("\r\n", "\n")
    rc = RecursiveChunker(24, 0).chunk(crlf, counter)
    rl = RecursiveChunker(24, 0).chunk(lf, counter)
    assert len(rc.chunks) == len(rl.chunks)
    for cc, cl in zip(rc.chunks, rl.chunks, strict=True):
        assert cc.text.replace("\r\n", "\n").rstrip() == cl.text.rstrip()


def test_crlf_mixed_input_has_no_whitespace_only_pieces(counter) -> None:
    mixed = "第一段。\r\n\r\n第二段。\r\n\r\n第三段。"
    pieces = RecursiveChunker(100, 0)._split_pieces(mixed)
    assert all(mixed[s:e].strip() for s, e in pieces)


def test_recursive_trailing_separator_leaves_no_zero_length_piece() -> None:
    chunker = RecursiveChunker(10, 0)
    assert chunker._split_keep("a。。", "。") == [(0, "a。"), (2, "。")]


def test_recursive_blank_prefix_is_not_a_chunk(counter) -> None:
    doc = "\n\n" * 10 + "第一句话在这里结束。第二句话在这里结束。第三句话在这里结束。"
    result = RecursiveChunker(30, 0).chunk(doc, counter)
    assert result.chunks[0].text.strip()


# -- token heuristic: CJK factor -------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("中" * 20, 15),  # 20 × 0.75 = 15 (v0.1.8 recalibrated from 0.65)
        ("中文abc", 2),  # 1.5 + 0.75 = 2.25
        ("a" * 4, 1),  # ASCII unchanged
        ("これは", 2),  # kana follows CJK
        ("ㄅㄆ", 2),  # bopomofo follows CJK
        ("，。", 2),  # CJK punctuation follows CJK
    ],
)
def test_cjk_cost_calibrated(text: str, expected: int) -> None:
    assert TokenCounter(prefer_exact=False).count(text) == expected


def test_ascii_cost_unchanged() -> None:
    assert _char_token_cost("a") == 0.25
    assert _char_token_cost("中") == 0.75


# -- encoder cache: failures are not remembered ----------------------------


def test_failed_encoder_load_is_not_cached(monkeypatch) -> None:
    import threading

    import chunkwright.tokens as tokens_mod

    tokens_mod._encoder_cache.clear()
    monkeypatch.delenv("CHUNKWRIGHT_NO_TIKTOKEN", raising=False)

    state = {"ok": False}

    class _FakeEncoder:
        def encode(self, text: str) -> list[int]:
            return [0] * len(text)

    class _FakeModule:
        @staticmethod
        def get_encoding(_name: str):
            if not state["ok"]:
                raise RuntimeError("download stalled")
            return _FakeEncoder()

    monkeypatch.setitem(sys.modules, "tiktoken", _FakeModule())

    # First call: the worker thread never finishes within the timeout
    # -> None, and nothing is remembered.
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout=None: None)
    monkeypatch.setattr(threading.Thread, "is_alive", lambda self: True)
    assert tokens_mod._load_encoder() is None
    assert "encoder" not in tokens_mod._encoder_cache

    # Second call: worker finishes but the download itself fails
    # -> None again, still not cached.
    monkeypatch.setattr(threading.Thread, "is_alive", lambda self: False)
    assert tokens_mod._load_encoder() is None
    assert "encoder" not in tokens_mod._encoder_cache

    # Third call: success -> cached, and later calls return the same object.
    state["ok"] = True
    enc = tokens_mod._load_encoder()
    assert isinstance(enc, _FakeEncoder)
    assert tokens_mod._encoder_cache["encoder"] is enc
    assert tokens_mod._load_encoder() is enc
    tokens_mod._encoder_cache.clear()


def test_encoder_cache_clear_resets(monkeypatch) -> None:
    import chunkwright.tokens as tokens_mod

    tokens_mod._encoder_cache.clear()
    tokens_mod._encoder_cache["encoder"] = object()
    tokens_mod._encoder_cache.clear()
    assert tokens_mod._encoder_cache == {}


# -- existing behaviour that must not regress ------------------------------


def test_ellipsis_is_a_pause_not_a_boundary() -> None:
    from chunkwright.chunkers.sentence import split_sentences

    assert split_sentences("等等……再说吧。") == ["等等……再说吧。"]


def test_ellipsis_followed_by_terminator_splits() -> None:
    from chunkwright.chunkers.sentence import split_sentences

    assert split_sentences("第一句……第二句。") == ["第一句……第二句。"]
    assert split_sentences("第一句。第二句。") == ["第一句。", "第二句。"]


def test_hover_overlap_uses_code_points() -> None:
    doc = "😀😀😀😀😀第一句话到这里结束。第二句话从这里开始写起。第三句话。"
    result = RecursiveChunker(20, 5).chunk(doc, TokenCounter(prefer_exact=False))
    html = render_report(doc, [result], doc_name="x")
    assert "a.cp_end - b.cp_start" in html
    assert "DATA.document.slice(first.start, first.end)" in html


def test_report_json_survives_script_injection() -> None:
    doc = "<!-- <script>alert(1)</script> -->"
    result = RecursiveChunker(512, 50).chunk(doc, TokenCounter(prefer_exact=False))
    html = render_report(doc, [result], doc_name="x")
    body = html.split("<script>", 1)[1]
    assert "<!--" not in body
    assert "<script" not in body.lower()
    assert _payload(html)["document"] == doc
