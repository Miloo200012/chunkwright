"""Regression tests for defects found by the eighth tourist review (v0.1.9).

Headline fixes (all correctness):

- ``sentence``: the v0.1.6 "overlap cliff" fix only covered the one
  sentence length its test used. When a sentence in (chunk_size/2,
  chunk_size] was cut on the clause ladder, the greedy packer merged the
  pieces back into the whole sentence, every look-back candidate was a
  strict subset of the chunk just emitted, and the window after that
  started with **zero** overlap (14% of random documents at 128/20). A
  look-back window that is stuck (no longer than ``overlap`` and blocked
  by the next whole sentence) now cuts that blocking sentence too.
- Report: ``re.sub(r"<script", ..., IGNORECASE)`` replaced the match with
  a lower-cased literal, so ``<SCRIPT>`` in the source became ``<script>``
  in ``DATA.document`` — and since v0.1.6 every chunk text in the report
  is sliced from ``DATA.document``, all of them were silently rewritten.
  Only the ``<`` is escaped now; the tag round-trips byte-for-byte.
- ``_embeds_heading`` rejected a heading whose source line carried
  trailing whitespace, so ``context_text`` prepended the heading a second
  time and ``token_count`` was inflated.
- Markdown: a chain of body-less headings that ended in a same-or-shallower
  heading, or at the end of the document, still produced title-only
  chunks. They are now held and adopted by the next section that has a
  body (whatever its level); only a document that *ends* with body-less
  headings still yields a title-only chunk, so no text is dropped.
- ``recursive``: emitted strict-subset windows that ``sentence`` already
  skipped (same end, later start). Same skip rule now.
- Heuristic token error figures in README / docstring / CLI were wrong
  for pure Chinese prose (+10–30%, not −5%), code (−45%, not −15%) and
  isolated ideographs (−50%, not −20%). Factor stays 0.75 — tuned for
  Chinese prose with some English terms; the docs now say so.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from chunkwright.chunkers.markdown import MarkdownChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.chunkers.sentence import SentenceChunker
from chunkwright.report import render_report
from chunkwright.tokens import TokenCounter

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
    return sum(1 for i, ch in enumerate(doc) if not covered[i] and not ch.isspace())


def _sentence_of_length(length: int) -> str:
    """A sentence with clause commas, padded to exactly ``length`` chars."""
    s = "子句内容一是这样，" * 5
    return (s + "字" * max(0, length - len(s) - 1) + "。")[:length]


# -- sentence: the cliff is closed for every sentence length ----------------


@pytest.mark.parametrize(
    ("length", "chunk_size"), [(93, 100), (98, 100), (99, 100), (100, 100), (124, 128)]
)
def test_sentence_long_sentence_keeps_overlap(counter, length: int, chunk_size: int) -> None:
    """Sentences in (cs/2, cs] used to produce zero overlap."""
    doc = _sentence_of_length(length) * 3
    result = SentenceChunker(chunk_size, 20).chunk(doc, counter)
    ovs = _overlaps(result)
    assert ovs, "expected more than one chunk"
    for o in ovs:
        assert 10 <= o <= 30, f"L={length}: realised overlap {o} vs target 20"
    assert _subsets(result) == 0
    assert _uncovered(doc, result.chunks) == 0
    assert all(c.char_length <= chunk_size for c in result.chunks)


def test_sentence_random_documents_never_lose_overlap(counter) -> None:
    """300 random documents with sentence lengths in (cs/2, cs]: the
    review measured 104 with zero overlap and 201 below half the target."""
    rng = random.Random(7)
    zero = below = 0
    for _ in range(300):
        doc = "".join("混" * (rng.randint(65, 128) - 1) + "。" for _ in range(rng.randint(3, 8)))
        ovs = _overlaps(SentenceChunker(128, 20).chunk(doc, counter))
        if ovs and min(ovs) == 0:
            zero += 1
        if ovs and min(ovs) < 10:
            below += 1
    assert zero == 0
    assert below == 0


def test_sentence_short_sentences_are_unchanged(counter) -> None:
    """The fix must not touch sentence lengths that already worked."""
    for length, expected in ((54, [18, 18]), (56, [20, 20]), (70, [15, 15])):
        doc = _sentence_of_length(length) * 3
        result = SentenceChunker(100, 20).chunk(doc, counter)
        assert _overlaps(result) == expected, length


def test_sentence_sample_zh_is_unchanged(counter) -> None:
    """Normal documents: identical chunk counts and overlaps as before."""
    doc = _sample()
    for cs, ov, n in ((128, 20, 13), (300, 20, 4), (512, 50, 3)):
        result = SentenceChunker(cs, ov).chunk(doc, counter)
        assert len(result.chunks) == n, (cs, ov)
        assert all(o > 0 for o in _overlaps(result)), (cs, ov)


def test_sentence_punctuation_free_long_run_keeps_overlap(counter) -> None:
    doc = ("字" * 92 + "。") * 3
    result = SentenceChunker(100, 20).chunk(doc, counter)
    for o in _overlaps(result):
        assert 10 <= o <= 30


def test_sentence_overlap_zero_is_untouched(counter) -> None:
    doc = _sentence_of_length(93) * 3
    result = SentenceChunker(100, 0).chunk(doc, counter)
    assert all(o == 0 for o in _overlaps(result))
    assert _uncovered(doc, result.chunks) == 0


# -- report: mixed-case <script> round-trips ---------------------------------


@pytest.mark.parametrize(
    "src",
    [
        "<SCRIPT>x</SCRIPT>",
        "<ScRiPt>b</ScRiPt>",
        "a<scrIPt>c",
        "代码：<SCRIPT>alert(1)</SCRIPT> 结束。",
        "<script>low</script>",
    ],
)
def test_report_document_round_trips_mixed_case_script(counter, src: str) -> None:
    doc = src + "\n\n# 第二节\n\n正文二。\n"
    html = render_report(doc, [RecursiveChunker(300, 20).chunk(doc, counter)], doc_name="x")
    body = html.split("<script>", 1)[1].split("</script>", 1)[0]
    payload = json.loads(body.split("const DATA = ", 1)[1].split(";\n\nlet activeStrategy", 1)[0])
    assert payload["document"] == doc, "document was rewritten by the escape step"
    assert "<script" not in body.lower(), "bare <script inside the script element"


def test_report_escape_keeps_tag_case_in_raw_json(counter) -> None:
    doc = "<SCRIPT>alert(1)</SCRIPT>"
    html = render_report(doc, [RecursiveChunker(300, 20).chunk(doc, counter)], doc_name="x")
    body = html.split("<script>", 1)[1].split("</script>", 1)[0]
    assert "\\u003cSCRIPT>" in body, "the < must be escaped, the tag name kept verbatim"


# -- _embeds_heading: trailing whitespace on the source line ----------------


@pytest.mark.parametrize(
    "doc",
    [
        "# A  \n正文。",
        "# A \n\n正文。",
        "   # A   \n\n正文。",
        "## A\t \n\n正文。",
        "# A\r\n正文。",
    ],
)
def test_trailing_whitespace_heading_is_not_prepended_twice(counter, doc: str) -> None:
    c = MarkdownChunker(512, 50).chunk(doc, counter).chunks[0]
    assert c.heading == doc.lstrip()[: len(c.heading)]
    assert c.context_text == c.text
    assert c.token_count == counter.count(c.text)


def test_embeds_heading_accepts_trailing_whitespace() -> None:
    from chunkwright.types import _embeds_heading

    assert _embeds_heading("# A  \n正文", "# A")
    assert _embeds_heading("# A\t\n正文", "# A")
    assert _embeds_heading("# A  \n\n## B  \n\n正文", "# A\n## B")
    # Still rejects a longer line.
    assert not _embeds_heading("# A 的变体\n正文", "# A")


def test_trailing_whitespace_heading_subchunks_not_doubled(counter) -> None:
    doc = "# 标题  \n\n" + "正文内容。" * 100
    result = MarkdownChunker(100, 10).chunk(doc, counter)
    assert len(result.chunks) > 1
    for c in result.chunks:
        assert c.context_text.count("# 标题") == 1, c.context_text[:40]
        assert len(c.context_text) <= 100


# -- markdown: body-less chains never orphan unless the document ends ------


@pytest.mark.parametrize(
    ("doc", "expected_headings"),
    [
        ("#### A\n#### B\n正文内容。\n", ["#### A\n#### B"]),
        ("# A\n\n## B\n\n### C\n\n# D\n\n正文。\n", ["# A\n## B\n### C\n# D"]),
        ("正文。\n\n## X\n\n### Y\n\n# Z\n\n正文二。\n", [None, "## X\n### Y\n# Z"]),
        ("正文前言。\n\n# A\n\n## B\n\n正文。\n", [None, "# A\n## B"]),
    ],
)
def test_bodyless_chain_is_adopted_by_next_section(
    counter, doc: str, expected_headings: list[str | None]
) -> None:
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert [c.heading for c in result.chunks] == expected_headings
    assert _uncovered(doc, result.chunks) == 0


def test_no_title_only_chunk_when_a_body_follows(counter) -> None:
    docs = [
        "#### A\n#### B\n正文内容。\n",
        "# A\n\n## B\n\n### C\n\n# D\n\n正文。\n",
        "正文。\n\n## X\n\n### Y\n\n# Z\n\n正文二。\n",
        "正文。\n\n## See also\n\n# Next\n\n正文二。\n",
    ]
    for doc in docs:
        for c in MarkdownChunker(512, 50).chunk(doc, counter).chunks:
            body = c.text
            for line in (c.heading or "").split("\n"):
                body = body.replace(line, "", 1)
            assert body.strip(), f"title-only chunk for {doc!r}: {c.text!r}"


def test_bodyless_chain_at_document_end_keeps_text(counter) -> None:
    """Nothing follows to adopt them: a title-only chunk is the only way
    not to drop the text, and the module docstring says so."""
    for doc in ("# A\n\n## B\n", "# 仅标题一\n# 仅标题二\n"):
        result = MarkdownChunker(512, 50).chunk(doc, counter)
        assert len(result.chunks) == 1
        assert _uncovered(doc, result.chunks) == 0


def test_trailing_label_still_joins_previous_section(counter) -> None:
    doc = "# A\n\n正文。\n\n## B\n\n# C\n\n正文二。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert [c.heading for c in result.chunks] == ["# A", "# C"]
    assert "## B" in result.chunks[0].text


def test_trailing_label_with_pending_parents_keeps_text(counter) -> None:
    """A parent chain cut by a same-level body-less heading after a section:
    the text joins the previous section (heading unchanged), nothing lost."""
    doc = "# A\n\n正文一。\n\n## P\n\n### Q\n\n## See\n\n# Z\n\n正文二。\n"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert _uncovered(doc, result.chunks) == 0
    assert "## P" in result.chunks[0].text
    assert result.chunks[-1].heading == "# Z"


def test_v016_shapes_still_cover_everything(counter) -> None:
    docs = [
        "# A\n\n正文。\n\n## B\n\n# C\n\n正文二。\n",
        "#### A\n#### B\n正文内容。\n",
        "#### A\n\n#### B\n\n正文内容。\n",
        "# A\n\n## B\n\n正文。\n",
        "## X\n\n正文一。\n\n### Y\n\n## Z\n\n正文二。\n\n# W\n\n正文三。\n",
    ]
    for doc in docs:
        assert _uncovered(doc, MarkdownChunker(512, 50).chunk(doc, counter).chunks) == 0


# -- recursive: no strict-subset windows ------------------------------------


def test_recursive_skips_strict_subset_windows(counter) -> None:
    doc = "😀" * 5 + "第一句话在这里结束。第二句话从这里开始写起。第三句话。" * 5
    result = RecursiveChunker(20, 10).chunk(doc, counter)
    assert _subsets(result) == 0
    assert _uncovered(doc, result.chunks) == 0


def test_recursive_sample_zh_has_no_subsets(counter) -> None:
    result = RecursiveChunker(100, 50).chunk(_sample(), counter)
    assert _subsets(result) == 0


def test_recursive_overlap_zero_still_exact(counter) -> None:
    doc = "第一句话在这里结束。第二句话从这里开始写起。第三句话。" * 4
    result = RecursiveChunker(30, 0).chunk(doc, counter)
    assert all(o == 0 for o in _overlaps(result))
    assert _uncovered(doc, result.chunks) == 0


def test_recursive_short_sentences_equal_sentence_strategy(counter) -> None:
    """README promise: when sentences are shorter than overlap, recursive
    and sentence produce identical output."""
    doc = "第一句。第二句。第三句。第四句。第五句。第六句。第七句。第八句。"
    for cs, ov in ((20, 10), (30, 15), (12, 6)):
        r = RecursiveChunker(cs, ov).chunk(doc, counter)
        s = SentenceChunker(cs, ov).chunk(doc, counter)
        assert [(c.start, c.end) for c in r.chunks] == [(c.start, c.end) for c in s.chunks], (
            cs,
            ov,
        )


# -- heuristic: documented error envelope -----------------------------------


def test_heuristic_error_on_target_document_type(counter) -> None:
    """Chinese prose with English terms: within -10% of o200k (measured 601)."""
    got = counter.count(_sample())
    assert abs(got - 601) <= 60


def test_heuristic_overcounts_pure_chinese_prose(counter) -> None:
    """Documented limitation: single CJK factor bills punctuation at 0.75
    while o200k charges ~0.5, so pure Chinese comes out 10–30% high.
    This test pins the *direction* so a future recalibration that breaks
    the target-document accuracy is noticed."""
    prose = "人工智能正在改变我们的生活方式。从医疗诊断到自动驾驶，机器学习模型在各个领域展现出惊人的能力。"
    got = counter.count(prose)
    # o200k_base measured 29 on this exact string (verify with tiktoken,
    # do not trust a remembered number); the heuristic is allowed to be
    # high, never low. Measured +21% at 0.75.
    assert got >= 29, "pure Chinese prose must not be under-counted"
    assert got <= 29 * 1.40, f"over-count grew to {(got - 29) / 29 * 100:.0f}%"
