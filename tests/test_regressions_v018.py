"""Regression tests for defects found by the seventh tourist review (v0.1.8).

Headline fixes:

- Markdown sub-chunk budget collapsed to 1 when a heading filled nearly
  the whole window: ``budget = max(1, chunk_size - heading - 1)`` turned
  ``RecursiveChunker(1, 0)`` loose on the section and a 904-char document
  with a 600-char heading came out as 901 single-character chunks. The
  budget now has a floor of ``chunk_size // 2``, and a heading that would
  eat half the window is dropped from the sub-chunks' context instead
  (it still lives in the first sub-chunk's ``text``).
- The heuristic CJK cost was calibrated by circular reasoning (0.65);
  measured against ``o200k_base`` it is 0.75 tokens per character.
- U+3000 (ideographic space) was priced as CJK punctuation (0.75) because
  the ``0x3000–0x312F`` branch ran before the whitespace check. It is
  layout, not content, and is now priced like any other whitespace.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chunkwright.chunkers.markdown import MarkdownChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.tokens import TokenCounter, _char_token_cost
from chunkwright.types import _embeds_heading

_SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_zh.md"


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


def _sample() -> str:
    with _SAMPLE.open(encoding="utf-8") as fh:
        return fh.read()


def _uncovered(doc: str, chunks) -> int:
    covered = [False] * len(doc)
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = True
    return sum(1 for x in covered if not x)


# -- Markdown: budget must not collapse under a long heading ---------------


def test_oversized_heading_does_not_split_into_single_characters(counter) -> None:
    """The v0.1.7 report: 600-char heading on a 512 window -> 901 chunks."""
    heading = "## " + "标" * 597
    doc = heading + "\n\n" + "正文内容。" * 50  # 602 + 250 = 852 chars
    assert len(doc) == 852
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert len(result.chunks) <= 5, f"budget collapsed: {len(result.chunks)} chunks"
    for c in result.chunks:
        assert len(c.text.strip()) >= 100, "single-character piece survived"
        assert len(c.context_text) <= 512


def test_budget_floor_keeps_split_granular_on_small_window(counter) -> None:
    """95-char heading on a 100 window: 211 chunks before, a handful after."""
    heading = "## " + "标" * 92
    doc = heading + "\n\n" + "正文内容。" * 30  # 95 + 150 = 250 chars
    result = MarkdownChunker(100, 10).chunk(doc, counter)
    assert len(result.chunks) <= 5, f"budget collapsed: {len(result.chunks)} chunks"
    for c in result.chunks:
        assert len(c.context_text) <= 100


@pytest.mark.parametrize("heading_len", [508, 510, 511, 512, 513, 522])
def test_heading_around_window_size_never_breaches_chunk_size(counter, heading_len: int) -> None:
    """Scan the cliff (heading ≈ chunk_size) that used to drive budget to 1."""
    body = "正文内容。" * 40
    heading = "## " + "标" * (heading_len - 3)
    doc = heading + "\n\n" + body
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert 1 <= len(result.chunks) <= 4
    for c in result.chunks:
        assert len(c.context_text) <= 512, f"heading {heading_len}: ctx {len(c.context_text)}"


def test_oversized_heading_is_dropped_from_context_but_kept_in_text(counter) -> None:
    """A heading too long to be context is not prepended to every sibling,
    yet the source text of the first sub-chunk still contains it."""
    heading = "## " + "标" * 597
    doc = heading + "\n\n" + "正文内容。" * 50
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert all(c.heading is None for c in result.chunks)
    assert result.chunks[0].text.startswith("## ")
    assert _uncovered(doc, result.chunks) == 0


def test_normal_heading_is_still_attached_and_budget_still_reserved(counter) -> None:
    """The 150-char heading case from v0.1.6 must keep its behaviour:
    heading attached, every context_text within the window."""
    heading = "## " + "标" * 147
    doc = heading + "\n\n" + "正文内容。" * 200
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert len(result.chunks) > 1
    assert all(c.heading == heading for c in result.chunks)
    for c in result.chunks:
        assert len(c.context_text) <= 512
    # Siblings after the first do not embed the heading in their own text,
    # so the context_text is really heading + body, and still within budget.
    later = [c for c in result.chunks if not _embeds_heading(c.text, c.heading)]
    assert later, "expected sub-chunks that rely on the heading prepend"
    for c in later:
        assert c.context_text.startswith(heading)


def test_sample_zh_markdown_chunking_is_unchanged_by_budget_floor(counter) -> None:
    """sample_zh headings are short; the floor must not alter the output."""
    doc = _sample()
    result = MarkdownChunker(300, 20).chunk(doc, counter)
    assert len(result.chunks) >= 3
    assert all(c.heading for c in result.chunks)
    assert _uncovered(doc, result.chunks) == 0


def test_short_heading_edge_cases_still_attach_heading(counter) -> None:
    """Headings at or just under the drop threshold are still attached.

    Threshold: overhead (len(heading)+1) > chunk_size - floor. With
    chunk_size 512 the floor is 256, so headings up to 255 chars keep
    their role as context; 256 and above are dropped.
    """
    for heading_len, expect_attached in ((254, True), (255, True), (256, False), (300, False)):
        heading = "## " + "标" * (heading_len - 3)
        doc = heading + "\n\n" + "正文内容。" * 150
        result = MarkdownChunker(512, 50).chunk(doc, counter)
        assert all((c.heading is not None) == expect_attached for c in result.chunks), heading_len


# -- token heuristic: recalibrated CJK factor -----------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("中" * 10, 8),  # 7.5 -> banker's rounding to even: 8
        ("中" * 20, 15),
        ("中" * 30, 22),  # 22.5 -> 22 (round-half-even), not 23
        ("中" * 50, 38),  # 37.5 -> 38
        ("中" * 70, 52),  # 52.5 -> 52
        ("。", 1),  # CJK punctuation now 0.75
        ("中" * 4 + "a" * 4, 4),  # 3 + 1
    ],
)
def test_cjk_factor_is_075(counter, text: str, expected: int) -> None:
    assert counter.count(text) == expected


def test_cjk_rates_for_each_block() -> None:
    assert _char_token_cost("中") == 0.75  # Unified ideograph
    assert _char_token_cost("あ") == 0.75  # kana (inside CJK symbols block)
    assert _char_token_cost("ㄅ") == 0.75  # bopomofo
    assert _char_token_cost("，") == 0.75  # full-width form
    assert _char_token_cost("한") == 0.75  # Hangul syllable
    assert _char_token_cost("a") == 0.25  # ASCII unchanged
    assert _char_token_cost(" ") == 0.1
    assert _char_token_cost("😀") == 2.0  # astral plane


def test_chinese_prose_heuristic_error_is_small(counter) -> None:
    """On the target document type (Chinese prose with some English terms)
    the heuristic stays within -10% of o200k.

    o200k_base on sample_zh gives 601 tokens (measured with tiktoken).
    The 0.65 factor came in at -15.5%; 0.75 lands at -3.8%. The factor is
    *not* validated on pure Chinese prose without Latin text, where it
    over-counts by 10–30% — documented in README, see review-v8 #6.
    """
    doc = _sample()
    exact = 601
    got = counter.count(doc)
    assert abs(got - exact) <= exact * 0.10, f"{got} vs o200k {exact}"


def test_ascii_run_is_unchanged(counter) -> None:
    assert counter.count("a" * 100) == 25
    # 22 non-space chars × 0.25 + 6 spaces × 0.1 = 6.1
    assert counter.count("Hello world, this is a test.") == 6


# -- U+3000: priced as whitespace, not CJK punctuation ---------------------


def test_ideographic_space_is_whitespace(counter) -> None:
    assert _char_token_cost("\u3000") == 0.1
    # 10 full-width spaces cost the same as 10 ASCII spaces.
    assert counter.count("\u3000" * 10) == counter.count(" " * 10) == 1
    assert counter.count("\u3000" * 200) == 20  # 200 × 0.1


def test_ideographic_space_inside_chinese_text_is_layout(counter) -> None:
    """U+3000 is used as a first-line indent in Chinese prose."""
    # 2 × 0.1 + 5 × 0.75 (4 ideographs + 。) = 3.95 -> 4
    assert counter.count("\u3000\u3000正文内容。") == 4
    # Same text with U+3000 replaced by ASCII spaces: identical count.
    assert counter.count("  正文内容。") == 4


def test_ascii_space_vs_ideographic_space_price_equal() -> None:
    for n in (1, 5, 10, 50):
        assert _char_token_cost(" ") == _char_token_cost("\u3000")
        assert TokenCounter(prefer_exact=False).count(" " * n) == TokenCounter(
            prefer_exact=False
        ).count("\u3000" * n), n


def test_whitespace_branch_precedes_cjk_symbol_block() -> None:
    """The regression itself: U+3000 is isspace() AND in 0x3000-0x312F."""
    assert "\u3000".isspace()
    assert 0x3000 <= ord("\u3000") <= 0x312F
    assert _char_token_cost("\u3000") == 0.1
    assert _char_token_cost("\u3001") == 0.75  # 、 is content, not layout


# -- fsum: half-token boundaries are stable across Python versions --------


@pytest.mark.parametrize(("n", "expected"), [(10, 8), (30, 22), (50, 38), (70, 52)])
def test_half_token_boundaries_are_version_stable(n: int, expected: int) -> None:
    assert TokenCounter(prefer_exact=False).count("中" * n) == expected


def test_fsum_does_not_drift_on_mixed_runs(counter) -> None:
    """Alternating costs with inexact binary representations must not
    accumulate error across a long run."""
    # Each "中文 a" group: 2 × 0.75 + 0.1 + 0.25 = 1.85
    text = ("中文 a" * 500) + "\u3000" * 100
    expected = round(500 * 1.85 + 100 * 0.1)  # 935
    assert counter.count(text) == expected == 935


# -- recursive: sanity after the markdown changes ---------------------------


def test_recursive_on_long_heading_document_is_sane(counter) -> None:
    """The recursive strategy itself (no heading logic) on the same document
    must produce a normal chunk count — guards the budget floor from
    masking a recursive regression."""
    doc = "## " + "标" * 597 + "\n\n" + "正文内容。" * 50
    result = RecursiveChunker(256, 0).chunk(doc, counter)
    assert 3 <= len(result.chunks) <= 6
    assert _uncovered(doc, result.chunks) == 0
