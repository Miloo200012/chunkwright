"""Regression tests for defects found by the fifth tourist review (v0.1.5).

Headline fixes:

- ``--report`` pointing at the input document silently overwrote the source
  (now rejected before anything is written).
- Realised overlap ran 1.5–3.5x over the target because the look-back
  accumulator omitted the last piece of the window.
- ``sentence`` pre-split oversized sentences with re-packed sub-chunks and
  produced cuts in the middle of a word; it now keeps whole sentences and
  only cuts oversized ones on separator-ladder boundaries.
- Folded Markdown headings were prepended twice (``startswith`` failed on
  the blank line between headings), inflating ``token_count`` by ~60%.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chunkwright.chunkers.markdown import MarkdownChunker
from chunkwright.chunkers.recursive import RecursiveChunker
from chunkwright.chunkers.sentence import SentenceChunker
from chunkwright.cli import app
from chunkwright.report import render_report, write_report
from chunkwright.tokens import TokenCounter, _char_token_cost
from chunkwright.types import _embeds_heading

_SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_zh.md"


def _sample() -> str:
    with _SAMPLE.open(encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def _overlaps(result) -> list[int]:
    return [
        max(0, result.chunks[k - 1].end - result.chunks[k].start)
        for k in range(1, len(result.chunks))
    ]


# -- 1.1  --report must never target the input document --------------------


def test_report_equal_to_input_is_rejected(runner: CliRunner, tmp_path) -> None:
    doc = tmp_path / "doc.md"
    original = "# 标题\n\n正文内容。\n"
    doc.write_text(original, encoding="utf-8")
    result = runner.invoke(app, ["run", str(doc), "--report", str(doc)])
    assert result.exit_code == 1
    assert "输入文档本身" in result.output
    assert "Traceback" not in result.output
    assert doc.read_text(encoding="utf-8") == original, "source must be untouched"


def test_report_dotted_path_to_input_is_rejected(runner: CliRunner, tmp_path, monkeypatch) -> None:
    """`./doc.md` and `doc.md` must compare equal to the input."""
    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "doc.md"
    original = "# 标题\n\n正文内容。\n"
    doc.write_text(original, encoding="utf-8")
    result = runner.invoke(app, ["run", "doc.md", "--report", "./doc.md"])
    assert result.exit_code == 1
    assert doc.read_text(encoding="utf-8") == original


def test_report_to_different_file_still_works(runner: CliRunner, tmp_path, monkeypatch) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# 标题\n\n正文内容。\n", encoding="utf-8")
    out = tmp_path / "report.html"
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["run", "doc.md", "--report", "report.html"])
    assert result.exit_code == 0, result.output
    assert out.exists()


# -- 1.2  atomic report write ---------------------------------------------


def test_write_report_is_atomic(tmp_path, counter) -> None:
    """A failed write must leave the previous report intact, not a half file."""
    doc = "# 标题\n\n正文。\n"
    out = tmp_path / "report.html"
    write_report(doc, [], out)
    good = out.read_text(encoding="utf-8")
    assert "ChunkWright" in good

    # Force render_report to blow up after the temp file is created.
    import chunkwright.report as report_mod

    original_render = report_mod.render_report

    def _boom(*_a, **_k):
        raise RuntimeError("simulated crash")

    report_mod.render_report = _boom
    try:
        with pytest.raises(RuntimeError):
            write_report(doc, [], out)
    finally:
        report_mod.render_report = original_render

    assert out.read_text(encoding="utf-8") == good, "previous report must survive"
    leftovers = list(tmp_path.glob(".*.tmp"))
    assert not leftovers, f"temp file leaked: {leftovers}"


def test_write_report_creates_parents(tmp_path, counter) -> None:
    out = tmp_path / "a" / "b" / "report.html"
    write_report("正文。", [], out)
    assert out.exists()


# -- 1.3  overwrite notice ------------------------------------------------


def test_existing_report_overwrite_is_announced(runner: CliRunner, tmp_path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# 标题\n\n正文内容。\n", encoding="utf-8")
    out = tmp_path / "report.html"
    runner.invoke(app, ["run", str(doc), "--report", str(out)])
    second = runner.invoke(app, ["run", str(doc), "--report", str(out)])
    assert second.exit_code == 0, second.output
    assert "已被本次报告覆盖" in second.output


def test_first_report_has_no_overwrite_notice(runner: CliRunner, tmp_path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# 标题\n\n正文内容。\n", encoding="utf-8")
    out = tmp_path / "report.html"
    result = runner.invoke(app, ["run", str(doc), "--report", str(out)])
    assert result.exit_code == 0, result.output
    assert "已被本次报告覆盖" not in result.output


# -- 2.1  realised overlap must track the target ---------------------------


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(512, 50), (300, 20), (400, 40), (256, 32)],
)
def test_recursive_overlap_within_band(counter, chunk_size: int, overlap: int) -> None:
    """Every realised overlap lands in [0.5x, 1.5x] of the target on prose."""
    result = RecursiveChunker(chunk_size, overlap).chunk(_sample(), counter)
    ovs = _overlaps(result)
    assert ovs, "expected more than one chunk"
    for o in ovs:
        assert overlap * 0.5 <= o <= overlap * 1.5, f"realised {o} vs target {overlap}"


def test_recursive_overlap_includes_last_piece(counter) -> None:
    """The look-back must count piece j itself, not only pieces before it."""
    # Four equal "sentences" of 10 chars; window 25 holds 2; target overlap 10
    # must select exactly one piece (10), never two (20).
    text = "aaaaaaaaaa。".replace("a", "字") * 4
    result = RecursiveChunker(25, 10).chunk(text, counter)
    ovs = _overlaps(result)
    assert ovs
    for o in ovs:
        assert o <= 11, f"overlap {o} exceeds one piece: piece j was not counted"


def test_recursive_zero_overlap_is_disjoint(counter) -> None:
    result = RecursiveChunker(200, 0).chunk(_sample(), counter)
    assert all(o == 0 for o in _overlaps(result))


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(512, 50), (400, 40)],
)
def test_sentence_overlap_within_band(counter, chunk_size: int, overlap: int) -> None:
    result = SentenceChunker(chunk_size, overlap).chunk(_sample(), counter)
    for o in _overlaps(result):
        assert overlap * 0.5 <= o <= overlap * 1.5, f"realised {o} vs target {overlap}"


def test_sentence_overlap_includes_last_unit(counter) -> None:
    text = ("句子一内容。" * 3) + "\n" + ("句子二内容。" * 3) + "\n" + ("句子三内容。" * 3)
    result = SentenceChunker(18, 6).chunk(text, counter)
    for o in _overlaps(result):
        assert o <= 7, f"overlap {o} exceeds one unit: unit j was not counted"


# -- 2.2 / 4.3  sentence keeps whole sentences, cuts only on boundaries ----


def test_sentence_chunks_end_on_sentence_punctuation(counter) -> None:
    result = SentenceChunker(300, 20).chunk(_sample(), counter)
    for c in result.chunks:
        assert c.text.rstrip()[-1:] in "。！？；」』）)", (
            f"chunk ends mid-sentence: {c.text[-20:]!r}"
        )


def test_sentence_oversized_sentence_cut_on_clause_punctuation(counter) -> None:
    """A sentence too long for the window is split on commas, not mid-word."""
    long_sentence = "，".join(f"这是第{i}个需要被处理的子句" for i in range(1, 20)) + "。"
    doc = f"开头。{long_sentence}\n\n结尾。"
    chunker = SentenceChunker(120, 20)
    units = chunker._atomic_units(doc)
    # Every non-blank unit boundary inside the long sentence must follow a
    # comma or the final full stop.
    for s, e in units:
        if not doc[s:e].strip():
            continue
        assert doc[e - 1] in "，。", f"unit ends at {doc[e - 1]!r}: {doc[s:e][-10:]!r}"


def test_sentence_short_sentences_are_never_split(counter) -> None:
    doc = "第一句。第二句。第三句。第四句。第五句。"
    result = SentenceChunker(12, 0).chunk(doc, counter)
    for c in result.chunks:
        assert c.text.endswith("。"), f"short sentence was split: {c.text!r}"


# -- 4.1  folded heading must not be counted twice ------------------------


def test_folded_heading_not_duplicated_in_context(counter) -> None:
    doc = "# 父标题\n\n## 子标题\n\n这是正文内容。\n"
    c0 = MarkdownChunker(512, 50).chunk(doc, counter).chunks[0]
    assert c0.heading == "# 父标题\n## 子标题"
    assert c0.context_text == c0.text
    assert c0.token_count == counter.count(c0.text), "token_count double-counts the heading"


def test_folded_heading_three_levels(counter) -> None:
    doc = "# A\n\n## B\n\n### C\n\n正文。\n"
    c0 = MarkdownChunker(512, 50).chunk(doc, counter).chunks[0]
    assert c0.heading == "# A\n## B\n### C"
    assert c0.token_count == counter.count(c0.text)


def test_folded_heading_crlf(counter) -> None:
    doc = "# 父标题\r\n\r\n## 子标题\r\n\r\n正文。\r\n"
    c0 = MarkdownChunker(512, 50).chunk(doc, counter).chunks[0]
    assert c0.heading == "# 父标题\n## 子标题"
    assert c0.context_text == c0.text


def test_subchunk_still_gets_heading_prepended(counter) -> None:
    """Sub-chunks of an oversized section do not contain the heading line
    in their text, so it must still be prepended for token counting."""
    body = "这是一段很长的正文内容。" * 40
    doc = f"## 标题\n\n{body}"
    chunks = MarkdownChunker(200, 20).chunk(doc, counter).chunks
    assert len(chunks) > 1
    first, later = chunks[0], chunks[1]
    assert first.context_text == first.text, "first sub-chunk already starts with heading"
    assert later.context_text.startswith("## 标题\n")
    assert later.token_count == counter.count(later.context_text)


@pytest.mark.parametrize(
    ("text", "heading", "expected"),
    [
        ("# A\n\n## B\n\n正文", "# A\n## B", True),
        ("# A\n## B\n\n正文", "# A\n## B", True),
        ("正文", "# A", False),
        ("# A 的变体\n正文", "# A", False),
        ("# A\r\n\r\n## B\r\n正文", "# A\n## B", True),
        ("# A\n\n## B\n\n正文", "# B", False),
        ("", "# A", False),
    ],
)
def test_embeds_heading(text: str, heading: str, expected: bool) -> None:
    assert _embeds_heading(text, heading) is expected


# -- 2.3  hover "重叠字符" uses code points -------------------------------


def test_hover_overlap_uses_code_points() -> None:
    doc = "😀😀😀😀😀第一句话到这里结束。第二句话从这里开始写起。第三句话。"
    result = RecursiveChunker(20, 5).chunk(doc, TokenCounter(prefer_exact=False))
    html_out = render_report(doc, [result], doc_name="x")
    assert "a.cp_end - b.cp_start" in html_out
    assert "a.end - b.start" not in html_out


# -- 4.2  ATX heading regex must not span lines ---------------------------


def test_bare_hash_line_is_not_a_heading(counter) -> None:
    doc = "#\n这不是标题\n\n## 真正的标题\n\n正文。"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    headings = [c.heading for c in result.chunks if c.heading]
    assert headings == ["## 真正的标题"]


def test_tab_after_hashes_is_a_heading(counter) -> None:
    doc = "##\t用制表符的标题\n\n正文。"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert result.chunks[0].heading == "##\t用制表符的标题"


# -- 2.5  heading is stripped ---------------------------------------------


def test_heading_trailing_spaces_stripped(counter) -> None:
    doc = "## 标题带尾空格   \n\n正文。"
    result = MarkdownChunker(512, 50).chunk(doc, counter)
    assert result.chunks[0].heading == "## 标题带尾空格"


# -- 4.5  kana cost -------------------------------------------------------


@pytest.mark.parametrize("ch", ["あ", "ア", "ー", "ㄅ"])
def test_kana_and_bopomofo_cost_like_cjk(ch: str) -> None:
    # v0.1.8 recalibrated CJK to 0.75; kana / bopomofo must follow CJK,
    # never fall through to the ASCII rate.
    assert _char_token_cost(ch) == 0.75


# -- existing behaviour that must not regress -----------------------------


def test_report_json_survives_script_injection() -> None:
    doc = "<!-- <script>alert(1)</script> -->"
    result = RecursiveChunker(512, 50).chunk(doc, TokenCounter(prefer_exact=False))
    html_out = render_report(doc, [result], doc_name="x")
    body = html_out.split("<script>", 1)[1]
    assert "<!--" not in body
    assert "<script" not in body.lower()
    payload = json.loads(body.split("const DATA = ", 1)[1].split(";\n\nlet activeStrategy", 1)[0])
    assert payload["document"] == doc
