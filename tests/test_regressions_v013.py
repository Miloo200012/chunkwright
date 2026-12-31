"""Regression tests for defects found by the third tourist review (v0.1.3).

Issue IDs follow the review checklist: 1 = usability, 2 = expectation
mismatch, 3 = practical gaps, 4 = correctness.
"""

import json

import pytest
from typer.testing import CliRunner

from chunkwright.chunkers.factory import get_chunker
from chunkwright.chunkers.sentence import split_sentences
from chunkwright.cli import app
from chunkwright.report import render_report
from chunkwright.tokens import TokenCounter


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def _data(html: str) -> dict:
    return json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])


# ---------------------------------------------------------------------------
# 3.2: sub-chunks of an oversized Markdown section lost their heading
# ---------------------------------------------------------------------------


class TestMarkdownHeadingContext:
    BIG = "# 标题一\n\n" + "内容句子。" * 50 + "\n\n# 标题二\n\n" + "其他。" * 3

    def test_every_subchunk_carries_heading(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=100, overlap=0).chunk(self.BIG, counter)
        assert result.chunk_count > 2
        first_section = [c for c in result.chunks if c.start < self.BIG.index("# 标题二")]
        assert len(first_section) >= 2, "section should have been split"
        assert all(c.heading == "# 标题一" for c in first_section)

    def test_context_text_prepends_heading(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=100, overlap=0).chunk(self.BIG, counter)
        body_only = next(c for c in result.chunks if not c.text.startswith("#"))
        assert body_only.context_text.startswith("# 标题一\n")
        # First sub-chunk already contains the heading: no duplication.
        assert result.chunks[0].context_text == result.chunks[0].text

    def test_token_count_includes_heading(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=100, overlap=0).chunk(self.BIG, counter)
        body_only = next(c for c in result.chunks if not c.text.startswith("#"))
        assert body_only.token_count == counter.count("# 标题一\n" + body_only.text)

    def test_offsets_still_point_at_source(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=100, overlap=0).chunk(self.BIG, counter)
        for c in result.chunks:
            assert self.BIG[c.start : c.end] == c.text

    def test_non_markdown_strategies_have_no_heading(self, counter: TokenCounter) -> None:
        for name in ("fixed", "recursive", "sentence"):
            result = get_chunker(name, chunk_size=50, overlap=0).chunk(self.BIG, counter)
            assert all(c.heading is None for c in result.chunks)


# ---------------------------------------------------------------------------
# 3.2 (orphan): a heading with no body was emitted as a heading-only chunk
# ---------------------------------------------------------------------------


class TestOrphanHeadingFold:
    DOC = "## 2. 核心组件\n\n### 2.1 引擎\n\n引擎内容。\n\n### 2.2 报告\n\n报告内容。\n"

    def test_no_heading_only_chunk(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(self.DOC, counter)
        assert all(c.text.strip() != "## 2. 核心组件" for c in result.chunks)

    def test_parent_folded_into_first_child(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(self.DOC, counter)
        first = result.chunks[0]
        assert first.text.startswith("## 2. 核心组件\n\n### 2.1 引擎")
        assert "## 2. 核心组件" in first.heading

    def test_multi_level_orphans_all_fold(self, counter: TokenCounter) -> None:
        doc = "# 一级\n\n## 二级\n\n### 三级\n\n正文。\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 1
        assert result.chunks[0].text.startswith("# 一级")

    def test_parent_with_body_is_not_folded(self, counter: TokenCounter) -> None:
        doc = "## 父\n\n父正文。\n\n### 子\n\n子正文。\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 2
        assert result.chunks[0].text == "## 父\n\n父正文。\n\n"


# ---------------------------------------------------------------------------
# 3.5: indented ATX headings (CommonMark allows up to 3 leading spaces)
# ---------------------------------------------------------------------------


class TestIndentedAtxHeadings:
    def test_three_space_indent_recognised(self, counter: TokenCounter) -> None:
        doc = "# 一\n\n正文A。\n\n   # 二\n\n正文B。\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 2

    def test_four_space_indent_is_code_not_heading(self, counter: TokenCounter) -> None:
        doc = "# 一\n\n正文A。\n\n    # 二\n\n正文B。\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 1


# ---------------------------------------------------------------------------
# 3.4: full-width full stop (U+FF0E) was not a sentence boundary
# ---------------------------------------------------------------------------


class TestFullWidthFullStop:
    def test_split_sentences(self) -> None:
        assert split_sentences("第一句．第二句。") == ["第一句．", "第二句。"]

    def test_recursive_ladder_has_fullwidth_stop(self, counter: TokenCounter) -> None:
        result = get_chunker("recursive", chunk_size=5, overlap=0).chunk("甲乙．丙丁。", counter)
        assert result.chunk_count == 2


# ---------------------------------------------------------------------------
# 3.3: chunk_size < 4 produced chunks over the limit
# ---------------------------------------------------------------------------


class TestTinyChunkSize:
    @pytest.mark.parametrize("cs", [1, 2, 3, 4])
    @pytest.mark.parametrize("name", ["recursive", "sentence", "markdown"])
    def test_no_chunk_exceeds_tiny_limit(self, name: str, cs: int, counter: TokenCounter) -> None:
        result = get_chunker(name, chunk_size=cs, overlap=0).chunk(
            "甲乙丙丁戊己庚辛壬癸" * 3, counter
        )
        assert all(c.char_length <= cs for c in result.chunks)


# ---------------------------------------------------------------------------
# 3.1: canvas was cut off at the last chunk, hiding trailing whitespace
# ---------------------------------------------------------------------------


class TestCanvasCoversWholeDocument:
    def test_trailing_whitespace_is_gap_segment(self, counter: TokenCounter) -> None:
        doc = "第一段内容。\n\n\n\n\n\n"
        result = get_chunker("fixed", chunk_size=3, overlap=0).chunk(doc, counter)
        data = _data(render_report(doc, [result]))
        segments = data["strategies"][0]["segments"]
        assert segments[-1]["end"] == len(doc)
        gaps = [s for s in segments if not s["chunks"]]
        assert gaps and gaps[-1]["start"] >= 6


# ---------------------------------------------------------------------------
# 4.1: panel showed UTF-16 range next to a code-point length
# ---------------------------------------------------------------------------


class TestPanelUnitsConsistent:
    def test_cp_offsets_match_char_length_with_emoji(self, counter: TokenCounter) -> None:
        doc = "😀😀😀 标题一\n\n这是第一段，包含 emoji。"
        result = get_chunker("fixed", chunk_size=20, overlap=0).chunk(doc, counter)
        data = _data(render_report(doc, [result]))
        for c in data["strategies"][0]["chunks"]:
            assert c["cp_end"] - c["cp_start"] == c["char_length"]

    def test_utf16_offsets_still_used_for_slicing(self, counter: TokenCounter) -> None:
        doc = "😀😀😀 标题一\n\n这是第一段，包含 emoji。"
        result = get_chunker("fixed", chunk_size=20, overlap=0).chunk(doc, counter)
        data = _data(render_report(doc, [result]))
        utf16 = doc.encode("utf-16-le")
        for c in data["strategies"][0]["chunks"]:
            seg = utf16[c["start"] * 2 : c["end"] * 2].decode("utf-16-le")
            assert seg == doc[c["cp_start"] : c["cp_end"]]


# ---------------------------------------------------------------------------
# 1.2: report did not record the parameters it was generated with
# ---------------------------------------------------------------------------


class TestReportRecordsParams:
    def test_params_in_header(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=10, overlap=0).chunk("内容。", counter)
        html = render_report("内容。", [result], params="chunk_size=10 overlap=0")
        assert "chunk_size=10 overlap=0" in html

    def test_no_params_section_when_omitted(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=10, overlap=0).chunk("内容。", counter)
        html = render_report("内容。", [result])
        assert "参数 <code>" not in html


# ---------------------------------------------------------------------------
# 1.1: --report pointing at a directory raised a raw traceback
# ---------------------------------------------------------------------------


class TestCliReportWriteError:
    def test_report_path_is_directory(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "ok.txt"
        doc.write_text("内容。", encoding="utf-8")
        outdir = tmp_path / "outdir"
        outdir.mkdir()
        result = runner.invoke(app, ["run", str(doc), "--report", str(outdir)])
        assert result.exit_code != 0
        assert "无法写入报告" in result.output
        assert "Traceback" not in result.output

    def test_report_in_missing_dir_is_created(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "ok.txt"
        doc.write_text("内容。", encoding="utf-8")
        target = tmp_path / "nested" / "deeper" / "r.html"
        result = runner.invoke(app, ["run", str(doc), "--report", str(target)])
        assert result.exit_code == 0
        assert target.exists()
