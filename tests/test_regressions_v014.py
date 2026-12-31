"""Regression tests for defects found by the fourth tourist review (v0.1.4).

The headline fix is the ``<!-- <script>`` sequence that put the HTML
tokenizer into script-data-escaped state and silently broke every report
rendered from a document that discussed HTML. The other tests pin the
smaller fixes from the same review.
"""

import json

import pytest
from typer.testing import CliRunner

from chunkwright.chunkers.factory import get_chunker
from chunkwright.cli import app
from chunkwright.report import render_report
from chunkwright.tokens import TokenCounter


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def _script_body(html: str) -> str:
    return html.split("<script>", 1)[1]


def _script_closes_properly(html: str) -> bool:
    """Minimal HTML script-data tokenizer.

    Mirrors the WHATWG states that matter here: ``<!--`` enters the
    escaped state, ``<script`` inside it enters double-escaped, and only
    ``</script`` outside both states closes the element.
    """
    body = _script_body(html)
    escaped = double = False
    i = 0
    while i < len(body):
        if body.startswith("<!--", i) and not double:
            escaped = True
            i += 4
            continue
        if escaped and body.lower().startswith("<script", i):
            double = True
            i += 7
            continue
        if double and body.startswith("</script", i):
            double = False
            i += 8
            continue
        if escaped and body.startswith("-->", i):
            escaped = False
            i += 3
            continue
        if not escaped and not double and body.lower().startswith("</script", i):
            return True
        i += 1
    return False


# ---------------------------------------------------------------------------
# 4.1: <!-- <script> in the document swallowed the closing </script>
# ---------------------------------------------------------------------------


class TestScriptInjectionResistant:
    @pytest.mark.parametrize(
        "doc",
        [
            "如何防止 XSS：\n\n不要在文档里写 <!-- <script>\n\n这段文字会演示报告失效。\n",
            "代码：<SCRIPT>alert(1)</SCRIPT> 结束。",
            "<!-- <ScRiPt> <!-- <!-- x --> --> <script",
            "<!-- 注释 --> 正文。 <!-- 另一个 <script",
            "a --> b <!-- c",
            pytest.param("</script><script>", id="literal-close-then-open"),
        ],
    )
    def test_script_element_always_closes(self, doc: str, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=30, overlap=0).chunk(doc, counter)
        html = render_report(doc, [result])
        assert _script_closes_properly(html), f"script element does not close for {doc!r}"

    def test_document_round_trips_through_json(self, counter: TokenCounter) -> None:
        doc = "如何防止 XSS：\n\n不要在文档里写 <!-- <script>\n\n结束。\n"
        result = get_chunker("fixed", chunk_size=30, overlap=0).chunk(doc, counter)
        html = render_report(doc, [result])
        blob = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
        data = json.loads(blob)
        assert data["document"] == doc

    def test_no_raw_comment_opener_in_script(self, counter: TokenCounter) -> None:
        doc = "x <!-- y"
        result = get_chunker("fixed", chunk_size=30, overlap=0).chunk(doc, counter)
        html = render_report(doc, [result])
        assert "<!--" not in _script_body(html)

    def test_normal_report_unchanged(self, counter: TokenCounter) -> None:
        doc = "正常文档。第二句。\n\n第二段。"
        result = get_chunker("recursive", chunk_size=10, overlap=0).chunk(doc, counter)
        html = render_report(doc, [result])
        assert _script_closes_properly(html)
        assert json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])["document"] == doc


# ---------------------------------------------------------------------------
# 4.2: a long untitled preamble was emitted as one oversized chunk
# ---------------------------------------------------------------------------


class TestMarkdownPreambleSplit:
    DOC = "这是一段很长的前言没有标题。" * 10 + "\n\n# 第一节\n\n正文。\n\n# 第二节\n\n正文二。"

    def test_preamble_respects_chunk_size(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=50, overlap=0).chunk(self.DOC, counter)
        assert all(c.char_length <= 50 for c in result.chunks)

    def test_preamble_chunks_have_no_heading(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=50, overlap=0).chunk(self.DOC, counter)
        first_heading_start = self.DOC.index("# 第一节")
        preamble = [c for c in result.chunks if c.end <= first_heading_start]
        assert len(preamble) >= 2
        assert all(c.heading is None for c in preamble)

    def test_short_preamble_stays_single_chunk(self, counter: TokenCounter) -> None:
        doc = "短前言。\n\n# 标题\n\n正文。\n"
        result = get_chunker("markdown", chunk_size=50, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 2
        assert result.chunks[0].text == "短前言。\n\n"


# ---------------------------------------------------------------------------
# 2.2: heading contained \n\n and \r inconsistently
# ---------------------------------------------------------------------------


class TestHeadingNormalisation:
    def test_folded_headings_join_with_single_newline(self, counter: TokenCounter) -> None:
        doc = "## 父\n\n### 子\n\n正文。\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunks[0].heading == "## 父\n### 子"

    def test_crlf_and_lf_yield_identical_heading(self, counter: TokenCounter) -> None:
        lf = "# 一级\n\n## 二级\n\n### 三级\n\n正文。\n"
        crlf = lf.replace("\n", "\r\n")
        h_lf = (
            get_chunker("markdown", chunk_size=300, overlap=0).chunk(lf, counter).chunks[0].heading
        )
        h_crlf = (
            get_chunker("markdown", chunk_size=300, overlap=0)
            .chunk(crlf, counter)
            .chunks[0]
            .heading
        )
        assert h_lf == h_crlf == "# 一级\n## 二级\n### 三级"

    def test_single_heading_has_no_newline(self, counter: TokenCounter) -> None:
        doc = "# 标题\r\n\r\n正文。\r\n"
        result = get_chunker("markdown", chunk_size=300, overlap=0).chunk(doc, counter)
        assert result.chunks[0].heading == "# 标题"


# ---------------------------------------------------------------------------
# 3.4: NBSP / ideographic space were not separators (English cut mid-word)
# ---------------------------------------------------------------------------


class TestNbspSeparators:
    def test_english_with_nbsp_cut_at_words(self, counter: TokenCounter) -> None:
        text = (
            "The\u00a0quick\u00a0brown\u00a0fox\u00a0jumps\u00a0over\u00a0the\u00a0lazy\u00a0dog."
        )
        result = get_chunker("recursive", chunk_size=16, overlap=0).chunk(text, counter)
        for c in result.chunks:
            # No chunk may start or end in the middle of a word: each
            # boundary must fall on an NBSP (kept on the left) or at an
            # end of text.
            assert c.text.endswith("\u00a0") or c is result.chunks[-1]

    def test_ideographic_space_separates(self, counter: TokenCounter) -> None:
        text = "甲\u3000乙\u3000丙\u3000丁\u3000戊\u3000己"
        result = get_chunker("recursive", chunk_size=5, overlap=0).chunk(text, counter)
        assert all(c.char_length <= 5 for c in result.chunks)
        assert result.chunk_count >= 2


# ---------------------------------------------------------------------------
# 2.3: tiny chunks rounded to 0 tokens
# ---------------------------------------------------------------------------


class TestTokenFloor:
    def test_non_empty_chunk_is_at_least_one_token(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=1, overlap=0).chunk("abc", counter)
        assert all(c.token_count >= 1 for c in result.chunks)

    def test_empty_still_zero(self) -> None:
        assert TokenCounter(prefer_exact=False).count("") == 0


# ---------------------------------------------------------------------------
# 4.5: float / bool chunk_size was accepted and blew up later
# ---------------------------------------------------------------------------


class TestParamTypes:
    @pytest.mark.parametrize("bad", [10.0, 10.5, True, False, "10", None])
    def test_rejects_non_int(self, bad) -> None:
        with pytest.raises(TypeError):
            get_chunker("fixed", chunk_size=bad, overlap=0)

    def test_rejects_non_int_overlap(self) -> None:
        with pytest.raises(TypeError):
            get_chunker("fixed", chunk_size=10, overlap=0.5)


# ---------------------------------------------------------------------------
# 2.5 / 1.1: duplicate strategies and non-normalised names
# ---------------------------------------------------------------------------


class TestCliStrategyNormalisation:
    def test_duplicates_run_once(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "t.txt"
        doc.write_text("内容。" * 20, encoding="utf-8")
        result = runner.invoke(
            app, ["run", str(doc), "-s", "fixed", "-s", "fixed", "-r", str(tmp_path / "o.html")]
        )
        assert result.exit_code == 0
        assert result.output.count("fixed") == 1

    def test_case_and_whitespace_normalised(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "t.txt"
        doc.write_text("内容。" * 20, encoding="utf-8")
        result = runner.invoke(
            app,
            ["run", str(doc), "-s", " Fixed ", "-s", "RECURSIVE", "-r", str(tmp_path / "o.html")],
        )
        assert result.exit_code == 0
        assert "fixed" in result.output
        assert "recursive" in result.output


# ---------------------------------------------------------------------------
# 2.4: --report whose parent chain contains a file
# ---------------------------------------------------------------------------


class TestCliReportParentIsFile:
    def test_friendly_error(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "t.txt"
        doc.write_text("内容。", encoding="utf-8")
        blocker = tmp_path / "blocker"
        blocker.write_text("x", encoding="utf-8")
        result = runner.invoke(app, ["run", str(doc), "-r", str(blocker / "sub" / "r.html")])
        assert result.exit_code != 0
        assert "是文件而不是目录" in result.output
        assert "Traceback" not in result.output

    def test_missing_parent_is_still_created(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "t.txt"
        doc.write_text("内容。", encoding="utf-8")
        target = tmp_path / "a" / "b" / "r.html"
        result = runner.invoke(app, ["run", str(doc), "-r", str(target)])
        assert result.exit_code == 0
        assert target.exists()


# ---------------------------------------------------------------------------
# 3.2: report now shows the realised overlap
# ---------------------------------------------------------------------------


class TestRealisedOverlapShown:
    def test_json_has_overlap_stats(self, counter: TokenCounter) -> None:
        doc = "甲" * 600
        result = get_chunker("fixed", chunk_size=100, overlap=20).chunk(doc, counter)
        html = render_report(doc, [result])
        data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        s = data["strategies"][0]
        assert s["overlap_min"] == s["overlap_max"] == 20

    def test_single_chunk_has_zero_overlap(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=100, overlap=20).chunk("短文。", counter)
        html = render_report("短文。", [result])
        data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        s = data["strategies"][0]
        assert s["overlap_min"] == s["overlap_max"] == 0

    def test_cli_table_has_overlap_column(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "t.txt"
        doc.write_text("甲" * 600, encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "run",
                str(doc),
                "--chunk-size",
                "100",
                "--overlap",
                "20",
                "-r",
                str(tmp_path / "o.html"),
            ],
        )
        assert result.exit_code == 0
        assert "实际重叠" in result.output


# ---------------------------------------------------------------------------
# 4.3 / 4.4: params unescaped, labels=None rendered as "null"
# ---------------------------------------------------------------------------


class TestReportEscaping:
    def test_params_are_escaped(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=10, overlap=0).chunk("内容。", counter)
        html = render_report("内容。", [result], params='<script>alert("x")</script>')
        assert '<script>alert("x")</script>' not in html.split("<script>", 1)[0]

    def test_label_none_falls_back_to_name(self, counter: TokenCounter) -> None:
        result = get_chunker("fixed", chunk_size=10, overlap=0).chunk("内容。", counter)
        html = render_report("内容。", [result], labels={"fixed": None})
        assert '"label": "fixed"' in html
