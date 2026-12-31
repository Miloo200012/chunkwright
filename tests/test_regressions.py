"""Regression tests for bugs found by the v0.1.0 tourist review.

Each test pins a specific defect so it cannot silently return.
"""

import pytest

from chunkwright.chunkers.factory import get_chunker
from chunkwright.chunkers.sentence import split_sentences
from chunkwright.report import render_report, write_report
from chunkwright.tokens import TokenCounter


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


class TestOverlapZeroMeansZero:
    """Review bug #1: overlap=0 still produced overlapping chunks."""

    TEXT = "第一段内容。第二段内容。\n\n第二段落落内容更多一些。还有更多内容。"

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_no_duplicated_chars(self, name: str, counter: TokenCounter) -> None:
        result = get_chunker(name, chunk_size=30, overlap=0).chunk(self.TEXT, counter)
        assert result.duplicated_chars == 0

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_chunks_are_disjoint(self, name: str, counter: TokenCounter) -> None:
        result = get_chunker(name, chunk_size=30, overlap=0).chunk(self.TEXT, counter)
        spans = sorted((c.start, c.end) for c in result.chunks)
        for (_, end1), (start2, _) in zip(spans, spans[1:], strict=False):
            assert start2 >= end1, f"{name}: chunks overlap: {spans}"

    def test_positive_overlap_actually_overlaps(self, counter: TokenCounter) -> None:
        # Sanity: the fix must not break the positive-overlap behavior.
        text = "句子一。句子二。句子三。句子四。句子五。句子六。"
        result = get_chunker("recursive", chunk_size=12, overlap=4).chunk(text, counter)
        assert result.duplicated_chars > 0


class TestOversizedSingleSentence:
    """Review bug #2: a sentence longer than chunk_size was never split."""

    LONG = "这是一个非常非常长的句子没有标点" * 20 + "。"

    def test_sentence_strategy_splits_oversized_sentence(
        self, counter: TokenCounter
    ) -> None:
        result = get_chunker("sentence", chunk_size=50, overlap=0).chunk(
            self.LONG, counter
        )
        assert result.chunk_count > 1
        assert all(c.char_length <= 50 for c in result.chunks)

    def test_all_chunks_within_bound(self, counter: TokenCounter) -> None:
        result = get_chunker("sentence", chunk_size=30, overlap=0).chunk(
            self.LONG, counter
        )
        assert result.max_tokens > 0
        for c in result.chunks:
            assert c.char_length <= 30

    def test_reconstructs_coverage(self, counter: TokenCounter) -> None:
        result = get_chunker("sentence", chunk_size=50, overlap=0).chunk(
            self.LONG, counter
        )
        # With zero overlap, chunks must cover the whole sentence.
        covered = result.coverage_chars
        assert covered == len(self.LONG)


class TestLibraryApiAcceptsStr:
    """Review: write_report crashed when given a str path (README example)."""

    def test_write_report_accepts_str(self, tmp_path, counter: TokenCounter) -> None:
        text = "内容。"
        results = [get_chunker("fixed", chunk_size=10, overlap=0).chunk(text, counter)]
        out = str(tmp_path / "report.html")
        path = write_report(text, results, out)
        assert path.exists()

    def test_write_report_accepts_path(self, tmp_path, counter: TokenCounter) -> None:
        text = "内容。"
        results = [get_chunker("fixed", chunk_size=10, overlap=0).chunk(text, counter)]
        path = write_report(text, results, tmp_path / "report.html")
        assert path.exists()


class TestLabelEscaping:
    """Review: report labels were interpolated without escaping."""

    def test_malicious_label_is_neutralized(self, counter: TokenCounter) -> None:
        text = "内容。"
        results = [get_chunker("fixed", chunk_size=10, overlap=0).chunk(text, counter)]
        html_out = render_report(
            text, results, labels={"fixed": "<script>alert(1)</script>"}
        )
        assert "<script>alert(1)</script>" not in html_out

    def test_normal_label_still_visible(self, counter: TokenCounter) -> None:
        text = "内容。"
        results = [get_chunker("fixed", chunk_size=10, overlap=0).chunk(text, counter)]
        html_out = render_report(text, results, labels={"fixed": "固定长度"})
        assert "固定长度" in html_out


class TestBomHandling:
    """Review: a UTF-8 BOM broke the markdown strategy entirely."""

    def test_markdown_with_bom(self, counter: TokenCounter, tmp_path) -> None:
        doc = tmp_path / "bom.md"
        doc.write_bytes(b"\xef\xbb\xbf# \xe6\xa0\x87\xe9\xa2\x98\n\xe5\x86\x85\xe5\xae\xb9")
        from typer.testing import CliRunner

        from chunkwright.cli import app  # noqa: PLC0415 - local import by design

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["run", str(doc), "--report", str(tmp_path / "out.html")],
        )
        assert result.exit_code == 0

    def test_split_sentences_unaffected_by_bom(self) -> None:
        assert split_sentences("\ufeff第一句。") == ["\ufeff第一句。"]
