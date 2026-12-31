"""Tests for HTML report generation."""

from pathlib import Path

from chunkwright.chunkers.factory import get_chunker
from chunkwright.report import render_report, write_report
from chunkwright.tokens import TokenCounter


def _make_results(text: str) -> list:
    counter = TokenCounter(prefer_exact=False)
    return [
        get_chunker(name, chunk_size=30, overlap=5).chunk(text, counter)
        for name in ("fixed", "markdown")
    ]


class TestRenderReport:
    def test_basic_html_structure(self) -> None:
        text = "# 标题\n中文内容。更多内容。"
        html = render_report(text, _make_results(text))
        assert "<!DOCTYPE html>" in html
        assert "ChunkWright" in html
        assert "策略对比" in html

    def test_contains_document_text(self) -> None:
        text = "独特的内容标记ABC。"
        html = render_report(text, _make_results(text))
        assert "独特的内容标记" in html

    def test_contains_strategy_data(self) -> None:
        text = "一些内容用于测试报告生成。"
        html = render_report(text, _make_results(text))
        assert "fixed" in html
        assert "markdown" in html

    def test_escapes_closing_script(self) -> None:
        text = "恶意</script>注入尝试"
        html = render_report(text, _make_results(text))
        # The injected closing tag must be neutralized inside the JSON blob
        assert "恶意</script>注入" not in html.split("const DATA = ")[1].split(";")[0]

    def test_empty_results(self) -> None:
        html = render_report("文本", [])
        assert "ChunkWright" in html


class TestWriteReport:
    def test_writes_file(self, tmp_path: Path) -> None:
        text = "写入测试内容。"
        out = tmp_path / "report.html"
        path = write_report(text, _make_results(text), out)
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "ChunkWright" in content
