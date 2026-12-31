"""Regression tests for defects found by the second tourist review (v0.1.2).

Each test pins a specific defect so it cannot silently return. The IDs
match the review's issue list (A = usability, B = correctness,
D = code quality).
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


def _extract_data(html: str) -> dict:
    """Pull the embedded ``const DATA = {...};`` blob out of a report."""
    blob = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    return json.loads(blob)


def _overlap_chars(chunks: list) -> list[int]:
    return [max(0, chunks[k - 1].end - chunks[k].start) for k in range(1, len(chunks))]


# ---------------------------------------------------------------------------
# D1: emoji astral characters shifted every highlight after them
# ---------------------------------------------------------------------------


class TestEmojiOffsetAlignment:
    TEXT = "开头😀结尾"

    def test_offsets_are_utf16_coordinates(self, counter: TokenCounter) -> None:
        results = [get_chunker("fixed", chunk_size=3, overlap=0).chunk(self.TEXT, counter)]
        data = _extract_data(render_report(self.TEXT, results))
        spans = [(c["start"], c["end"]) for c in data["strategies"][0]["chunks"]]
        # "开头😀" is 3 Python code points but 4 UTF-16 units (emoji = 2).
        assert (0, 4) in spans

    def test_offsets_reconstruct_under_utf16(self, counter: TokenCounter) -> None:
        # Every chunk must map back to the exact text it claims to hold
        # when offsets are interpreted as UTF-16 indices (what the browser
        # does with String.prototype.slice). Chunk text is no longer
        # embedded; rebuild it from the document via code-point coords.
        results = [get_chunker("fixed", chunk_size=4, overlap=0).chunk(self.TEXT, counter)]
        data = _extract_data(render_report(self.TEXT, results))
        utf16 = self.TEXT.encode("utf-16-le")
        for c in data["strategies"][0]["chunks"]:
            seg = utf16[c["start"] * 2 : c["end"] * 2].decode("utf-16-le")
            expected = self.TEXT[c["cp_start"] : c["cp_end"]]
            assert seg == expected

    def test_no_offsets_beyond_document(self, counter: TokenCounter) -> None:
        text = "😀" * 10 + "甲乙丙丁"
        results = [get_chunker("fixed", chunk_size=5, overlap=0).chunk(text, counter)]
        data = _extract_data(render_report(text, results))
        doc_u16 = len(text.encode("utf-16-le")) // 2
        for s in data["strategies"]:
            for c in s["chunks"]:
                assert 0 <= c["start"] <= c["end"] <= doc_u16


# ---------------------------------------------------------------------------
# B1 / B2: overlap was wildly off or silently disabled
# ---------------------------------------------------------------------------


class TestOverlapSemantics:
    # Punctuation-free run: the atomic pieces are hard character splits,
    # the case where overlap used to be 0.
    RUN = "甲" * 600

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_overlap_reaches_requested_order(self, name: str, counter: TokenCounter) -> None:
        result = get_chunker(name, chunk_size=300, overlap=20).chunk(self.RUN, counter)
        ovs = _overlap_chars(result.chunks)
        assert ovs, f"{name}: expected multiple chunks"
        # The heuristic cannot hit exactly 20, but it must be in the same
        # order of magnitude (it used to be 0).
        assert min(ovs) >= 20
        assert max(ovs) <= 80

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_overlap_works_on_small_chunk_size(self, name: str, counter: TokenCounter) -> None:
        # chunk_size=12 with the old piece floor of 32 produced one single
        # chunk and zero overlap.
        text = "句子一。句子二。句子三。句子四。句子五。句子六。"
        result = get_chunker(name, chunk_size=12, overlap=4).chunk(text, counter)
        assert result.chunk_count > 1
        assert result.duplicated_chars > 0
        assert all(c.char_length <= 12 for c in result.chunks)

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_no_chunk_exceeds_limit_with_overlap(self, name: str, counter: TokenCounter) -> None:
        text = "甲乙丙丁戊己庚辛壬癸" * 60
        for cs, ov in [(300, 20), (100, 50), (40, 35), (20, 19), (15, 3)]:
            result = get_chunker(name, chunk_size=cs, overlap=ov).chunk(text, counter)
            over = [c for c in result.chunks if c.char_length > cs]
            assert not over, f"{name} cs={cs} ov={ov}: {len(over)} chunks over limit"

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_no_infinite_loop_on_extreme_overlap(self, name: str, counter: TokenCounter) -> None:
        # overlap >= chunk_size used to make ``i`` never advance.
        result = get_chunker(name, chunk_size=10, overlap=9).chunk("甲" * 200, counter)
        assert result.chunk_count > 1

    @pytest.mark.parametrize("name", ["recursive", "sentence"])
    def test_zero_overlap_stays_zero(self, name: str, counter: TokenCounter) -> None:
        result = get_chunker(name, chunk_size=300, overlap=0).chunk(self.RUN, counter)
        assert result.duplicated_chars == 0


# ---------------------------------------------------------------------------
# B3: ``#`` inside a fenced code block was treated as a heading
# ---------------------------------------------------------------------------


class TestFencedCodeHeadings:
    DOC = (
        "# 真正的标题\n\n"
        "正文。\n\n"
        "```python\n"
        "# 这是注释不是标题\n"
        "print('hello')\n"
        "```\n\n"
        "## 第二节\n\n"
        "更多正文。\n"
    )

    def test_comment_in_fence_is_not_heading(self, counter: TokenCounter) -> None:
        result = get_chunker("markdown", chunk_size=200, overlap=0).chunk(self.DOC, counter)
        # A heading starts a new section, so no chunk may *begin* with the
        # fenced comment line. (It may legitimately appear mid-chunk.)
        starts = [c.text.lstrip() for c in result.chunks]
        assert any(s.startswith("# 真正的标题") for s in starts)
        assert any(s.startswith("## 第二节") for s in starts)
        assert not any(s.startswith("# 这是注释") for s in starts)
        # The fenced block itself must survive intact inside one chunk.
        assert any("print('hello')" in c.text for c in result.chunks)

    def test_tilde_fence(self, counter: TokenCounter) -> None:
        doc = "# 标题\n\n~~~\n# 不是标题\n~~~\n"
        result = get_chunker("markdown", chunk_size=200, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 1
        assert "不是标题" not in result.chunks[0].text.split("\n")[0]

    def test_unclosed_fence_runs_to_end(self, counter: TokenCounter) -> None:
        doc = "# 标题\n\n正文。\n\n```\n# 仍不是标题\n"
        result = get_chunker("markdown", chunk_size=200, overlap=0).chunk(doc, counter)
        assert result.chunk_count == 1


# ---------------------------------------------------------------------------
# A2: unreadable tracebacks for common user errors
# ---------------------------------------------------------------------------


class TestCliFriendlyErrors:
    def test_directory_as_input(self, runner: CliRunner, tmp_path) -> None:
        result = runner.invoke(app, ["run", str(tmp_path)])
        assert result.exit_code != 0
        assert "目录" in result.output
        assert "Traceback" not in result.output

    def test_gbk_encoded_file(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "gbk.txt"
        doc.write_bytes("中文内容。".encode("gbk"))
        result = runner.invoke(app, ["run", str(doc)])
        assert result.exit_code != 0
        assert "UTF-8" in result.output
        assert "iconv" in result.output
        assert "Traceback" not in result.output

    def test_invalid_chunk_params(self, runner: CliRunner, tmp_path) -> None:
        doc = tmp_path / "ok.txt"
        doc.write_text("内容。", encoding="utf-8")
        result = runner.invoke(app, ["run", str(doc), "--chunk-size", "10", "--overlap", "50"])
        assert result.exit_code != 0
        assert "Traceback" not in result.output

    def test_missing_file_still_clean(self, runner: CliRunner, tmp_path) -> None:
        result = runner.invoke(app, ["run", str(tmp_path / "nope.txt")])
        assert result.exit_code != 0
        assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# B5: kana / bopomofo / astral characters were priced as ASCII
# ---------------------------------------------------------------------------


class TestUnicodePricing:
    def test_kana_not_priced_as_ascii(self) -> None:
        c = TokenCounter(prefer_exact=False)
        # Would be 1 under the ASCII fallback (round(3 * 0.25) = 1);
        # CJK rate is 0.75 since v0.1.8, so 3 kana -> round(2.25) = 2.
        assert c.count("これは") == 2
        # A longer run makes the gap unambiguous: 10 kana -> 6 or 7, never 2 or 3.
        assert c.count("これはカタカナです") >= 6

    def test_emoji_priced_as_astral(self) -> None:
        c = TokenCounter(prefer_exact=False)
        # U+1F600 is below 0x20000 but still astral: must be 2, not 0.
        assert c.count("😀") == 2

    def test_cjk_ext_b_priced_as_astral(self) -> None:
        c = TokenCounter(prefer_exact=False)
        assert c.count("𠀀") == 2

    def test_ascii_unchanged(self) -> None:
        c = TokenCounter(prefer_exact=False)
        assert c.count("abcdefgh") == 2
