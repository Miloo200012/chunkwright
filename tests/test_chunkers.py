"""Tests for chunking strategies, focused on Chinese edge cases."""

import pytest

from chunkwright.chunkers.factory import get_chunker, list_strategies
from chunkwright.chunkers.sentence import split_sentences
from chunkwright.tokens import TokenCounter


@pytest.fixture()
def counter() -> TokenCounter:
    return TokenCounter(prefer_exact=False)


class TestSentenceSplit:
    def test_basic_chinese(self) -> None:
        assert split_sentences("你好。世界！") == ["你好。", "世界！"]

    def test_reconstructs_input(self) -> None:
        text = "第一句。第二句！第三句？尾随文本"
        assert "".join(split_sentences(text)) == text

    def test_decimal_not_split(self) -> None:
        assert split_sentences("值是 3.14 大约。") == ["值是 3.14 大约。"]

    def test_version_not_split(self) -> None:
        assert split_sentences("版本 v1.2 发布。") == ["版本 v1.2 发布。"]

    def test_ellipsis_kept(self) -> None:
        # The ellipsis must stay attached to the preceding sentence and
        # must NOT be treated as a boundary by itself.
        parts = split_sentences("等等……再说吧。")
        assert parts == ["等等……再说吧。"]

    def test_repeated_terminators(self) -> None:
        assert split_sentences("真的吗！！！") == ["真的吗！！！"]

    def test_closing_quote_attached(self) -> None:
        assert split_sentences("他说：「走。」然后离开。") == ["他说：「走。」", "然后离开。"]

    def test_newline_boundary(self) -> None:
        assert split_sentences("第一行\n第二行") == ["第一行\n", "第二行"]

    def test_english_sentence(self) -> None:
        parts = split_sentences("Hello world. Next one.")
        assert parts == ["Hello world. ", "Next one."]

    def test_abbreviation_not_split(self) -> None:
        parts = split_sentences("用 e.g. 举例。")
        assert "".join(parts) == "用 e.g. 举例。"
        assert len(parts) == 1

    def test_empty(self) -> None:
        assert split_sentences("") == []


class TestStrategiesGeneral:
    @pytest.mark.parametrize("name", list_strategies())
    def test_all_strategies_produce_chunks(self, name: str, counter: TokenCounter) -> None:
        text = "第一段内容。第二段内容。\n\n第二段落落内容更多一些。"
        chunker = get_chunker(name, chunk_size=20, overlap=5)
        result = chunker.chunk(text, counter)
        assert result.chunk_count > 0

    @pytest.mark.parametrize("name", list_strategies())
    def test_empty_document(self, name: str, counter: TokenCounter) -> None:
        chunker = get_chunker(name)
        result = chunker.chunk("", counter)
        assert result.chunk_count == 0

    @pytest.mark.parametrize("name", list_strategies())
    def test_chunks_within_bounds(self, name: str, counter: TokenCounter) -> None:
        text = "内容。" * 100
        chunker = get_chunker(name, chunk_size=50, overlap=10)
        result = chunker.chunk(text, counter)
        for c in result.chunks:
            assert 0 <= c.start < c.end <= len(text)

    @pytest.mark.parametrize("name", list_strategies())
    def test_chunk_text_matches_span(self, name: str, counter: TokenCounter) -> None:
        text = "开头内容。中间内容。结尾内容。\n\n新段落的内容在这里。"
        chunker = get_chunker(name, chunk_size=15, overlap=3)
        result = chunker.chunk(text, counter)
        for c in result.chunks:
            assert text[c.start : c.end] == c.text

    def test_invalid_strategy(self) -> None:
        with pytest.raises(ValueError, match="unknown strategy"):
            get_chunker("nope")

    def test_invalid_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            get_chunker("fixed", chunk_size=0)


class TestFixedChunker:
    def test_even_split(self, counter: TokenCounter) -> None:
        chunker = get_chunker("fixed", chunk_size=10, overlap=0)
        result = chunker.chunk("a" * 25, counter)
        assert [c.char_length for c in result.chunks] == [10, 10, 5]

    def test_overlap(self, counter: TokenCounter) -> None:
        chunker = get_chunker("fixed", chunk_size=10, overlap=3)
        result = chunker.chunk("a" * 25, counter)
        assert result.chunks[1].start == 7

    def test_duplicated_chars(self, counter: TokenCounter) -> None:
        chunker = get_chunker("fixed", chunk_size=10, overlap=3)
        result = chunker.chunk("a" * 25, counter)
        assert result.duplicated_chars > 0


class TestRecursiveChunker:
    def test_prefers_paragraph_boundary_when_it_fits(self, counter: TokenCounter) -> None:
        # A paragraph break inside the window must be the cut point, not
        # a clause or character boundary. Greedy packing may still cross
        # a paragraph when the whole text fits one chunk — so use a size
        # that forces exactly one cut and check it lands on "\n\n".
        text = "第一段。" * 5 + "\n\n" + "第二段。" * 5  # 20 + 2 + 20 = 42 chars
        chunker = get_chunker("recursive", chunk_size=22, overlap=0)
        result = chunker.chunk(text, counter)
        assert result.chunk_count == 2
        assert result.chunks[0].text.endswith("\n\n")
        assert result.chunks[1].text.startswith("第二段。")

    def test_no_chunk_exceeds_size_when_splittable(self, counter: TokenCounter) -> None:
        text = "句子内容。" * 60
        chunker = get_chunker("recursive", chunk_size=40, overlap=0)
        result = chunker.chunk(text, counter)
        assert result.chunk_count > 1
        for c in result.chunks:
            assert c.char_length <= 40

    def test_mixed_chinese_english(self, counter: TokenCounter) -> None:
        text = "这是English混排text内容。" * 20
        chunker = get_chunker("recursive", chunk_size=50, overlap=5)
        result = chunker.chunk(text, counter)
        assert result.chunk_count > 1


class TestMarkdownChunker:
    def test_splits_on_headings(self, counter: TokenCounter) -> None:
        text = "# 标题一\n内容A\n# 标题二\n内容B"
        chunker = get_chunker("markdown", chunk_size=100, overlap=0)
        result = chunker.chunk(text, counter)
        assert result.chunk_count == 2
        assert result.chunks[0].text.startswith("# 标题一")
        assert result.chunks[1].text.startswith("# 标题二")

    def test_preamble_is_chunk(self, counter: TokenCounter) -> None:
        text = "前言部分\n# 标题\n内容"
        chunker = get_chunker("markdown", chunk_size=100, overlap=0)
        result = chunker.chunk(text, counter)
        assert result.chunks[0].text == "前言部分\n"

    def test_no_headings_falls_back(self, counter: TokenCounter) -> None:
        text = "没有标题的文档。内容在这里。" * 10
        chunker = get_chunker("markdown", chunk_size=40, overlap=5)
        result = chunker.chunk(text, counter)
        assert result.chunk_count > 0


class TestSentenceChunker:
    def test_packs_sentences(self, counter: TokenCounter) -> None:
        text = "短句。" * 20
        chunker = get_chunker("sentence", chunk_size=15, overlap=0)
        result = chunker.chunk(text, counter)
        for c in result.chunks:
            assert c.text.endswith("。")

    def test_long_sentence_not_dropped(self, counter: TokenCounter) -> None:
        text = "这是一个非常非常长的句子没有标点" * 10 + "。"
        chunker = get_chunker("sentence", chunk_size=30, overlap=0)
        result = chunker.chunk(text, counter)
        assert result.chunk_count >= 1
        assert "".join(c.text for c in result.chunks) != ""
