"""Tests for CJK-aware token counting."""

from chunkwright.tokens import TokenCounter


class TestHeuristicCounting:
    def setup_method(self) -> None:
        self.counter = TokenCounter(prefer_exact=False)

    def test_method_is_heuristic(self) -> None:
        assert self.counter.method == "heuristic"

    def test_empty_text(self) -> None:
        assert self.counter.count("") == 0

    def test_chinese_counts_more_than_english(self) -> None:
        # Same character count: Chinese must yield more tokens than English.
        zh = "中文测试文本"  # 6 CJK chars
        en = "abcdef"  # 6 ASCII chars
        assert self.counter.count(zh) > self.counter.count(en)

    def test_chinese_char_cost(self) -> None:
        # 10 CJK ideographs ~ 10 tokens
        assert self.counter.count("中" * 10) == 10

    def test_ascii_cost(self) -> None:
        # 8 ASCII chars ~ 2 tokens (0.25 each)
        assert self.counter.count("abcdefgh") == 2

    def test_mixed_text(self) -> None:
        text = "Hello世界"
        # 5 ASCII (1.25) + 2 CJK (2.0) = 3.25 -> 3
        assert self.counter.count(text) == 3

    def test_fullwidth_punctuation_counts(self) -> None:
        assert self.counter.count("。") == 1

    def test_kana_counts_as_one_token(self) -> None:
        # Hiragana / Katakana now priced at 1.0, not 0.25 (ASCII fallback)
        assert self.counter.count("これは") == 3
        assert self.counter.count("カタカナ") == 4

    def test_bopomofo_counts_as_one_token(self) -> None:
        assert self.counter.count("ㄅㄆ") == 2

    def test_astral_chars_priced_higher(self) -> None:
        # Emoji / CJK Ext-B are astral (2 UTF-16 units), priced at 2.0
        assert self.counter.count("😀") == 2
        assert self.counter.count("𠀀") == 2


class TestExactCounting:
    def test_tiktoken_activation(self) -> None:
        counter = TokenCounter()  # prefer_exact=True by default
        # tiktoken is installed as an extra in dev env
        assert counter.method in ("tiktoken", "heuristic")
        if counter.method == "tiktoken":
            assert counter.count("hello world") > 0
