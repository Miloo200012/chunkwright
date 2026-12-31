"""Tests for CJK-aware token counting."""

from chunkwright.tokens import TokenCounter, _char_token_cost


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
        # CJK priced at 0.75 (calibrated against o200k_base): 10 chars -> 7.5 -> 8
        # (fsum gives the exact 7.5; Python's round() is banker's rounding,
        # so a true .5 goes to the even neighbour, 8, not 7.)
        assert self.counter.count("中" * 10) == 8
        assert self.counter.count("中" * 20) == 15

    def test_half_token_boundaries_are_version_stable(self) -> None:
        """Counts on a .5 boundary must not depend on the Python version.

        0.75 is binary-inexact. With plain ``sum()`` the accumulated error
        lands on either side of .5 depending on the interpreter's summation
        algorithm (3.12+ uses compensated summation). ``math.fsum`` is
        exact, so every odd multiple of 10 CJK chars (a true .5) rounds
        to the even neighbour on every version.
        """
        for n in (10, 30, 50, 70):
            # n * 75 / 100 is an exact .5 for odd n; round() is banker's
            # rounding, so the result is the even neighbour (8, 22, 38, 52).
            expected = round(n * 75 / 100)
            assert self.counter.count("中" * n) == expected, n

    def test_ascii_cost(self) -> None:
        # 8 ASCII chars ~ 2 tokens (0.25 each)
        assert self.counter.count("abcdefgh") == 2

    def test_mixed_text(self) -> None:
        text = "Hello世界"
        # 5 ASCII (1.25) + 2 CJK (1.5) = 2.75 -> 3
        assert self.counter.count(text) == 3

    def test_fullwidth_punctuation_counts(self) -> None:
        # Full-width punctuation is priced like CJK (0.75), never free.
        assert self.counter.count("。" * 20) == 15

    def test_kana_priced_like_cjk(self) -> None:
        # Hiragana / Katakana are CJK (0.75), not ASCII fallback (0.25)
        assert self.counter.count("これは") == 2
        assert self.counter.count("カタカナ") == 3

    def test_bopomofo_priced_like_cjk(self) -> None:
        # 2 × 0.75 = 1.5 -> banker's rounding to the even neighbour, 2
        assert self.counter.count("ㄅㄆ") == 2

    def test_ideographic_space_is_whitespace(self) -> None:
        """U+3000 is layout, not content: priced like space, not like CJK.

        It is ``isspace()`` *and* inside the CJK symbols block, so the
        whitespace check must come first or a full-width-indented Japanese
        document inflates by 0.65 token per indent character.
        """
        assert _char_token_cost("\u3000") == 0.1
        assert self.counter.count("\u3000" * 10) == self.counter.count(" " * 10)

    def test_astral_chars_priced_higher(self) -> None:
        # Emoji / CJK Ext-B are astral (2 UTF-16 units), priced at 2.0
        assert self.counter.count("😀") == 2
        assert self.counter.count("𠀀") == 2


class TestExactCounting:
    def test_tiktoken_activation(self, monkeypatch) -> None:
        # Force the tiktoken path by faking a loaded encoder, so the test
        # is meaningful regardless of whether tiktoken is installed or
        # reachable on this machine.
        from chunkwright import tokens as tokens_mod

        class _FakeEncoder:
            def encode(self, text: str) -> list[int]:
                return list(range(len(text)))  # 1 token per char

        monkeypatch.setattr(tokens_mod, "_load_encoder", lambda: _FakeEncoder())
        counter = TokenCounter()
        assert counter.method == "tiktoken"
        assert counter.count("hello") == 5

    def test_heuristic_when_encoder_unavailable(self, monkeypatch) -> None:
        from chunkwright import tokens as tokens_mod

        monkeypatch.setattr(tokens_mod, "_load_encoder", lambda: None)
        counter = TokenCounter()
        assert counter.method == "heuristic"

    def test_no_tiktoken_env_short_circuits_before_import(self, monkeypatch) -> None:
        # With the env var set, the real loader must return None without
        # ever touching tiktoken (which could hang on a restricted network).
        import builtins

        from chunkwright import tokens as tokens_mod

        real_import = builtins.__import__

        def _guard(name, *args, **kwargs):
            if name == "tiktoken":
                raise AssertionError("tiktoken must not be imported when CHUNKWRIGHT_NO_TIKTOKEN=1")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _guard)
        monkeypatch.setenv("CHUNKWRIGHT_NO_TIKTOKEN", "1")
        tokens_mod._encoder_cache.clear()
        assert tokens_mod._load_encoder() is None
        assert "encoder" not in tokens_mod._encoder_cache

    def test_failed_encoder_load_is_not_cached(self, monkeypatch) -> None:
        """A timeout must not pin the heuristic for the process lifetime:
        the next call retries and picks up the encoder once the
        background download has finished."""
        import sys
        import types

        from chunkwright import tokens as tokens_mod

        class _FakeEncoder:
            def encode(self, text: str) -> list[int]:
                return list(range(len(text)))

        # Fake tiktoken module whose get_encoding is instant.
        fake_tiktoken = types.ModuleType("tiktoken")
        fake_tiktoken.get_encoding = lambda _name: _FakeEncoder()
        monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken)
        monkeypatch.delenv("CHUNKWRIGHT_NO_TIKTOKEN", raising=False)
        tokens_mod._encoder_cache.clear()

        # First call: simulate the worker still running after the join
        # timeout -> loader returns None without caching it.
        import threading

        real_join = threading.Thread.join
        monkeypatch.setattr(
            threading.Thread, "join", lambda self, timeout=None: setattr(self, "_fake_alive", True)
        )
        monkeypatch.setattr(threading.Thread, "is_alive", lambda self: True)
        assert tokens_mod._load_encoder() is None
        assert "encoder" not in tokens_mod._encoder_cache, "None must not be cached"

        # Second call: worker finishes in time -> encoder cached.
        monkeypatch.setattr(threading.Thread, "join", real_join)
        monkeypatch.setattr(threading.Thread, "is_alive", lambda self: False)
        enc = tokens_mod._load_encoder()
        assert isinstance(enc, _FakeEncoder)
        assert "encoder" in tokens_mod._encoder_cache
        # Third call: served from cache, no new thread.
        assert tokens_mod._load_encoder() is enc
