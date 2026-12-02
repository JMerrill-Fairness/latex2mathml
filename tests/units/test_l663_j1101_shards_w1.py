import types
from collections.abc import Iterator
from typing import cast

import pytest

from latex2mathml.exceptions import (
    ExtraLeftOrMissingRightError,
    MaxMacroDepthExceededError,
    NoAvailableTokensError,
)
from latex2mathml.tokenizer import tokenize
from latex2mathml.walker import Node, _arguments, _next_token, _Tokens, _walk, walk


def test_walk_macro_depth_limit_is_typed_error() -> None:
    with pytest.raises(MaxMacroDepthExceededError, match=r"Maximum macro expansion depth \(100\) exceeded") as info:
        _walk(_Tokens(["\\a"], depth=100), macros={"\\a": (["\\a"], 0)})
    assert type(info.value) is MaxMacroDepthExceededError
    assert _walk(_Tokens(["\\a"], depth=99), macros={"\\a": (["x"], 0)}) == [Node(token="x")]


def test_walk_self_referencing_newcommand_raises_typed_error() -> None:
    with pytest.raises(MaxMacroDepthExceededError, match=r"Maximum macro expansion depth \(100\) exceeded") as info:
        walk(r"\newcommand{\a}{\a}\a")
    assert type(info.value) is MaxMacroDepthExceededError


def test_walk_not_negates_symbol_through_arguments() -> None:
    assert _walk(_Tokens(list(tokenize(r"\not\in x")))) == [Node(token="\\nin"), Node(token="x")]
    assert _walk(_Tokens(list(tokenize(r"\not a")))) == [Node(token="\\not"), Node(token="a")]
    assert _walk(_Tokens(list(tokenize(r"\not\not\in")))) == [Node(token="\\not"), Node(token="\\nin")]


def test_walk_abovewithdelims_strips_backslash_from_delimiters() -> None:
    result = walk(r"a\abovewithdelims\lbrack\rbrack 1 b")
    assert len(result) == 1
    assert result[0].token == "\\frac"
    assert result[0].delimiter == "lbrackrbrack"
    assert result[0].attributes == {"linethickness": "1"}


def test_walk_right_without_left_raises_typed_error() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as info:
        walk(r"x\right)")
    assert type(info.value) is ExtraLeftOrMissingRightError


def test_walk_superscript_without_operand_takes_empty_fallback() -> None:
    assert walk("^2") == [
        Node(token="^", children=(Node(token=""), Node(token="2"))),
    ]
    assert _walk(_Tokens(["^", "2"])) == [
        Node(token="^", children=(Node(token=""), Node(token="2"))),
    ]
    assert _walk(_Tokens(["_", "2"])) == [
        Node(token="_", children=(Node(token=""), Node(token="2"))),
    ]


def test_walk_repeated_calls_do_not_share_state() -> None:
    first = _walk(_Tokens(list(tokenize(r"\newcommand{\a}{x}\a"))))
    assert first == [Node(token="x")]
    assert _walk(_Tokens(["\\a"])) == [Node(token="\\a")]
    assert _walk(_Tokens(list(tokenize("a^2")))) == [Node(token="^", children=(Node(token="a"), Node(token="2")))]
    assert _walk(_Tokens(list(tokenize("a^2")))) == [Node(token="^", children=(Node(token="a"), Node(token="2")))]


def test_walk_returns_list_of_nodes_with_every_field() -> None:
    result = _walk(_Tokens(list(tokenize(r"a^2\text{x}"))))
    assert type(result) is list
    assert result == [
        Node(token="^", children=(Node(token="a"), Node(token="2"))),
        Node(token="\\text", text="x"),
    ]


def test_walk_consumes_iterator_lazily_and_handles_sizes() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _walk(_Tokens([]))
    assert type(info.value) is NoAvailableTokensError
    assert _walk(_Tokens(["x"])) == [Node(token="x")]
    assert _walk(_Tokens(["a", "b"])) == [Node(token="a"), Node(token="b")]
    remaining = _Tokens(["a", "}", "b"])
    assert _walk(remaining, terminator="}") == [Node(token="a"), Node(token="}")]
    assert next(remaining) == "b"

    def source() -> Iterator[str]:
        yield "a"
        yield "}"
        raise RuntimeError("pulled past the terminator")

    assert _walk(_Tokens(source()), terminator="}") == [Node(token="a"), Node(token="}")]


def test_walk_macros_empty_one_and_two_entries() -> None:
    assert _walk(_Tokens(["\\a"]), macros={}) == [Node(token="\\a")]
    assert _walk(_Tokens(["\\a"])) == [Node(token="\\a")]
    assert _walk(_Tokens(["\\a"]), macros={"\\a": (["x"], 0)}) == [Node(token="x")]
    assert _walk(_Tokens(["\\a", "\\b"]), macros={"\\a": (["x"], 0), "\\b": (["y"], 0)}) == [
        Node(token="x"),
        Node(token="y"),
    ]


def test_walk_left_right_nests_and_keeps_macros() -> None:
    assert _walk(_Tokens(list(tokenize(r"\left( \left[ x \right] \right)")))) == [
        Node(
            token="\\left",
            delimiter="(",
            children=(
                Node(
                    token="\\left",
                    delimiter="[",
                    children=(Node(token="x"), Node(token="\\right", delimiter="]")),
                ),
                Node(token="\\right", delimiter=")"),
            ),
        )
    ]
    assert walk(r"\left( \a \right)", macros={"\\a": (["y"], 0)}) == [
        Node(
            token="\\left",
            delimiter="(",
            children=(Node(token="y"), Node(token="\\right", delimiter=")")),
        )
    ]
    assert walk(r"\left( \left[ \a \right] \right)", macros={"\\a": (["y"], 0)}) == [
        Node(
            token="\\left",
            delimiter="(",
            children=(
                Node(
                    token="\\left",
                    delimiter="[",
                    children=(Node(token="y"), Node(token="\\right", delimiter="]")),
                ),
                Node(token="\\right", delimiter=")"),
            ),
        )
    ]


def test_tokenize_verb_without_delimiter_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        list(tokenize(r"\verb"))
    assert type(info.value) is NoAvailableTokensError


def test_tokenize_repeated_calls_are_independent() -> None:
    assert list(tokenize("a%c\nb")) == ["a", "b"]
    assert list(tokenize("a%c\nb")) == ["a", "b"]
    assert list(tokenize("x y")) == ["x", "y"]
    assert list(tokenize("a%c\nb")) == ["a", "b"]


def test_tokenize_text_argument_whitespace_unicode_and_bytes() -> None:
    assert list(tokenize("  a  ")) == ["a"]
    assert list(tokenize("é")) == ["é"]
    with pytest.raises(TypeError, match="cannot use a string pattern"):
        list(tokenize(cast(str, b"x")))


@pytest.mark.parametrize(
    "latex, expected, unskipped",
    [
        pytest.param("a%c\nb", ["a", "b"], ["a", "%c", "b"], id="one-comment"),
        pytest.param("x%d\ny%e\nz", ["x", "y", "z"], ["x", "%d", "y", "%e", "z"], id="two-comments"),
    ],
)
def test_tokenize_skip_comments_unset_argument_skips(latex: str, expected: list[str], unskipped: list[str]) -> None:
    assert list(tokenize(latex)) == expected
    assert list(tokenize(latex, skip_comments=False)) == unskipped


def test_tokenize_skip_comments_truthy_ints() -> None:
    assert list(tokenize("a%c\nb", skip_comments=cast(bool, 1))) == ["a", "b"]
    assert list(tokenize("a%c\nb", skip_comments=cast(bool, 0))) == ["a", "%c", "b"]


def test_tokenize_zero_one_many_matches() -> None:
    assert list(tokenize("a")) == ["a"]
    assert list(tokenize("ab")) == ["a", "b"]
    assert list(tokenize("abc")) == ["a", "b", "c"]
    assert list(tokenize("a b c")) == ["a", "b", "c"]
    assert list(tokenize("abcdefgh")) == ["a", "b", "c", "d", "e", "f", "g", "h"]


@pytest.mark.parametrize(
    "latex, expected",
    [
        pytest.param(r"\alpha", ["\\alpha"], id="symbol-not-math-prefixed"),
        pytest.param(r"\mathrm{A}", ["&#x00041;"], id="math-prefixed-symbol"),
        pytest.param(r"\mathbin", ["\\mathbin"], id="math-prefixed-non-font"),
        pytest.param("x", ["x"], id="plain-letter"),
    ],
)
def test_tokenize_math_command_conversion_conditions(latex: str, expected: list[str]) -> None:
    assert list(tokenize(latex)) == expected


def test_tokenize_is_lazy_and_single_pass() -> None:
    gen = tokenize(r"\verb")
    assert type(gen) is types.GeneratorType
    with pytest.raises(NoAvailableTokensError) as info:
        next(gen)
    assert type(info.value) is NoAvailableTokensError
    single = tokenize("a")
    assert list(single) == ["a"]
    with pytest.raises(StopIteration):
        next(single)


def test_arguments_too_few_tokens_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _arguments(_Tokens(["a"]), 2, None, {})
    assert type(info.value) is NoAvailableTokensError


def test_arguments_repeated_calls_are_independent() -> None:
    assert _arguments(_Tokens(["a", "b"]), 2, None, {}) == (Node(token="a"), Node(token="b"))
    assert _arguments(_Tokens(["a", "b"]), 2, None, {}) == (Node(token="a"), Node(token="b"))
    assert _arguments(_Tokens(["c"]), 1, None, {}) == (Node(token="c"),)


def test_arguments_returns_tuple_of_nodes() -> None:
    result = _arguments(_Tokens(["a", "^", "2"]), 1, None, {})
    assert type(result) is tuple
    assert result == (Node(token="a"),)
    result = _arguments(_Tokens(["a", "b"]), 2, None, {})
    assert type(result) is tuple
    assert result == (Node(token="a"), Node(token="b"))


def test_arguments_real_iterator_and_sizes() -> None:
    remaining = _Tokens(["a", "b", "c"])
    assert _arguments(remaining, 1, None, {}) == (Node(token="a"),)
    assert next(remaining) == "b"
    with pytest.raises(NoAvailableTokensError) as info:
        _arguments(_Tokens([]), 1, None, {})
    assert type(info.value) is NoAvailableTokensError
    assert _arguments(_Tokens(t for t in ["x"]), 1, None, {}) == (Node(token="x"),)
    assert _arguments(_Tokens(["a", "b"]), 2, None, {}) == (Node(token="a"), Node(token="b"))


def test_arguments_str_tokens_including_space_and_unicode() -> None:
    assert _arguments(_Tokens([" ", "x"]), 2, None, {}) == (Node(token=" "), Node(token="x"))
    assert _arguments(_Tokens(["é"]), 1, None, {}) == (Node(token="é"),)


def test_arguments_count_one_two_four() -> None:
    tokens = ["a", "b", "c", "d"]
    assert _arguments(_Tokens(tokens), 1, None, {}) == (Node(token="a"),)
    assert _arguments(_Tokens(tokens), 2, None, {}) == (Node(token="a"), Node(token="b"))
    assert _arguments(_Tokens(tokens), 4, None, {}) == (
        Node(token="a"),
        Node(token="b"),
        Node(token="c"),
        Node(token="d"),
    )


def test_arguments_macros_empty_and_defined() -> None:
    assert _arguments(_Tokens(["\\a"]), 1, None, {}) == (Node(token="\\a"),)
    assert _arguments(_Tokens(["\\a"]), 1, None, {"\\a": (["x"], 0)}) == (Node(token="x"),)


@pytest.mark.parametrize(
    "tokens, count, terminator, macros, error, expected",
    [
        pytest.param([], 1, None, {}, NoAvailableTokensError, None, id="empty-one-none-empty"),
        pytest.param([], 2, "}", {"\\m": (["z"], 0)}, NoAvailableTokensError, None, id="empty-two-brace-defined"),
        pytest.param([], 4, None, {"\\m": (["z"], 0)}, NoAvailableTokensError, None, id="empty-four-none-defined"),
        pytest.param(["a"], 1, None, {"\\m": (["z"], 0)}, None, (Node(token="a"),), id="one-one-none-defined"),
        pytest.param(["a"], 1, "}", {}, None, (Node(token="a"),), id="one-one-brace-empty"),
        pytest.param(["a"], 2, None, {}, NoAvailableTokensError, None, id="one-two-none-empty"),
        pytest.param(["a"], 4, "}", {}, NoAvailableTokensError, None, id="one-four-brace-empty"),
        pytest.param(
            ["a", "b", "c", "d"],
            1,
            None,
            {"\\m": (["z"], 0)},
            None,
            (Node(token="a"),),
            id="many-one-none-defined",
        ),
        pytest.param(
            ["a", "b", "c", "d"],
            2,
            "}",
            {},
            None,
            (Node(token="a"), Node(token="b")),
            id="many-two-brace-empty",
        ),
        pytest.param(
            ["a", "b", "c", "d"],
            4,
            None,
            {},
            None,
            (Node(token="a"), Node(token="b"), Node(token="c"), Node(token="d")),
            id="many-four-none-empty",
        ),
    ],
)
def test_arguments_pairwise_factor_combinations(
    tokens: list[str],
    count: int,
    terminator: str | None,
    macros: dict[str, tuple[list[str], int]],
    error: type[Exception] | None,
    expected: tuple[Node, ...] | None,
) -> None:
    got: object
    try:
        got = _arguments(_Tokens(tokens), count, terminator, macros)
    except NoAvailableTokensError as caught:
        got = type(caught)
    assert got == (expected if error is None else error)


def test_next_token_exhausted_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _next_token(iter([]))
    assert type(info.value) is NoAvailableTokensError


def test_next_token_repeated_calls_are_independent() -> None:
    assert _next_token(iter(["a"])) == "a"
    assert _next_token(iter(["a"])) == "a"
    assert _next_token(iter(["b", "c"])) == "b"


def test_next_token_iterator_empty_one_two() -> None:
    it = iter(["a", "b"])
    assert _next_token(it) == "a"
    assert _next_token(it) == "b"
    with pytest.raises(NoAvailableTokensError) as info:
        _next_token(it)
    assert type(info.value) is NoAvailableTokensError
    assert _next_token((t for t in ["x"])) == "x"


def test_next_token_returns_space_and_unicode_tokens() -> None:
    assert _next_token(iter([" "])) == " "
    assert _next_token(iter(["é"])) == "é"
