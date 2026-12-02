import copy
import itertools
from collections.abc import Iterator

import pytest

from latex2mathml import commands
from latex2mathml.exceptions import (
    InvalidNumberOfArgumentsError,
    InvalidWidthError,
    MaxMacroDepthExceededError,
    NoAvailableTokensError,
)
from latex2mathml.tokenizer import tokenize
from latex2mathml.walker import (
    MAX_MACRO_DEPTH,
    Node,
    _arguments,
    _consume_brace_arg,
    _parse_def,
    _parse_optional_int,
    _Tokens,
    _unwrap_token,
    walk,
)


def test_tokenizer_pattern_tokens_exact() -> None:
    cases = [
        ("1.5em a", ["1.5em", "a"]),
        ("-3pt", ["-3pt"]),
        ("1.5 em", ["1.5em"]),
        ("x_2^3", ["x", "_", "2", "^", "3"]),
        ("\\frac12", ["\\frac", "1", "2"]),
        (".5", [".5"]),
        ("a\\,b", ["a", "\\,", "b"]),
        ("\\text{hi}", ["\\text", "hi"]),
        ("\\operatorname*{ab}", ["\\operatorname*{ab}"]),
        ("% hi\n", []),
    ]
    for source, expected in cases:
        assert list(tokenize(source)) == expected
    # One token per letter, with no matching cost beyond the input's own length.
    assert list(tokenize("a" * 2000)) == ["a"] * 2000


def test_parse_optional_int_non_integer_count_raises_chained_error() -> None:
    with pytest.raises(InvalidNumberOfArgumentsError) as info:
        _parse_optional_int(iter(["[", "x", "]", "a"]))
    assert type(info.value) is InvalidNumberOfArgumentsError
    assert type(info.value.__cause__) is ValueError
    assert str(info.value.__cause__) == "invalid literal for int() with base 10: 'x'"
    assert info.value.__suppress_context__ is True


def test_parse_optional_int_called_twice_then_different_input() -> None:
    assert _parse_optional_int(iter(["[", "7", "]", "a"])) == (7, "a")
    assert _parse_optional_int(iter(["[", "7", "]", "a"])) == (7, "a")
    assert _parse_optional_int(iter(["x"])) == (0, "x")
    assert _parse_optional_int(iter(["[", "8", "]", "b"])) == (8, "b")


@pytest.mark.parametrize(
    "tokens, expected",
    [
        pytest.param(["x", "y"], (0, "x"), id="no-bracket"),
        pytest.param(["[", "4", "]", "a"], (4, "a"), id="bracketed-count"),
        pytest.param(["[", "1", "2", "]", "z"], (12, "z"), id="two-digit-count"),
    ],
)
def test_parse_optional_int_returns_exact_int_and_token_pair(tokens: list[str], expected: tuple[int, str]) -> None:
    result = _parse_optional_int(iter(tokens))
    assert type(result) is tuple
    assert type(result[0]) is int
    assert type(result[1]) is str
    assert result == expected


def test_parse_optional_int_empty_iterator_raises_no_available_tokens() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _parse_optional_int(iter([]))
    assert type(info.value) is NoAvailableTokensError
    exhausted: Iterator[str] = iter([])
    with pytest.raises(NoAvailableTokensError):
        _parse_optional_int(exhausted)
    assert next(exhausted, "end") == "end"


@pytest.mark.parametrize(
    "tokens, expected, rest",
    [
        pytest.param(["x"], (0, "x"), [], id="one-token"),
        pytest.param(["x", "y"], (0, "x"), ["y"], id="two-tokens"),
        pytest.param(["[", "2", "]", "x"], (2, "x"), [], id="bracket-then-one"),
    ],
)
def test_parse_optional_int_collection_sizes_and_unread_rest(
    tokens: list[str], expected: tuple[int, str], rest: list[str]
) -> None:
    iterator = iter(tokens)
    assert _parse_optional_int(iterator) == expected
    assert list(iterator) == rest


def test_parse_optional_int_reads_no_further_than_its_bracket() -> None:
    def source() -> Iterator[str]:
        yield from ["[", "5", "]", "a"]
        raise AssertionError("read past the token after the count")

    assert _parse_optional_int(source()) == (5, "a")


@pytest.mark.parametrize("text", [" 1 ", "\n1\r\n", "\t2"])
def test_parse_optional_int_strips_surrounding_whitespace(text: str) -> None:
    assert _parse_optional_int(iter(["[", text, "]", "a"])) == (int(text), "a")


@pytest.mark.parametrize("text", ["", "1\0", "1;", "; echo injected", "1⁠", "x1"])
def test_parse_optional_int_unparseable_count_text_raises(text: str) -> None:
    with pytest.raises(InvalidNumberOfArgumentsError) as info:
        _parse_optional_int(iter(["[", text, "]", "a"]))
    assert type(info.value) is InvalidNumberOfArgumentsError


@pytest.mark.parametrize(
    "tokens, expected",
    [
        pytest.param(["[", "4", "]", "a"], (4, "a"), id="one-iteration"),
        pytest.param(["[", "4", "2", "]", "a"], (42, "a"), id="two-iterations"),
        pytest.param(["[", "4", "]", "5", "]", "a"], (4, "5"), id="stops-at-first-bracket"),
    ],
)
def test_parse_optional_int_loop_iterations(tokens: list[str], expected: tuple[int, str]) -> None:
    assert _parse_optional_int(iter(tokens)) == expected


def test_parse_optional_int_zero_iterations_raises() -> None:
    with pytest.raises(InvalidNumberOfArgumentsError) as info:
        _parse_optional_int(iter(["[", "]", "a"]))
    assert type(info.value) is InvalidNumberOfArgumentsError


def test_parse_optional_int_generated_inputs_raise_only_documented() -> None:
    alphabet = ["[", "]", "1", "-", "x"]

    def run() -> list[object]:
        outcomes: list[object] = []
        for length in range(4):
            for combo in itertools.product(alphabet, repeat=length):
                try:
                    outcomes.append(("ok", _parse_optional_int(iter(combo))))
                except (NoAvailableTokensError, InvalidNumberOfArgumentsError) as error:
                    outcomes.append(("raised", type(error)))
        return outcomes

    outcomes = run()
    assert len(outcomes) == 156
    assert outcomes[:6] == [
        ("raised", NoAvailableTokensError),
        ("raised", InvalidNumberOfArgumentsError),
        ("ok", (0, "]")),
        ("ok", (0, "1")),
        ("ok", (0, "-")),
        ("ok", (0, "x")),
    ]
    assert ("raised", InvalidNumberOfArgumentsError) in outcomes
    assert ("raised", NoAvailableTokensError) in outcomes


def test_arguments_terminator_none_empty_and_set_differ() -> None:
    assert _arguments(_Tokens(["a", "}", "b"]), 3, None, {}) == (Node(token="a"), Node(token="}"), Node(token="b"))
    with pytest.raises(NoAvailableTokensError) as info:
        _arguments(_Tokens(["a", "}", "b"]), 3, "}", {})
    assert type(info.value) is NoAvailableTokensError
    with pytest.raises(NoAvailableTokensError):
        _arguments(_Tokens(["a", "", "b"]), 3, "", {})
    assert _arguments(_Tokens(["a", "", "b"]), 2, "", {}) == (Node(token="a"), Node(token=""))


def test_arguments_count_on_point() -> None:
    assert _arguments(_Tokens(["a", "b"]), 1, None, {}) == (Node(token="a"),)
    assert _arguments(_Tokens(["a", "b"]), 2, None, {}) == (Node(token="a"), Node(token="b"))
    with pytest.raises(NoAvailableTokensError) as info:
        _arguments(_Tokens(["a", "b"]), 3, None, {})
    assert type(info.value) is NoAvailableTokensError


def test_arguments_macro_depth_limit_and_one_past() -> None:
    chain = {f"\\m{i}": ([f"\\m{i + 1}"], 0) for i in range(MAX_MACRO_DEPTH - 1)}
    chain[f"\\m{MAX_MACRO_DEPTH - 1}"] = (["x"], 0)
    assert _arguments(_Tokens(["\\m0"]), 1, None, chain) == (Node(token="x"),)
    assert _arguments(_Tokens(["\\m0", "b"]), 1, None, chain) == (Node(token="x"),)
    assert _arguments(_Tokens(["\\m0", "}", "b"]), 2, "}", chain) == (Node(token="x"), Node(token="}"))

    longer = {f"\\m{i}": ([f"\\m{i + 1}"], 0) for i in range(MAX_MACRO_DEPTH)}
    longer[f"\\m{MAX_MACRO_DEPTH}"] = (["x"], 0)
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _arguments(_Tokens(["\\m0"]), 1, None, longer)
    assert type(info.value) is MaxMacroDepthExceededError
    assert str(info.value) == f"Maximum macro expansion depth ({MAX_MACRO_DEPTH}) exceeded"


def test_arguments_expansion_keeps_macro_table_as_given() -> None:
    macros = {"\\foo": (["x"], 0)}
    before = copy.deepcopy(macros)
    assert _arguments(_Tokens(["\\foo", "b"]), 2, None, macros) == (Node(token="x"), Node(token="b"))
    assert macros == before
    assert _arguments(_Tokens(["\\foo", "b"]), 2, None, macros) == (Node(token="x"), Node(token="b"))
    assert macros == before


def test_consume_brace_arg_called_twice_no_bleed() -> None:
    first = _consume_brace_arg(iter(["{", "a", "}"]))
    second = _consume_brace_arg(iter(["{", "a", "}"]))
    assert first == second == ["a"]
    first.append("z")
    assert _consume_brace_arg(iter(["b"])) == ["b"]
    assert _consume_brace_arg(iter(["{", "a", "}"])) == ["a"]


@pytest.mark.parametrize(
    "tokens, expected, rest",
    [
        pytest.param(["{", "a", "b", "}", "c"], ["a", "b"], ["c"], id="braced-pair"),
        pytest.param(["{", "}", "c"], [], ["c"], id="empty-braces"),
        pytest.param(["x", "c"], ["x"], ["c"], id="bare-token"),
        pytest.param(["{", "{", "a", "}", "}", "c"], ["{", "a", "}"], ["c"], id="nested-braces"),
    ],
)
def test_consume_brace_arg_returns_exact_list_and_leaves_rest(
    tokens: list[str], expected: list[str], rest: list[str]
) -> None:
    iterator = iter(tokens)
    result = _consume_brace_arg(iterator)
    assert type(result) is list
    assert result == expected
    assert list(iterator) == rest


def test_consume_brace_arg_empty_iterator_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _consume_brace_arg(iter([]))
    assert type(info.value) is NoAvailableTokensError
    exhausted: Iterator[str] = iter([])
    with pytest.raises(NoAvailableTokensError):
        _consume_brace_arg(exhausted)
    assert next(exhausted, "end") == "end"


@pytest.mark.parametrize(
    "tokens, expected",
    [
        pytest.param(["x"], ["x"], id="one"),
        pytest.param(["x", "y"], ["x"], id="two"),
        pytest.param(["{", "a", "a", "a", "}"], ["a", "a", "a"], id="duplicates"),
    ],
)
def test_consume_brace_arg_collection_sizes_and_duplicates(tokens: list[str], expected: list[str]) -> None:
    assert _consume_brace_arg(iter(tokens)) == expected


def test_consume_brace_arg_reads_only_its_group_from_a_generator() -> None:
    def source() -> Iterator[str]:
        yield from ["{", "a", "}"]
        raise AssertionError("read past the closing brace")

    assert _consume_brace_arg(source()) == ["a"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        " a ",
        "\n",
        "\r\n",
        "\0",
        "é",
        "é",
        "⁠",
        "﻿",
        "‮",
        "; echo injected",
        "<b>",
        "x" * 256,
        "x" * 257,
    ],
)
def test_consume_brace_arg_string_edges_kept_verbatim(text: str) -> None:
    assert _consume_brace_arg(iter([text])) == [text]
    assert _consume_brace_arg(iter(["{", text, "}"])) == [text]


def test_unwrap_token_empty_braces_raise_invalid_width() -> None:
    with pytest.raises(InvalidWidthError) as info:
        _unwrap_token(Node(token=commands.BRACES, children=()))
    assert type(info.value) is InvalidWidthError


def test_unwrap_token_called_twice_no_bleed() -> None:
    braced = Node(token=commands.BRACES, children=(Node(token="7"),))
    bare = Node(token="x")
    assert _unwrap_token(braced) == "7"
    assert _unwrap_token(braced) == "7"
    assert _unwrap_token(bare) == "x"
    assert _unwrap_token(braced) == "7"


@pytest.mark.parametrize(
    "node, expected",
    [
        pytest.param(Node(token=commands.BRACES, children=(Node(token="7"),)), "7", id="braces-and-children"),
        pytest.param(Node(token="x", children=(Node(token="7"),)), "x", id="token-not-braces"),
        pytest.param(Node(token=commands.BRACES, children=None), commands.BRACES, id="braces-without-children"),
        pytest.param(Node(token="x", children=None), "x", id="neither"),
    ],
)
def test_unwrap_token_mcdc_vectors(node: Node, expected: str) -> None:
    assert _unwrap_token(node) == expected


def test_parse_def_adds_entry_to_the_given_dict() -> None:
    macros: dict[str, tuple[list[str], int]] = {}
    _parse_def(iter(["\\a", "#", "1", "{", "x", "}"]), macros)
    assert macros == {"\\a": (["x"], 1)}


def test_parse_def_keeps_existing_entries() -> None:
    keep = (["k"], 0)
    macros: dict[str, tuple[list[str], int]] = {"\\keep": keep}
    _parse_def(iter(["\\a", "{", "x", "}"]), macros)
    assert macros == {"\\keep": (["k"], 0), "\\a": (["x"], 0)}
    assert macros["\\keep"] is keep


def test_parse_def_counts_highest_parameter_and_reads_body() -> None:
    macros: dict[str, tuple[list[str], int]] = {}
    _parse_def(iter(["\\a", "#", "1", "#", "2", "{", "x", "#", "1", "}"]), macros)
    assert macros == {"\\a": (["x", "#", "1"], 2)}


def test_macro_recursion_error() -> None:
    with pytest.raises(MaxMacroDepthExceededError, match=r"^Maximum macro expansion depth \(100\) exceeded$") as error:
        walk(r"\def\a{\a}\a")
    assert type(error.value) is MaxMacroDepthExceededError
