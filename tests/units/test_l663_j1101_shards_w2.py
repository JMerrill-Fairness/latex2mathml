import pytest

from latex2mathml import commands
from latex2mathml.exceptions import (
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    ExtraLeftOrMissingRightError,
    InvalidNumberOfArgumentsError,
    MaxMacroDepthExceededError,
    NoAvailableTokensError,
)
from latex2mathml.walker import MAX_MACRO_DEPTH, Node, _parse_def, _parse_newcommand, _Tokens, _walk

# ---------------------------------------------------------------- _parse_newcommand (walker.py:647)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["{", "\\foo", "}", "{", "x", "}"], {"\\foo": (["x"], 0)}),
        (["{", "\\foo", "}", "[", "2", "]", "{", "x", "#", "1", "}"], {"\\foo": (["x", "#", "1"], 2)}),
        (["{", "\\foo", "}", "[", "2", "3", "]", "{", "x", "}"], {"\\foo": (["x"], 23)}),
        (["{", "\\foo", "}", "{", "}"], {"\\foo": ([], 0)}),
        (["{", "\\foo", "}", "y"], {"\\foo": (["y"], 0)}),
        (["{", "\\foo", "}", "[", "2", "]", "y"], {"\\foo": (["y"], 2)}),
        (["\\foo", "{", "x", "}"], {"\\foo": (["x"], 0)}),
        (["{", "a", "b", "}", "{", "x", "}"], {"ab": (["x"], 0)}),
        (["{", "\\foo", "}", "[", "1", "]", "{", "{", "x", "}", "}"], {"\\foo": (["{", "x", "}"], 1)}),
        (["{", "\\foo", "}", "[", "2", "]", "[", "d", "e", "]", "{", "x", "}"], {"\\foo": (["x"], 2)}),
        (["{", "\\foo", "}", "[", "2", "]", "[", "d", "]", "y"], {"\\foo": (["y"], 2)}),
    ],
)
def test_newcommand_defines_macro_from_iterator(tokens: list[str], expected: dict) -> None:
    macros: dict = {}
    _parse_newcommand(iter(tokens), macros)
    assert macros == expected


def test_newcommand_empty_or_exhausted_iterator_raises() -> None:
    macros: dict = {}
    with pytest.raises(NoAvailableTokensError) as empty:
        _parse_newcommand(iter([]), macros)
    assert empty.type is NoAvailableTokensError
    with pytest.raises(NoAvailableTokensError) as short:
        _parse_newcommand(iter(["{", "\\foo", "}"]), macros)
    assert short.type is NoAvailableTokensError
    with pytest.raises(InvalidNumberOfArgumentsError) as empty_count:
        _parse_newcommand(iter(["{", "\\foo", "}", "[", "]", "{", "x", "}"]), macros)
    assert empty_count.type is InvalidNumberOfArgumentsError
    assert len(macros) == 0


def test_newcommand_no_state_between_calls_and_input_untouched() -> None:
    source = ["{", "\\foo", "}", "{", "x", "}"]
    snapshot = list(source)
    first: dict = {}
    _parse_newcommand(iter(source), first)
    assert source == snapshot
    again: dict = {}
    _parse_newcommand(iter(source), again)
    assert again == first == {"\\foo": (["x"], 0)}
    other: dict = {}
    _parse_newcommand(iter(["{", "\\bar", "}", "{", "y", "}"]), other)
    assert other == {"\\bar": (["y"], 0)}
    assert first == {"\\foo": (["x"], 0)}


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["{"], NoAvailableTokensError),
        (["{", "}"], NoAvailableTokensError),
        (["{", "\\foo", "}", "["], InvalidNumberOfArgumentsError),
        (["{", "\\foo", "}", "[", "x", "]", "{", "}"], InvalidNumberOfArgumentsError),
        (
            ["{", "\\foo", "}", "[", "99999999999999999999", "]", "{", "x", "}"],
            {"\\foo": (["x"], 99999999999999999999)},
        ),
        (["{", "\x00", "}", "{", "\x00", "}"], {"\x00": (["\x00"], 0)}),
        (["{", "\\foo", "}", "{", "; echo injected", "}"], {"\\foo": (["; echo injected"], 0)}),
        (["{", "\\foo", "}", "{", "$(id)", "}"], {"\\foo": (["$(id)"], 0)}),
    ],
)
def test_newcommand_adversarial_tokens_documented_outcome(tokens: list[str], expected: object) -> None:
    macros: dict = {}
    outcome: object
    try:
        _parse_newcommand(iter(tokens), macros)
        outcome = macros
    except (NoAvailableTokensError, InvalidNumberOfArgumentsError) as error:
        outcome = type(error)
    assert outcome == expected


# ---------------------------------------------------------------- _parse_def (walker.py:693)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["\\foo", "#", "1", "{", "x", "}"], {"\\foo": (["x"], 1)}),
        (["\\foo", "#", "1", "#", "2", "{", "x", "#", "2", "}"], {"\\foo": (["x", "#", "2"], 2)}),
        (["\\foo", "#", "2", "{", "x", "}"], {"\\foo": (["x"], 2)}),
        (["\\foo", "#", "3", "#", "1", "{", "}"], {"\\foo": ([], 3)}),
        (["\\foo", "{", "x", "}"], {"\\foo": (["x"], 0)}),
        (["\\foo", "x", "y", "{", "z", "}"], {"\\foo": (["z"], 0)}),
        (["\\foo", "#", "x", "{", "y", "}"], {"\\foo": (["y"], 0)}),
        (["\\foo", "#", "0", "{", "x", "}"], {"\\foo": (["x"], 0)}),
        (["\\foo", "#", "9", "{", "\\bar", "#", "9", "}"], {"\\foo": (["\\bar", "#", "9"], 9)}),
        (["\\foo", "#", "1", "{", "}"], {"\\foo": ([], 1)}),
        (["\\foo"], {"\\foo": ([], 0)}),
        (["\\foo", "#"], {"\\foo": ([], 0)}),
        (["é", "#", "1", "{", "é", "}"], {"é": (["é"], 1)}),
        ([" ", "{", "\n", "}"], {" ": (["\n"], 0)}),
        (["\\foo", "#", "99999999999999999999", "{", "x", "}"], {"\\foo": (["x"], 99999999999999999999)}),
    ],
)
def test_def_defines_macro_from_iterator(tokens: list[str], expected: dict) -> None:
    macros: dict = {}
    _parse_def(iter(tokens), macros)
    assert macros == expected


def test_def_empty_iterator_raises_and_exhausted_def_is_empty_body() -> None:
    empty: dict = {}
    with pytest.raises(NoAvailableTokensError) as info:
        _parse_def(iter([]), empty)
    assert info.type is NoAvailableTokensError
    assert len(empty) == 0
    macros: dict = {}
    _parse_def(iter(["\\foo"]), macros)
    assert macros == {"\\foo": ([], 0)}


def test_def_no_state_between_calls_and_input_untouched() -> None:
    source = ["\\foo", "#", "1", "{", "x", "#", "1", "}"]
    snapshot = list(source)
    first: dict = {}
    _parse_def(iter(source), first)
    assert source == snapshot
    again: dict = {}
    _parse_def(iter(source), again)
    assert again == first == {"\\foo": (["x", "#", "1"], 1)}
    other: dict = {}
    _parse_def(iter(["\\bar", "{", "y", "}"]), other)
    assert other == {"\\bar": (["y"], 0)}
    assert first == {"\\foo": (["x", "#", "1"], 1)}


def test_def_adversarial_tokens_give_same_result_twice_and_only_documented_errors() -> None:
    cases = [
        ["#"],
        ["{"],
        ["}"],
        ["#", "#"],
        ["\\foo", "#", "#", "{", "}", "}"],
        ["\\foo", "{", "{", "{", "}"],
        ["\\foo", "#", "\x00", "{", "\x00", "}"],
        ["\\foo", "; echo injected", "{", "$(id)", "}"],
    ]
    runs = []
    for tokens in cases:
        first: dict = {}
        second: dict = {}
        _parse_def(iter(tokens), first)
        _parse_def(iter(tokens), second)
        runs.append((first, second))
    assert all(first == second for first, second in runs)
    assert all(nargs >= 0 for first, _second in runs for _body, nargs in first.values())


# ---------------------------------------------------------------- _walk, group A (walker.py:44)


@pytest.mark.parametrize("token", ["", " ", "\n", "\r\n", "\x00", "é", "é", "⁠", "\"' ; -- x", "<b>"])
def test_walk_keeps_string_tokens_as_given(token: str) -> None:
    assert _walk(_Tokens([token])) == [Node(token=token)]
    assert _walk(_Tokens(["a", token, "b"])) == [Node(token="a"), Node(token=token), Node(token="b")]


def test_walk_terminator_and_limit_when_omitted_are_none_and_zero() -> None:
    assert _walk(_Tokens(["}"])) == [Node(token="}")]
    assert _walk(_Tokens(["x"]), terminator=None) == [Node(token="x")]
    assert _walk(_Tokens(["x"])) == [Node(token="x")]
    assert _walk(_Tokens(["a", "b", "c"])) == [Node(token="a"), Node(token="b"), Node(token="c")]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (0, ["a", "b", "c", "d"]),
        (1, ["a"]),
        (2, ["a", "b"]),
        (3, ["a", "b", "c"]),
        (4, ["a", "b", "c", "d"]),
    ],
)
def test_walk_limit_stops_at_exact_count(limit: int, expected: list[str]) -> None:
    assert _walk(_Tokens(["a", "b", "c", "d"]), limit=limit) == [Node(token=t) for t in expected]


@pytest.mark.parametrize(
    ("block", "modifier"),
    [(True, commands.LIMITS), (False, None)],
)
def test_walk_block_flag_decides_limits_on_summation(block: bool, modifier: str | None) -> None:
    result = _walk(_Tokens([commands.SUMMATION, "_", "1"]), block=block)
    assert len(result) == 1
    assert result[0].token == "_"
    assert result[0].modifier == modifier


def test_walk_limit_and_depth_both_int_at_macro_depth_boundary() -> None:
    macros = {"\\foo": (["x"], 0)}
    assert _walk(_Tokens(["\\foo"], depth=MAX_MACRO_DEPTH - 1), macros=macros, limit=1) == [Node(token="x")]
    with pytest.raises(MaxMacroDepthExceededError):
        _walk(_Tokens(["\\foo"], depth=MAX_MACRO_DEPTH), macros=macros, limit=1)


@pytest.mark.parametrize(
    ("terminator", "limit", "block", "macros", "depth", "tokens", "expected"),
    [
        (None, 0, True, None, 0, [], "raise"),
        (None, 0, True, None, 0, ["x"], [Node(token="x")]),
        (None, 1, True, None, 0, [], "raise"),
        (None, 1, False, {"\\foo": (["x"], 0)}, 99, ["x"], [Node(token="x")]),
        (None, 2, True, {"\\foo": (["x"], 0)}, 0, ["x", "}", "y"], [Node(token="x"), Node(token="}")]),
        (commands.RIGHT, 0, True, {"\\foo": (["x"], 0)}, 0, [], "raise"),
        (commands.RIGHT, 0, False, None, 99, ["x", "}", "y"], [Node(token="x"), Node(token="}"), Node(token="y")]),
        (commands.RIGHT, 1, True, None, 0, ["x"], [Node(token="x")]),
        (commands.RIGHT, 2, False, None, 0, [], "raise"),
        ("}", 0, True, {"\\foo": (["x"], 0)}, 99, [], "raise"),
        ("}", 1, False, None, 0, ["x", "}", "y"], [Node(token="x")]),
        ("}", 2, True, None, 99, ["x"], [Node(token="x")]),
    ],
)
def test_walk_factor_combinations_pairwise(
    terminator: str | None,
    limit: int,
    block: bool,
    macros: dict | None,
    depth: int,
    tokens: list[str],
    expected: list | str,
) -> None:
    result: object
    try:
        result = _walk(_Tokens(tokens, depth=depth), terminator=terminator, limit=limit, block=block, macros=macros)
    except NoAvailableTokensError:
        result = "raise"
    assert result == expected


# ---------------------------------------------------------------- _walk, group B (walker.py:44)


@pytest.mark.parametrize(
    ("tokens", "terminator", "expected"),
    [
        (["}", "a"], "}", [Node(token="}")]),
        (["a", "}", "b"], "}", [Node(token="a"), Node(token="}")]),
        (["a", "b", "}"], "}", [Node(token="a"), Node(token="b"), Node(token="}")]),
        (["a", "b"], "}", [Node(token="a"), Node(token="b")]),
        (["a"], None, [Node(token="a")]),
        (["a", "b"], None, [Node(token="a"), Node(token="b")]),
    ],
)
def test_walk_loop_first_middle_last_and_no_terminator(
    tokens: list[str], terminator: str | None, expected: list[Node]
) -> None:
    assert _walk(_Tokens(tokens), terminator=terminator) == expected


def test_walk_loop_counts_zero_one_and_two_tokens() -> None:
    outcome: object
    try:
        outcome = _walk(_Tokens([]))
    except NoAvailableTokensError as error:
        outcome = error.__class__
    assert outcome is NoAvailableTokensError
    assert _walk(_Tokens(["a"])) == [Node(token="a")]
    assert _walk(_Tokens(["a", "b"])) == [Node(token="a"), Node(token="b")]


def test_walk_loop_zero_tokens_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        _walk(_Tokens([]))
    assert info.type is NoAvailableTokensError


def test_walk_empty_macro_expansion_at_end_of_left_is_missing_right() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError):
        _walk(_Tokens(["\\left", "(", "\\foo"]), macros={"\\foo": ([], 0)})
    with pytest.raises(ExtraLeftOrMissingRightError):
        _walk(_Tokens(["\\left", "(", "x"]))
    left = _walk(_Tokens(["\\left", "(", "x", "\\right", ")"]))
    assert left[0].children == (Node(token="x"), Node(token="\\right", delimiter=")"))


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["x", "^", "1"], 1),
        (["x", "^", commands.PRIME, "^", "2"], 1),
        (["x", "^", "1", "^", "2"], DoubleSuperscriptsError),
        (["x", "_", "1", "_", "2"], DoubleSubscriptsError),
    ],
)
def test_walk_double_script_boundary(tokens: list[str], expected: object) -> None:
    outcome: object
    try:
        outcome = len(_walk(_Tokens(tokens)))
    except (DoubleSuperscriptsError, DoubleSubscriptsError) as error:
        outcome = type(error)
    assert outcome == expected


def test_walk_limit_inside_macro_expansion_is_remaining_count() -> None:
    macros = {"\\foo": (["b", "c"], 0)}
    tokens = _Tokens(["a", "\\foo", "z"])
    assert _walk(tokens, macros=macros, limit=3) == [Node(token="a"), Node(token="b"), Node(token="c")]
    assert list(tokens) == ["z"]
    assert _walk(_Tokens(["a", "\\foo", "z"]), macros=macros, limit=0) == [
        Node(token="a"),
        Node(token="b"),
        Node(token="c"),
        Node(token="z"),
    ]


@pytest.mark.parametrize(
    ("tokens", "terminator", "expected"),
    [
        (["x"], "}", [Node(token="x")]),
        (["x"], None, [Node(token="x")]),
        (["\\middle", "|"], commands.RIGHT, [Node(token="\\middle", text="|")]),
        (["\\right", ")"], commands.RIGHT, [Node(token="\\right", delimiter=")")]),
    ],
)
def test_walk_right_and_middle_guard_accepts(tokens: list[str], terminator: str | None, expected: list[Node]) -> None:
    assert _walk(_Tokens(tokens), terminator=terminator) == expected


@pytest.mark.parametrize(
    ("tokens", "terminator"),
    [
        (["\\right"], None),
        (["\\right", ")"], commands.CLOSING_BRACE),
        (["\\middle", "|"], None),
        (["\\middle", "|"], commands.CLOSING_BRACE),
    ],
)
def test_walk_right_or_middle_without_left_raises(tokens: list[str], terminator: str | None) -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as info:
        _walk(_Tokens(tokens), terminator=terminator)
    assert info.type is ExtraLeftOrMissingRightError


def test_walk_omitted_macros_argument_is_fresh_per_call() -> None:
    macros: dict = {}
    _walk(_Tokens(["\\newcommand", "{", "\\foo", "}", "{", "x", "}", "\\foo"]), macros=macros)
    assert macros == {"\\foo": (["x"], 0)}
    assert _walk(_Tokens(["\\foo"])) == [Node(token="\\foo")]


def test_walk_macro_lookup_is_membership_not_substring() -> None:
    macros = {"\\foo": (["x"], 0)}
    assert _walk(_Tokens(["\\foo", "\\baz"]), macros=macros) == [Node(token="x"), Node(token="\\baz")]
    assert _walk(_Tokens(["\\fo", "\\foob"]), macros=macros) == [Node(token="\\fo"), Node(token="\\foob")]
