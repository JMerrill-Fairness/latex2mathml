import pytest

from latex2mathml import commands
from latex2mathml.exceptions import (
    DoubleSuperscriptsError,
    ExtraLeftOrMissingRightError,
    LimitsMustFollowMathOperatorError,
    MissingSuperScriptOrSubscriptError,
    NoAvailableTokensError,
    NumeratorNotFoundError,
)
from latex2mathml.walker import CELL_BOUNDARIES, Node, _Tokens, _walk, walk

MACRO_X = {"\\X": (["x"], 0)}
COLOR_RED = {"mathcolor": "red"}


def test_limits_with_no_base_operator_raises_limits_error() -> None:
    with pytest.raises(LimitsMustFollowMathOperatorError) as excinfo:
        walk(r"\limits^2")
    assert type(excinfo.value) is LimitsMustFollowMathOperatorError


def test_omitted_stops_is_empty_so_no_boundary_ends_the_walk() -> None:
    assert _walk.__defaults__ == (None, 0, False, None, ())
    assert _walk(_Tokens(["a", "&", "b"])) == [Node(token="a"), Node(token="&"), Node(token="b")]
    assert _walk(_Tokens(["a", "&", "b"])) == [Node(token="a"), Node(token="&"), Node(token="b")]
    assert _walk(_Tokens([commands.DOUBLEBACKSLASH, "c"])) == [Node(token=commands.DOUBLEBACKSLASH), Node(token="c")]


def test_omitted_stops_keeps_one_two_and_three_tokens_in_order() -> None:
    assert _walk(_Tokens(["a"])) == [Node(token="a")]
    assert _walk(_Tokens(["a", "&"])) == [Node(token="a"), Node(token="&")]
    assert _walk(_Tokens(["&", "a", "&"])) == [Node(token="&"), Node(token="a"), Node(token="&")]


def test_omitted_stops_keeps_text_tokens_as_their_own_nodes() -> None:
    tokens = ["", " ", "\n", "\r\n", "\x00", "é", "⁠"]
    assert _walk(_Tokens(tokens)) == [Node(token=t) for t in tokens]


def test_empty_left_operand_is_taken_only_when_the_cell_has_none() -> None:
    assert _walk(_Tokens(["a", "^", "2"])) == [
        Node(token=commands.SUPERSCRIPT, children=(Node(token="a"), Node(token="2")))
    ]
    assert _walk(_Tokens(["a", "&", "^", "2"])) == [
        Node(token="a"),
        Node(token="&"),
        Node(token=commands.SUPERSCRIPT, children=(Node(token=""), Node(token="2"))),
    ]


def test_color_argument_expands_macros_in_its_group() -> None:
    assert walk(r"\def\X{x}\color{red}\X") == [
        Node(token=commands.COLOR, children=(Node(token="x"),), attributes=COLOR_RED),
    ]
    assert walk(r"\color{red}x&y") == [
        Node(token=commands.COLOR, children=(Node(token="x"),), attributes=COLOR_RED),
        Node(token="&"),
        Node(token="y"),
    ]
    assert _walk(_Tokens([commands.COLOR, "red", "x", "}", "y"]), terminator="}") == [
        Node(token=commands.COLOR, children=(Node(token="x"),), attributes=COLOR_RED),
        Node(token="}"),
    ]


def test_left_group_expands_macros_and_closes_on_its_right() -> None:
    assert walk(r"\def\X{x}\left(\X\right)") == [
        Node(
            token=commands.LEFT,
            children=(Node(token="x"), Node(token=commands.RIGHT, delimiter=")")),
            delimiter="(",
        )
    ]


def test_fraction_with_no_numerator_raises_and_with_one_builds() -> None:
    with pytest.raises(NumeratorNotFoundError) as excinfo:
        walk(r"\over 2")
    assert type(excinfo.value) is NumeratorNotFoundError
    with pytest.raises(NumeratorNotFoundError):
        walk("a&\\over 2")
    assert walk(r"x\over 2") == [Node(token=commands.FRAC, children=(Node(token="x"), Node(token="2")))]


def test_color_sibling_needs_children_and_a_closing_boundary() -> None:
    assert walk(r"\color{red}x&y") == [
        Node(token=commands.COLOR, children=(Node(token="x"),), attributes=COLOR_RED),
        Node(token="&"),
        Node(token="y"),
    ]
    assert walk(r"\color{red}x y") == [
        Node(token=commands.COLOR, children=(Node(token="x"), Node(token="y")), attributes=COLOR_RED),
    ]
    assert walk(r"\color{red}\newcommand{\Q}{q}") == [
        Node(token=commands.COLOR, children=(), attributes=COLOR_RED),
    ]


def test_stops_match_whole_tokens_only() -> None:
    assert _walk(_Tokens(["&&", "a&", "&"]), stops=("&",)) == [
        Node(token="&&"),
        Node(token="a&"),
        Node(token="&"),
    ]
    assert _walk(_Tokens(["&", "a"]), stops=("&",)) == [Node(token="&")]
    assert _walk(_Tokens(["\\leftarrow", "x"]), stops=("\\left",)) == [
        Node(token="\\leftarrow"),
        Node(token="x"),
    ]


def test_right_outside_a_left_group_raises_extra_left_or_missing_right() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as excinfo:
        walk(r"x\right)")
    assert type(excinfo.value) is ExtraLeftOrMissingRightError


def test_missing_script_operand_is_wrapped_but_other_errors_pass_through() -> None:
    with pytest.raises(MissingSuperScriptOrSubscriptError) as excinfo:
        walk("x^")
    assert type(excinfo.value) is MissingSuperScriptOrSubscriptError
    with pytest.raises(ExtraLeftOrMissingRightError) as excinfo_right:
        walk(r"x^\right)")
    assert type(excinfo_right.value) is ExtraLeftOrMissingRightError


def test_walk_gives_the_same_nodes_on_a_second_call_and_no_macro_leaks() -> None:
    assert walk("ab") == [Node(token="a"), Node(token="b")]
    assert walk("ab") == [Node(token="a"), Node(token="b")]
    assert walk(r"\def\X{x}\X") == [Node(token="x")]
    assert walk(r"\X") == [Node(token="\\X")]


def test_walk_returns_a_plain_list_of_nodes_with_every_field_pinned() -> None:
    result = _walk(_Tokens(["a"]))
    assert type(result) is list
    assert type(result[0]) is Node
    assert result[0]._asdict() == {
        "token": "a",
        "children": None,
        "delimiter": None,
        "alignment": None,
        "text": None,
        "attributes": None,
        "modifier": None,
    }
    assert _walk(_Tokens(["{", "a", "}"])) == [Node(token=commands.BRACES, children=(Node(token="a"),))]


def test_walk_takes_tokens_from_the_iterator_it_is_given() -> None:
    tokens = _Tokens(["a", "b", "c"])
    assert _walk(tokens, limit=2) == [Node(token="a"), Node(token="b")]
    assert list(tokens) == ["c"]
    with pytest.raises(NoAvailableTokensError) as excinfo:
        _walk(_Tokens([]))
    assert type(excinfo.value) is NoAvailableTokensError


def test_walk_keeps_quotes_markup_and_format_characters_as_ordinary_text() -> None:
    tokens = ['"', "<b>", "; echo injected", "‮", "​"]
    assert _walk(_Tokens(tokens)) == [Node(token=t) for t in tokens]


def test_omitted_terminator_is_none_and_matches_no_token() -> None:
    assert _walk(_Tokens(["a", "}", "b"])) == [Node(token="a"), Node(token="}"), Node(token="b")]
    assert _walk(_Tokens(["a"]), terminator=None) == [Node(token="a")]


def test_omitted_arguments_are_not_shared_between_calls() -> None:
    assert _walk.__defaults__ == (None, 0, False, None, ())
    first = _walk(_Tokens(["a"]))
    first.append(Node(token="z"))
    assert first == [Node(token="a"), Node(token="z")]
    assert _walk(_Tokens(["a"])) == [Node(token="a")]


def test_omitted_limit_is_zero_and_takes_every_token() -> None:
    assert _walk(_Tokens(["a", "b", "c"])) == [Node(token="a"), Node(token="b"), Node(token="c")]
    assert _walk(_Tokens(["a", "b", "c"]), limit=0) == [Node(token="a"), Node(token="b"), Node(token="c")]


def test_omitted_block_is_false_and_leaves_a_summation_script_unlimited() -> None:
    base = [Node(token=commands.SUMMATION), Node(token="2")]
    assert _walk(_Tokens([commands.SUMMATION, "^", "2"])) == [
        Node(token=commands.SUPERSCRIPT, children=tuple(base)),
    ]
    assert _walk(_Tokens([commands.SUMMATION, "^", "2"]), block=True) == [
        Node(token=commands.SUPERSCRIPT, children=tuple(base), modifier=commands.LIMITS),
    ]


def test_macro_dict_is_the_store_and_an_empty_dict_has_nothing() -> None:
    macros: dict[str, tuple[list[str], int]] = {}
    assert _walk(_Tokens(["\\Q"]), macros=macros) == [Node(token="\\Q")]
    assert _walk(_Tokens([commands.NEWCOMMAND, "{", "\\Q", "}", "{", "q", "}", "a"]), macros=macros) == [
        Node(token="a")
    ]
    assert macros == {"\\Q": (["q"], 0)}
    assert _walk(_Tokens(["\\Q"]), macros=macros) == [Node(token="q")]


def test_limit_and_depth_are_separate_arguments() -> None:
    assert _walk(_Tokens(["a", "b", "c"]), limit=2) == [Node(token="a"), Node(token="b")]
    assert _walk(_Tokens(["a", "b", "c"], depth=2)) == [Node(token="a"), Node(token="b"), Node(token="c")]


@pytest.mark.parametrize(
    ("tokens", "terminator", "limit", "block", "macros", "depth", "stops", "expected"),
    [
        pytest.param(
            ["a", "b"],
            None,
            0,
            False,
            None,
            0,
            (),
            [Node(token="a"), Node(token="b")],
            id="none-zero-false-none-zero-empty",
        ),
        pytest.param(
            ["a", "&", "b"],
            None,
            0,
            False,
            None,
            0,
            CELL_BOUNDARIES,
            [Node(token="a"), Node(token="&")],
            id="none-zero-false-none-zero-boundary",
        ),
        pytest.param(
            ["\\X", "&", "b"],
            None,
            1,
            True,
            MACRO_X,
            1,
            CELL_BOUNDARIES,
            [Node(token="x")],
            id="none-one-true-defined-one-boundary",
        ),
        pytest.param(
            ["\\X", "b", "&"],
            None,
            2,
            False,
            MACRO_X,
            0,
            CELL_BOUNDARIES,
            [Node(token="x"), Node(token="b")],
            id="none-two-false-defined-zero-boundary",
        ),
        pytest.param(
            ["\\X", "}", "c"],
            "}",
            0,
            False,
            MACRO_X,
            0,
            (),
            [Node(token="x"), Node(token="}")],
            id="close_brace-zero-false-defined-zero-empty",
        ),
        pytest.param(
            [commands.SUMMATION, "^", "2", "}"],
            "}",
            0,
            True,
            None,
            1,
            (),
            [
                Node(
                    token=commands.SUPERSCRIPT,
                    children=(Node(token=commands.SUMMATION), Node(token="2")),
                    modifier=commands.LIMITS,
                ),
                Node(token="}"),
            ],
            id="close_brace-zero-true-none-one-empty",
        ),
        pytest.param(
            ["a", "}", "b"],
            "}",
            1,
            False,
            None,
            0,
            CELL_BOUNDARIES,
            [Node(token="a")],
            id="close_brace-one-false-none-zero-boundary",
        ),
        pytest.param(
            ["a", "b", "}"],
            "}",
            2,
            True,
            None,
            0,
            (),
            [Node(token="a"), Node(token="b")],
            id="close_brace-two-true-none-zero-empty",
        ),
        pytest.param(
            ["\\X", commands.RIGHT, ")"],
            commands.RIGHT,
            0,
            False,
            MACRO_X,
            1,
            (),
            [Node(token="x"), Node(token=commands.RIGHT, delimiter=")")],
            id="right-zero-false-defined-one-empty",
        ),
        pytest.param(
            ["a", commands.RIGHT, ")"],
            commands.RIGHT,
            1,
            True,
            None,
            0,
            (),
            [Node(token="a")],
            id="right-one-true-none-zero-empty",
        ),
        pytest.param(
            ["a", "b", commands.RIGHT, ")"],
            commands.RIGHT,
            2,
            False,
            None,
            1,
            CELL_BOUNDARIES,
            [Node(token="a"), Node(token="b")],
            id="right-two-false-none-one-boundary",
        ),
    ],
)
def test_walk_pairwise_parameter_combinations(
    tokens: list[str],
    terminator: str | None,
    limit: int,
    block: bool,
    macros: dict[str, tuple[list[str], int]] | None,
    depth: int,
    stops: tuple[str, ...],
    expected: list[Node],
) -> None:
    assert (
        _walk(_Tokens(tokens, depth=depth), terminator=terminator, limit=limit, block=block, macros=macros, stops=stops)
        == expected
    )


def test_loop_over_zero_one_and_two_tokens() -> None:
    with pytest.raises(NoAvailableTokensError) as excinfo:
        _walk(_Tokens([]))
    assert type(excinfo.value) is NoAvailableTokensError
    assert _walk(_Tokens(["a"])) == [Node(token="a")]
    assert _walk(_Tokens(["a", "b"])) == [Node(token="a"), Node(token="b")]


def test_right_terminator_takes_the_delimiter_after_it() -> None:
    assert _walk(_Tokens(["a", commands.RIGHT, ")"]), terminator=commands.RIGHT) == [
        Node(token="a"),
        Node(token=commands.RIGHT, delimiter=")"),
    ]
    assert _walk(_Tokens([commands.RIGHT, "("]), terminator=commands.RIGHT) == [
        Node(token=commands.RIGHT, delimiter="("),
    ]


def test_left_group_without_nodes_or_without_its_right_raises() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as excinfo:
        walk(r"\left(x")
    assert type(excinfo.value) is ExtraLeftOrMissingRightError
    with pytest.raises(ExtraLeftOrMissingRightError) as excinfo_empty:
        walk(r"\left(\newcommand{\Q}{q}")
    assert type(excinfo_empty.value) is ExtraLeftOrMissingRightError


def test_double_superscript_needs_a_second_child_that_is_not_a_prime() -> None:
    with pytest.raises(DoubleSuperscriptsError) as excinfo:
        walk("x^2^3")
    assert type(excinfo.value) is DoubleSuperscriptsError
    assert walk(r"\frac12^3") == [
        Node(
            token=commands.SUPERSCRIPT,
            children=(Node(token=commands.FRAC, children=(Node(token="1"), Node(token="2"))), Node(token="3")),
        )
    ]
    assert walk("x'^3") == [
        Node(
            token=commands.SUPERSCRIPT,
            children=(
                Node(token="x"),
                Node(token=commands.BRACES, children=(Node(token=commands.PRIME), Node(token="3"))),
            ),
        )
    ]


def test_middle_and_right_outside_their_group_each_decide_on_their_own() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as excinfo:
        walk(r"x\middle|")
    assert type(excinfo.value) is ExtraLeftOrMissingRightError
    assert _walk(_Tokens([commands.MIDDLE, "|", "x"]), terminator=commands.RIGHT) == [
        Node(token=commands.MIDDLE, text="|"),
        Node(token="x"),
    ]


def test_macro_definition_is_written_through_the_dict_passed_and_not_shared_when_omitted() -> None:
    macros: dict[str, tuple[list[str], int]] = {}
    _walk(_Tokens([commands.NEWCOMMAND, "{", "\\Q", "}", "{", "q", "}"]), macros=macros)
    assert macros == {"\\Q": (["q"], 0)}
    assert walk(r"\Q") == [Node(token="\\Q")]


def test_fraction_delimiter_drops_the_backslash_of_each_name() -> None:
    assert walk(r"a\abovewithdelims\lbrack\rbrack 1 2") == [
        Node(
            token=commands.FRAC,
            children=(Node(token="a"), Node(token="2")),
            attributes={"linethickness": "1"},
            delimiter="lbrackrbrack",
        )
    ]
