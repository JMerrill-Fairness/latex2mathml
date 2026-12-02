import pytest

from latex2mathml import commands
from latex2mathml.exceptions import (
    ExtraLeftOrMissingRightError,
    InvalidStyleForGenfracError,
    MaxMacroDepthExceededError,
    MaxMacroExpansionsExceededError,
    NoAvailableTokensError,
)
from latex2mathml.walker import Node, _get_style, _Tokens, _walk, walk


def test_walk_pins_every_field_and_is_stateless_across_calls() -> None:
    expected = [Node(token="x")]
    assert walk("x") == expected
    assert walk("x")[0]._asdict() == {
        "token": "x",
        "children": None,
        "delimiter": None,
        "alignment": None,
        "text": None,
        "attributes": None,
        "modifier": None,
    }
    assert walk("x") == expected
    assert walk("y") == [Node(token="y")]
    assert walk("x") == expected
    assert walk(r"\newcommand{\a}{q}\a") == [Node(token="q")]
    assert walk(r"\a") == [Node(token="\\a")]
    assert walk(r"\a", macros=None) == [Node(token="\\a")]
    assert walk(r"\a", macros={}) == [Node(token="\\a")]
    assert walk(r"\a", macros={"\\a": (["q"], 0)}) == [Node(token="q")]


def test_walk_display_inline_is_the_unset_choice_and_block_takes_the_other() -> None:
    choice = r"\mathchoice{a}{b}{c}{d}"
    assert walk(choice) == [Node(token="b")]
    assert walk(choice, display="inline") == [Node(token="b")]
    assert walk(choice, display="block") == [Node(token="a")]


def test_walk_counts_tokens_exactly_and_empty_input_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as info:
        walk("")
    assert type(info.value) is NoAvailableTokensError
    with pytest.raises(NoAvailableTokensError):
        walk(" ")
    assert walk("x") == [Node(token="x")]
    assert walk("xy") == [Node(token="x"), Node(token="y")]
    assert walk("xyz") == [Node(token="x"), Node(token="y"), Node(token="z")]


def test_walk_macro_argument_is_the_dict_the_caller_passed() -> None:
    assert walk(r"\a", macros={"\\a": (["q"], 0)}) == [Node(token="q")]
    assert walk(r"\a", macros={"\\a": (["q"], 0)}, display="block") == [Node(token="q")]
    assert walk(r"\a", macros={"\\b": (["q"], 0)}) == [Node(token="\\a")]


def test_walk_loop_visits_each_token_once_for_zero_one_two_three() -> None:
    assert _walk(_Tokens(["x"])) == [Node(token="x")]
    assert _walk(_Tokens(["x", "y"])) == [Node(token="x"), Node(token="y")]
    assert _walk(_Tokens(["x", "y", "z"])) == [Node(token="x"), Node(token="y"), Node(token="z")]
    with pytest.raises(NoAvailableTokensError) as info:
        _walk(_Tokens([]))
    assert type(info.value) is NoAvailableTokensError


def test_walk_stray_right_or_middle_raises_exact_type() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as info:
        walk(r"\right)")
    assert type(info.value) is ExtraLeftOrMissingRightError
    with pytest.raises(ExtraLeftOrMissingRightError) as middle:
        walk(r"\middle|")
    assert type(middle.value) is ExtraLeftOrMissingRightError


def test_walk_left_group_passes_macros_and_ends_at_right() -> None:
    assert walk(r"\left( \a \right)", macros={"\\a": (["q"], 0)}) == [
        Node(
            token="\\left",
            children=(Node(token="q"), Node(token="\\right", delimiter=")")),
            delimiter="(",
        )
    ]
    assert walk(r"\left( x \right)")[0].children == (Node(token="x"), Node(token="\\right", delimiter=")"))
    nested = walk(r"\left( \left( x \right) \right)")
    assert nested == [
        Node(
            token="\\left",
            children=(
                Node(
                    token="\\left",
                    children=(Node(token="x"), Node(token="\\right", delimiter=")")),
                    delimiter="(",
                ),
                Node(token="\\right", delimiter=")"),
            ),
            delimiter="(",
        )
    ]


def test_walk_superscript_takes_exactly_one_argument_and_macros_apply() -> None:
    assert walk("x^23") == [
        Node(token="^", children=(Node(token="x"), Node(token="2"))),
        Node(token="3"),
    ]
    assert walk("x^\\a", macros={"\\a": (["q"], 0)}) == [
        Node(token="^", children=(Node(token="x"), Node(token="q"))),
    ]
    assert _walk(_Tokens(["^", "2"])) == [
        Node(token="^", children=(Node(token=""), Node(token="2"))),
    ]


def test_walk_superscript_at_cell_start_takes_empty_operand_not_the_boundary() -> None:
    assert _walk(_Tokens(["x", "&", "^", "2"])) == [
        Node(token="x"),
        Node(token="&"),
        Node(token="^", children=(Node(token=""), Node(token="2"))),
    ]
    assert _walk(_Tokens(["x", "^", "2"])) == [
        Node(token="^", children=(Node(token="x"), Node(token="2"))),
    ]


def test_walk_superscript_inside_left_group_takes_right_as_its_argument() -> None:
    assert walk(r"\left( x^\right) \right)") == [
        Node(
            token="\\left",
            children=(
                Node(token="^", children=(Node(token="x"), Node(token="\\right", delimiter=")"))),
                Node(token="\\right", delimiter=")"),
            ),
            delimiter="(",
        )
    ]


def test_tokens_init_fresh_state_and_declared_values_are_used() -> None:
    first = _Tokens(["a"])
    second = _Tokens(["b"])
    assert first._pushed is not second._pushed
    assert list(first) == ["a"]
    assert list(second) == ["b"]
    assert first.depth == 0
    assert first.expand() == 1
    assert first._root._expansions == 1
    assert second.expand() == 1
    root = _Tokens([])
    child = _Tokens([], parent=root)
    assert child.depth == 0
    assert child.expand() == 1
    assert root._expansions == 1
    assert _Tokens([], depth=3).expand() == 4
    assert _Tokens([], depth=-1).expand() == 0


def test_tokens_init_accepts_iterators_and_keeps_odd_strings() -> None:
    assert list(_Tokens(iter(["a", "b"]))) == ["a", "b"]
    assert list(_Tokens(["a", "b"])) == ["a", "b"]
    assert list(_Tokens(["", " ", "\n", "\r\n", "\0"])) == ["", " ", "\n", "\r\n", "\0"]


def test_push_is_last_in_first_out_and_records_depth_per_token() -> None:
    stack = _Tokens([])
    stack.push([], 0)
    with pytest.raises(StopIteration):
        next(stack)
    stack.push(["a"], 1)
    assert next(stack) == "a"
    assert stack.depth == 1
    stack.push(["a", "b", "c"], 2)
    assert next(stack) == "a"
    assert stack.depth == 2
    assert next(stack) == "b"
    assert stack.depth == 2
    assert next(stack) == "c"
    stack.push(["d"], 5)
    stack.push(["e", "f"], 7)
    assert next(stack) == "e"
    assert stack.depth == 7
    assert next(stack) == "f"
    assert next(stack) == "d"
    assert stack.depth == 5
    with pytest.raises(StopIteration):
        next(stack)


def test_push_copies_its_argument_and_handles_odd_strings() -> None:
    source = ["a", "\0"]
    stack = _Tokens([])
    stack.push(source, -1)
    source.append("z")
    source[0] = "q"
    assert list(stack) == ["a", "\0"]
    stack.push(["", " ", "\n"], 0)
    assert list(stack) == ["", " ", "\n"]


def test_expand_depth_limit_is_exact_and_typed() -> None:
    assert _Tokens(["a"], depth=99).expand() == 100
    with pytest.raises(MaxMacroDepthExceededError, match=r"Maximum macro expansion depth \(100\) exceeded") as info:
        _Tokens(["a"], depth=100).expand()
    assert type(info.value) is MaxMacroDepthExceededError
    with pytest.raises(MaxMacroDepthExceededError):
        _Tokens(["a"], depth=101).expand()


def test_expand_counts_are_per_formula_and_stateless_per_call() -> None:
    root = _Tokens([])
    assert root.expand() == 1
    assert root.expand() == 1
    child = _Tokens([], parent=root)
    assert child.expand() == 1
    assert _Tokens([]).expand() == 1
    counted = _Tokens([])
    for _ in range(1000):
        counted.expand()
    assert counted._root._expansions == 1000
    with pytest.raises(MaxMacroExpansionsExceededError) as info:
        counted.expand()
    assert type(info.value) is MaxMacroExpansionsExceededError
    assert counted._root._expansions == 1001


def test_get_style_reads_braces_only_with_children_and_raises_on_unknown() -> None:
    assert _get_style(Node(token="0")) == commands.DISPLAYSTYLE
    assert _get_style(Node(token="1")) == commands.TEXTSTYLE
    assert _get_style(Node(token="2")) == commands.SCRIPTSTYLE
    assert _get_style(Node(token="3")) == commands.SCRIPTSCRIPTSTYLE
    braces = Node(token=commands.BRACES, children=(Node(token="0"),))
    assert _get_style(braces) == commands.DISPLAYSTYLE
    again = _get_style(braces)
    assert again == commands.DISPLAYSTYLE
    assert _get_style(Node(token="2", children=(Node(token="0"),))) == commands.SCRIPTSTYLE
    with pytest.raises(InvalidStyleForGenfracError) as info:
        _get_style(Node(token=commands.BRACES, children=()))
    assert type(info.value) is InvalidStyleForGenfracError
    with pytest.raises(InvalidStyleForGenfracError):
        _get_style(Node(token="4"))
