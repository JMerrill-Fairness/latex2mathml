import copy
from collections.abc import Iterator
from typing import Optional, cast

import pytest

from latex2mathml.exceptions import (
    MaxMacroDepthExceededError,
    MissingEndError,
    NoAvailableTokensError,
)
from latex2mathml.tokenizer import tokenize
from latex2mathml.walker import (
    Node,
    _arguments,
    _get_environment_node,
    _Tokens,
    _walk,
)


def test_check_macro_depth_raises_exact_error_and_message_at_limit() -> None:
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _Tokens((), depth=100).expand()
    assert type(info.value) is MaxMacroDepthExceededError
    assert str(info.value) == "Maximum macro expansion depth (100) exceeded"


@pytest.mark.parametrize("depth", [100, 101, 2**63])
def test_check_macro_depth_limit_is_exactly_one_hundred_and_has_no_state(depth: int) -> None:
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _Tokens((), depth=depth).expand()
    assert type(info.value) is MaxMacroDepthExceededError
    assert str(info.value) == "Maximum macro expansion depth (100) exceeded"


def test_arguments_omitted_depth_is_zero_and_calls_are_independent() -> None:
    assert _Tokens(["a"]).depth == 0
    assert _arguments(_Tokens(["a"]), 1, None, {}) == (Node(token="a"),)
    assert _arguments(_Tokens(["b"]), 1, None, {}) == (Node(token="b"),)


def test_arguments_count_and_depth_are_not_swapped() -> None:
    assert _arguments(_Tokens(["a", "b", "c"], depth=1), 2, None, {}) == (Node(token="a"), Node(token="b"))
    assert _arguments(_Tokens(["a", "b", "c"], depth=2), 1, None, {}) == (Node(token="a"),)
    with pytest.raises(NoAvailableTokensError) as info:
        _arguments(_Tokens(["a"]), 2, None, {})
    assert type(info.value) is NoAvailableTokensError


def test_walk_subscript_on_empty_group_uses_empty_left_operand() -> None:
    assert _walk(_Tokens(["^", "2"])) == [Node(token="^", children=(Node(token=""), Node(token="2")))]


def test_get_environment_node_omitted_arguments_are_declared_and_not_shared() -> None:
    assert _get_environment_node.__defaults__ == (None, False)
    first = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]))
    second = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]))
    assert first == second == Node(token="\\matrix", children=(Node(token="a"),), alignment="")


def test_get_environment_node_macro_depth_limit_is_one_level_past() -> None:
    macros = {"\\begin{foo}": (["\\a"], 0), "\\a": (["x"], 0)}
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"], depth=99), macros=macros)
    assert type(info.value) is MaxMacroDepthExceededError
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"], depth=98), macros=macros) == Node(
        token="{}", children=(Node(token="x"), Node(token="a"))
    )


def test_get_environment_node_unterminated_macro_raises_missing_end() -> None:
    with pytest.raises(MissingEndError) as info:
        _get_environment_node("\\begin{foo}", _Tokens(["a"]), macros={"\\begin{foo}": (["x"], 0)})
    assert type(info.value) is MissingEndError


def test_get_environment_node_repeat_calls_do_not_carry_state() -> None:
    first = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]))
    second = _get_environment_node("\\begin{matrix}", _Tokens(["b", "c", "\\end{matrix}"]))
    assert first == Node(token="\\matrix", children=(Node(token="a"),), alignment="")
    assert second == Node(token="\\matrix", children=(Node(token="b"), Node(token="c")), alignment="")
    assert _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"])) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment=""
    )


def test_get_environment_node_keeps_environment_name_text() -> None:
    assert _get_environment_node("\\begin{ ma trix}", _Tokens(["a", "\\end{ ma trix}"])) == Node(
        token="\\ ma trix", children=(Node(token="a"),), alignment=""
    )
    assert _get_environment_node("\\begin{m\u00e4trix}", _Tokens(["a", "\\end{m\u00e4trix}"])) == Node(
        token="\\m\u00e4trix", children=(Node(token="a"),), alignment=""
    )
    assert _get_environment_node("\\begin{'; -- x}", _Tokens(["a", "\\end{'; -- x}"])) == Node(
        token="\\'; -- x", children=(Node(token="a"),), alignment=""
    )


def test_get_environment_node_iterator_is_consumed_lazily_and_empty_raises() -> None:
    with pytest.raises(NoAvailableTokensError) as empty_info:
        _get_environment_node("\\begin{matrix}", _Tokens([]))
    assert type(empty_info.value) is NoAvailableTokensError
    with pytest.raises(MissingEndError) as missing_info:
        _get_environment_node("\\begin{foo}", _Tokens([]), macros={"\\begin{foo}": (["x"], 0)})
    assert type(missing_info.value) is MissingEndError
    remaining = _Tokens(["a", "\\end{matrix}", "b"])
    assert _get_environment_node("\\begin{matrix}", remaining) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment=""
    )
    assert next(remaining) == "b"

    def source() -> Iterator[str]:
        yield "a"
        yield "\\end{matrix}"
        raise RuntimeError("pulled past the terminator")

    assert _get_environment_node("\\begin{matrix}", _Tokens(source())) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment=""
    )


def test_get_environment_node_default_macros_are_not_shared_between_calls() -> None:
    first = _get_environment_node("\\begin{matrix}", _Tokens(list(tokenize(r"\newcommand{\x}{y}\x\end{matrix}"))))
    assert first == Node(token="\\matrix", children=(Node(token="y"),), alignment="")
    second = _get_environment_node("\\begin{matrix}", _Tokens(list(tokenize(r"\x\end{matrix}"))))
    assert second == Node(token="\\matrix", children=(Node(token="\\x"),), alignment="")


def test_get_environment_node_omitted_none_and_empty_macros_agree() -> None:
    omitted = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]))
    explicit_none = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]), macros=None)
    empty = _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"]), macros={})
    assert omitted == explicit_none == empty == Node(token="\\matrix", children=(Node(token="a"),), alignment="")
    defined = _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros={"\\begin{foo}": (["x"], 0)})
    assert defined == Node(token="{}", children=(Node(token="x"), Node(token="a")))


def test_get_environment_node_block_flag_picks_mathchoice_arm() -> None:
    macros = {"\\begin{foo}": (list(tokenize(r"\mathchoice{a}{b}{c}{d}")), 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=macros, block=True) == Node(token="a")
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=macros, block=False) == Node(token="b")
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=macros) == Node(token="b")
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=macros, block=cast(bool, 1)) == Node(
        token="a"
    )


@pytest.mark.parametrize(
    ("token", "tokens", "macros", "block", "depth", "expected"),
    [
        (
            "\\begin{matrix}",
            ["a", "\\end{matrix}"],
            None,
            False,
            0,
            Node(token="\\matrix", children=(Node(token="a"),), alignment=""),
        ),
        (
            "\\begin{matrix}",
            ["a", "\\end{matrix}"],
            None,
            False,
            100,
            Node(token="\\matrix", children=(Node(token="a"),), alignment=""),
        ),
        (
            "\\begin{matrix}",
            ["a", "\\end{matrix}"],
            {"\\begin{foo}": (["x"], 0)},
            False,
            0,
            Node(token="\\matrix", children=(Node(token="a"),), alignment=""),
        ),
        (
            "\\begin{matrix}",
            ["a", "\\end{matrix}"],
            {},
            True,
            0,
            Node(token="\\matrix", children=(Node(token="a"),), alignment=""),
        ),
    ],
)
def test_get_environment_node_pairwise_class_rows(
    token: str,
    tokens: list[str],
    macros: Optional[dict[str, tuple[list[str], int]]],
    block: bool,
    depth: int,
    expected: Node,
) -> None:
    assert _get_environment_node(token, _Tokens(tokens, depth=depth), macros=macros, block=block) == expected


@pytest.mark.parametrize(
    ("token", "tokens", "macros", "block", "depth", "error"),
    [
        ("\\begin{matrix}", ["a"], {"\\begin{foo}": (["x"], 0)}, True, 100, MissingEndError),
        ("\\begin{foo}", ["a", "\\end{foo}"], {"\\begin{foo}": (["x"], 0)}, False, 100, MaxMacroDepthExceededError),
        ("\\begin{foo}", ["a"], None, True, 0, MissingEndError),
        ("\\begin{foo}", ["a"], {}, False, 100, MissingEndError),
    ],
)
def test_get_environment_node_pairwise_class_errors(
    token: str,
    tokens: list[str],
    macros: Optional[dict[str, tuple[list[str], int]]],
    block: bool,
    depth: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error) as info:
        _get_environment_node(token, _Tokens(tokens, depth=depth), macros=macros, block=block)
    assert type(info.value) is error


@pytest.mark.parametrize(
    ("nargs", "body", "tokens", "expected"),
    [
        (0, ["x"], ["a", "\\end{foo}"], Node(token="{}", children=(Node(token="x"), Node(token="a")))),
        (
            1,
            ["#", "1", "x"],
            ["p", "a", "\\end{foo}"],
            Node(token="{}", children=(Node(token="p"), Node(token="x"), Node(token="a"))),
        ),
        (
            2,
            ["#", "1", "#", "2"],
            ["p", "q", "a", "\\end{foo}"],
            Node(token="{}", children=(Node(token="p"), Node(token="q"), Node(token="a"))),
        ),
    ],
)
def test_get_environment_node_macro_argument_loop_counts(
    nargs: int, body: list[str], tokens: list[str], expected: Node
) -> None:
    macros = {"\\begin{foo}": (body, nargs)}
    assert _get_environment_node("\\begin{foo}", _Tokens(tokens), macros=macros) == expected


def test_get_environment_node_terminator_check_needs_children_and_last_token() -> None:
    assert _get_environment_node("\\begin{matrix}", _Tokens(["a", "\\end{matrix}"])) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment=""
    )
    assert _get_environment_node("\\begin{matrix}", _Tokens(["\\a"]), macros={"\\a": ([], 0)}) == Node(
        token="\\matrix", children=(), alignment=""
    )
    with pytest.raises(MissingEndError) as info:
        _get_environment_node("\\begin{matrix}", _Tokens(["a"]))
    assert type(info.value) is MissingEndError


def test_get_environment_node_reads_alignment_after_opening_bracket() -> None:
    assert _get_environment_node("\\begin{matrix}", _Tokens(["[", "c", "]", "a", "\\end{matrix}"])) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment="c"
    )
    assert _get_environment_node("\\begin{matrix}", _Tokens(["[", "]", "a", "\\end{matrix}"])) == Node(
        token="\\matrix", children=(Node(token="a"),), alignment=""
    )


def test_get_environment_node_macro_lookup_uses_whole_env_name() -> None:
    macros = {"\\begin{foo}": (["x"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros=macros) == Node(
        token="{}", children=(Node(token="x"), Node(token="a"))
    )
    assert _get_environment_node("\\begin{fo}", _Tokens(["a", "\\end{fo}"]), macros=macros) == Node(
        token="\\fo", children=(Node(token="a"),), alignment=""
    )
    assert _get_environment_node("\\begin{foo2}", _Tokens(["a", "\\end{foo2}"]), macros=macros) == Node(
        token="\\foo2", children=(Node(token="a"),), alignment=""
    )


def test_get_environment_node_end_body_comes_from_lookup_or_fallback() -> None:
    both = {"\\begin{foo}": (["x"], 0), "\\end{foo}": (["z"], 0)}
    begin_only = {"\\begin{foo}": (["x"], 0)}
    unrelated = {"\\begin{foo}": (["x"], 0), "\\end{bar}": (["q"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros=both) == Node(
        token="{}", children=(Node(token="x"), Node(token="a"), Node(token="z"))
    )
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros=begin_only) == Node(
        token="{}", children=(Node(token="x"), Node(token="a"))
    )
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros=unrelated) == Node(
        token="{}", children=(Node(token="x"), Node(token="a"))
    )


def test_get_environment_node_result_ignores_macro_insertion_order() -> None:
    forward = {"\\begin{foo}": (["x", "y"], 0), "\\end{foo}": (["z"], 0)}
    backward = {"\\end{foo}": (["z"], 0), "\\begin{foo}": (["x", "y"], 0)}
    expected = Node(
        token="{}",
        children=(Node(token="x"), Node(token="y"), Node(token="a"), Node(token="b"), Node(token="z")),
    )
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "b", "\\end{foo}"]), macros=forward) == expected
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "b", "\\end{foo}"]), macros=backward) == expected


def test_get_environment_node_leaves_caller_macros_intact() -> None:
    macros = {"\\begin{foo}": (["x"], 0), "\\end{foo}": (["z"], 0)}
    snapshot = copy.deepcopy(macros)
    result = _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"]), macros=macros)
    assert result == Node(token="{}", children=(Node(token="x"), Node(token="a"), Node(token="z")))
    assert macros == snapshot


def test_get_environment_node_keeps_every_expanded_node() -> None:
    two = {"\\begin{foo}": (["x", "y"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=two) == Node(
        token="{}", children=(Node(token="x"), Node(token="y"))
    )
    one = {"\\begin{foo}": (["x"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=one) == Node(token="x")
    with pytest.raises(NoAvailableTokensError) as info:
        _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros={"\\begin{foo}": ([], 0)})
    assert type(info.value) is NoAvailableTokensError
