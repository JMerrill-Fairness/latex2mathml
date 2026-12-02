import pytest

from latex2mathml.exceptions import MaxMacroDepthExceededError, MissingEndError
from latex2mathml.tokenizer import tokenize
from latex2mathml.walker import Node, _get_environment_node, _walk


def test_walk_left_recursion_one_and_two_levels_keep_macros_depth_and_terminator() -> None:
    macros = {"\\foo": (["x"], 0)}
    one_level = _walk(iter(["\\left", "(", "x", "\\right", ")"]))
    assert one_level == [
        Node(
            token="\\left",
            children=(Node(token="x"), Node(token="\\right", delimiter=")")),
            delimiter="(",
        )
    ]
    tokens = ["\\left", "(", "\\left", "[", "\\foo", "\\right", "]", "\\right", ")"]
    outer = Node(
        token="\\left",
        children=(
            Node(
                token="\\left",
                children=(Node(token="x"), Node(token="\\right", delimiter="]")),
                delimiter="[",
            ),
            Node(token="\\right", delimiter=")"),
        ),
        delimiter="(",
    )
    assert _walk(iter(tokens), macros=macros) == [outer]


def test_walk_left_macro_self_recursion_raises_the_declared_error_at_the_limit() -> None:
    macros = {"\\a": (list(tokenize(r"\left( \a \right)")), 0)}
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _walk(iter(["\\a"]), macros=macros)
    assert type(info.value) is MaxMacroDepthExceededError
    assert str(info.value) == "Maximum macro expansion depth (100) exceeded"


def test_walk_scripts_at_group_start_use_empty_base_and_later_operand_uses_group() -> None:
    assert _walk(iter(["^", "x"])) == [Node(token="^", children=(Node(token=""), Node(token="x")))]
    assert _walk(iter(["x", "^", "y"])) == [Node(token="^", children=(Node(token="x"), Node(token="y")))]


def test_walk_stops_membership_is_exact_token_match_not_substring() -> None:
    remaining = iter(["a", "&", "b"])
    assert _walk(remaining, stops=("&",)) == [Node(token="a"), Node(token="&")]
    assert next(remaining) == "b"
    rest = iter(["a", "b", "ab", "c"])
    assert _walk(rest, stops=("ab",)) == [Node(token="a"), Node(token="b"), Node(token="ab")]
    assert next(rest) == "c"


def test_walk_macro_chain_passes_at_the_limit_and_raises_one_past_it() -> None:
    chain = {f"\\m{k}": ([f"\\m{k + 1}"], 0) for k in range(99)}
    chain["\\m99"] = (["x"], 0)
    assert _walk(iter(["\\m0"]), macros=chain) == [Node(token="x")]
    longer = {f"\\m{k}": ([f"\\m{k + 1}"], 0) for k in range(100)}
    longer["\\m100"] = (["x"], 0)
    with pytest.raises(MaxMacroDepthExceededError) as info:
        _walk(iter(["\\m0"]), macros=longer)
    assert type(info.value) is MaxMacroDepthExceededError


def test_walk_macro_expansion_forwards_block_limit_macros_and_terminator() -> None:
    block_macros = {"\\m": (list(tokenize(r"\mathchoice{a}{b}{c}{d}")), 0)}
    assert _walk(iter(["\\m"]), macros=block_macros, block=True) == [Node(token="a")]
    assert _walk(iter(["\\m"]), macros=block_macros) == [Node(token="b")]

    limit_remaining = iter(["\\m", "b"])
    assert _walk(limit_remaining, macros={"\\m": (["a"], 0)}, limit=1) == [Node(token="a")]
    assert next(limit_remaining) == "b"

    nested = {"\\m1": (["\\m2"], 0), "\\m2": (["x"], 0)}
    assert _walk(iter(["\\m1"]), macros=nested) == [Node(token="x")]

    terminator_remaining = iter(["\\m", "}", "b"])
    assert _walk(terminator_remaining, terminator="}", macros={"\\m": (["a"], 0)}) == [
        Node(token="a"),
        Node(token="}"),
    ]
    assert next(terminator_remaining) == "b"


def test_get_environment_node_missing_end_decision_vectors() -> None:
    with pytest.raises(MissingEndError) as info:
        _get_environment_node("\\begin{foo}", iter(["x"]))
    assert type(info.value) is MissingEndError
    assert _get_environment_node("\\begin{foo}", iter(["x", "\\end{foo}"])) == Node(
        token="\\foo", children=(Node(token="x"),), alignment=""
    )
    empty = _get_environment_node("\\begin{foo}", iter(["\\newcommand", "{", "\\z", "}", "{", "q", "}"]))
    assert empty == Node(token="\\foo", children=(), alignment="")


def test_get_environment_node_macro_lookup_is_exact_key_not_substring() -> None:
    exact = {"\\begin{foo}": (["x"], 0), "\\end{foo}": ([], 0)}
    assert _get_environment_node("\\begin{foo}", iter(["\\end{foo}"]), macros=exact) == Node(token="x")
    longer_key = {"\\begin{foobar}": (["x"], 0), "\\end{foobar}": ([], 0)}
    assert _get_environment_node("\\begin{foo}", iter(["\\end{foo}"]), macros=longer_key) == Node(
        token="\\foo", children=(), alignment=""
    )
    unrelated = {"\\begin{bar}": (["x"], 0)}
    assert _get_environment_node("\\begin{foo}", iter(["\\end{foo}"]), macros=unrelated) == Node(
        token="\\foo", children=(), alignment=""
    )
