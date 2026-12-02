import pytest

from latex2mathml.exceptions import MissingEndError
from latex2mathml.walker import Node, _get_environment_node, _Tokens, _walk


def test_get_environment_node_missing_end_depends_on_last_child_and_presence() -> None:
    # The decision is `len(children) and children[-1].token != terminator`.
    # Vector 1: children present, last child is not the terminator -> MissingEndError.
    with pytest.raises(MissingEndError):
        _get_environment_node("\\begin{foo}", _Tokens(["a", "b"]))
    # Vector 2: children present, last child is the terminator -> the terminator is dropped.
    assert _get_environment_node("\\begin{foo}", _Tokens(["a", "\\end{foo}"])) == Node(
        token="\\foo", children=(Node(token="a"),), alignment=""
    )
    # Vector 3: no children at all -> no MissingEndError and no lookup of children[-1].
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\newcommand", "\\x", "{y}"])) == Node(
        token="\\foo", children=(), alignment=""
    )


def test_get_environment_node_expands_a_macro_only_for_its_own_environment() -> None:
    macros = {"\\begin{foo}": (["x"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["\\end{foo}"]), macros=macros) == Node(token="x")
    other = {"\\begin{bar}": (["x"], 0)}
    assert _get_environment_node("\\begin{foo}", _Tokens(["y", "\\end{foo}"]), macros=other) == Node(
        token="\\foo", children=(Node(token="y"),), alignment=""
    )


def test_walk_stops_only_at_a_listed_token() -> None:
    remaining = _Tokens(["a", "&", "b"])
    assert _walk(remaining, stops=("&",)) == [Node(token="a"), Node(token="&")]
    assert next(remaining) == "b"
    assert _walk(_Tokens(["a", "b"]), stops=("&",)) == [Node(token="a"), Node(token="b")]
