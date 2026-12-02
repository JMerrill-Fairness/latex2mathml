import copy
from typing import Any

import pytest

from latex2mathml.exceptions import MaxMacroExpansionsExceededError
from latex2mathml.walker import Node, _Tokens, _walk, walk
from tests.test_walker import _nested_macros

# ---------------------------------------------------------------- walk (walker.py:83)


def test_walk_data_and_display_given_the_same_string() -> None:
    source = r"\mathchoice{D}{T}{S}{SS}"
    assert walk(source, source) == [Node(token="T")]
    assert walk(source, "block") == [Node(token="D")]
    assert walk(source) == [Node(token="T")]


@pytest.mark.parametrize(
    ("data", "display", "macros_class", "expected"),
    [
        pytest.param("{}", "inline", "none", [Node(token="{}", children=())], id="empty-inline-none"),
        pytest.param("{}", "block", "empty", [Node(token="{}", children=())], id="empty-block-empty"),
        pytest.param("{}", "other", "defined", [Node(token="{}", children=())], id="empty-other-defined"),
        pytest.param("ab", "inline", "empty", [Node(token="a"), Node(token="b")], id="letters-inline-empty"),
        pytest.param("ab", "block", "none", [Node(token="a"), Node(token="b")], id="letters-block-none"),
        pytest.param("ab", "block", "defined", [Node(token="a"), Node(token="b")], id="letters-block-defined"),
        pytest.param("ab", "other", "none", [Node(token="a"), Node(token="b")], id="letters-other-none"),
        pytest.param(
            r"\b\mathchoice{D}{T}{S}{SS}",
            "inline",
            "defined",
            [Node(token="y"), Node(token="T")],
            id="macro-inline-defined",
        ),
        pytest.param(
            r"\b\mathchoice{D}{T}{S}{SS}",
            "block",
            "none",
            [Node(token=r"\b"), Node(token="D")],
            id="macro-block-none",
        ),
        pytest.param(
            r"\b\mathchoice{D}{T}{S}{SS}",
            "other",
            "empty",
            [Node(token=r"\b"), Node(token="T")],
            id="macro-other-empty",
        ),
    ],
)
def test_walk_each_pair_of_parameters(data: str, display: str, macros_class: str, expected: list[Node]) -> None:
    macros = {"none": None, "empty": {}, "defined": {r"\b": (["y"], 0)}}[macros_class]
    assert walk(data, display, macros) == expected


def test_walk_leaves_the_macro_table_it_is_given_as_it_was() -> None:
    table = {r"\b": (["y"], 0)}
    before = copy.deepcopy(table)
    assert walk(r"\b\mathchoice{D}{T}{S}{SS}", "block", table) == [Node(token="y"), Node(token="D")]
    assert table == before


# ---------------------------------------------------------------- _Tokens.__next__ (walker.py:57)


def test_tokens_next_reads_the_same_way_on_every_call() -> None:
    assert list(_Tokens(["a", "b"])) == ["a", "b"]
    assert list(_Tokens(["a", "b"])) == ["a", "b"]
    assert list(_Tokens(["c"])) == ["c"]


def test_tokens_next_on_empty_and_single_token_input() -> None:
    assert next(_Tokens(["a"])) == "a"
    with pytest.raises(StopIteration):
        next(_Tokens([]))
    single = _Tokens(["x"])
    assert next(single) == "x"
    with pytest.raises(StopIteration):
        next(single)


# ---------------------------------------------------------------- _Tokens.unread (walker.py:65)


def test_tokens_unread_then_read_on_every_call() -> None:
    first = _Tokens(["a"])
    first.unread("z")
    assert list(first) == ["z", "a"]
    assert list(_Tokens(["a"])) == ["a"]
    third = _Tokens(["a"])
    third.unread("z")
    assert list(third) == ["z", "a"]


@pytest.mark.parametrize("token", ["", " ", " a", "a ", "\n", "\r\n", "a\0b"])
def test_tokens_unread_returns_the_string_as_given(token: str) -> None:
    tokens = _Tokens(["q"])
    tokens.unread(token)
    assert next(tokens) == token
    assert next(tokens) == "q"


# ---------------------------------------------------------------- _Tokens (walker.py:41)


def test_tokens_matches_a_model_of_reads_unreads_and_pushes() -> None:
    tokens = _Tokens(["a", "b", "c"])
    got: list[tuple[str, int]] = []
    got.append((next(tokens), tokens.depth))
    tokens.unread("x")
    got.append((next(tokens), tokens.depth))
    tokens.push(["p", "q"], 2)
    got.append((next(tokens), tokens.depth))
    got.append((next(tokens), tokens.depth))
    got.append((next(tokens), tokens.depth))
    tokens.unread("y")
    got.append((next(tokens), tokens.depth))
    got.append((next(tokens), tokens.depth))
    assert got == [("a", 0), ("x", 0), ("p", 2), ("q", 2), ("b", 0), ("y", 0), ("c", 0)]
    with pytest.raises(StopIteration):
        next(tokens)
    assert tokens.depth == 0


# ---------------------------------------------------------------- _Tokens.__init__ (walker.py:49)


@pytest.mark.parametrize(
    ("tokens_class", "depth_class", "parent_class"),
    [
        pytest.param("empty", "zero", "none", id="empty-zero-none"),
        pytest.param("empty", "one", "root", id="empty-one-root"),
        pytest.param("empty", "five", "chained", id="empty-five-chained"),
        pytest.param("one", "zero", "root", id="one-zero-root"),
        pytest.param("one", "one", "none", id="one-one-none"),
        pytest.param("one", "one", "chained", id="one-one-chained"),
        pytest.param("one", "five", "none", id="one-five-none"),
        pytest.param("many", "zero", "chained", id="many-zero-chained"),
        pytest.param("many", "one", "none", id="many-one-none"),
        pytest.param("many", "five", "root", id="many-five-root"),
    ],
)
def test_tokens_init_takes_tokens_depth_and_parent(tokens_class: str, depth_class: str, parent_class: str) -> None:
    sources = {"empty": [], "one": ["a"], "many": ["a", "b", "c"]}
    depths = {"zero": 0, "one": 1, "five": 5}
    root = _Tokens(["r"])
    parents = {"none": None, "root": root, "chained": _Tokens(["m"], parent=root)}
    parent = parents[parent_class]
    tokens = _Tokens(sources[tokens_class], depths[depth_class], parent)
    assert tokens.depth == depths[depth_class]
    child = _Tokens(["z"], parent=tokens)
    assert child._root is (tokens if parent is None else root)
    assert list(tokens) == sources[tokens_class]


# ---------------------------------------------------------------- the change to walker.py (walker.py:1)


def test_walk_helper_has_no_depth_parameter() -> None:
    keywords: dict[str, Any] = {"depth": 0}
    with pytest.raises(TypeError, match="depth") as error:
        _walk(_Tokens([]), **keywords)
    assert type(error.value) is TypeError


# ---------------------------------------------------------------- _nested_macros (test_walker.py:1767)


@pytest.mark.parametrize("count", [1, 2, 10, 100, 1000])
def test_nested_macros_defines_one_macro_per_count(count: int) -> None:
    assert _nested_macros(count).count(r"\def") == count


def test_nested_macros_exact_text_for_one_and_two() -> None:
    assert _nested_macros(1) == r"\def\levelaaa{x}\levelaaa"
    assert _nested_macros(2) == r"\def\levelaaa{\levelaab}\def\levelaab{x}\levelaaa"


@pytest.mark.parametrize("count", [1, 2, 3])
def test_nested_macros_walks_to_x(count: int) -> None:
    assert walk(_nested_macros(count)) == [Node(token="x")]


# ---------------------------------------------------------------- test_macro_expansion_limit (test_walker.py:1786)


@pytest.mark.parametrize(
    ("definition", "use"),
    [
        pytest.param(r"\def\a{x}", r"\a", id="macro"),
        pytest.param(r"\newenvironment{e}{}{}", r"\begin{e}x\end{e}", id="environment"),
    ],
)
def test_macro_expansion_limit(definition: str, use: str) -> None:
    assert walk(definition + use * 1000) == [Node(token="x")] * 1000
    with pytest.raises(
        MaxMacroExpansionsExceededError, match=r"^Maximum number of macro expansions \(1000\) exceeded$"
    ) as error:
        walk(definition + use * 1001)
    assert type(error.value) is MaxMacroExpansionsExceededError
