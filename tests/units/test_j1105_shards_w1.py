import copy

import pytest

from latex2mathml import commands
from latex2mathml.walker import CELL_BOUNDARIES, Node, _at_cell_start


def test_at_cell_start_gives_the_same_answer_on_a_second_call() -> None:
    group = [Node(token="a"), Node(token="&")]
    assert _at_cell_start(group) is True
    assert _at_cell_start(group) is True
    other = [Node(token="b")]
    assert _at_cell_start(other) is False
    assert _at_cell_start(other) is False
    assert _at_cell_start([]) is True
    assert _at_cell_start([Node(token="c")]) is False


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ([], True),
        ([Node(token="x")], False),
        ([Node(token="x"), Node(token="&")], True),
        ([Node(token="&"), Node(token="x")], False),
        ([Node(token="&"), Node(token="&")], True),
        ([Node(token="x"), Node(token="y")], False),
    ],
)
def test_at_cell_start_on_zero_one_and_two_nodes(group: list[Node], expected: bool) -> None:
    assert _at_cell_start(group) is expected


def test_each_cell_boundary_ends_a_cell_start_and_nothing_else_does() -> None:
    assert len(CELL_BOUNDARIES) == 5
    for boundary in CELL_BOUNDARIES:
        assert _at_cell_start([Node(token=boundary)]) is True
        assert _at_cell_start([Node(token="x"), Node(token=boundary)]) is True
        assert _at_cell_start([Node(token=boundary), Node(token="x")]) is False
        assert _at_cell_start([Node(token="x"), Node(token=boundary), Node(token="y")]) is False


def test_empty_group_is_a_cell_start_and_a_group_with_a_non_boundary_is_not() -> None:
    assert _at_cell_start([]) is True
    assert _at_cell_start([Node(token="x")]) is False
    assert _at_cell_start([Node(token=commands.DOUBLEBACKSLASH)]) is True
    assert _at_cell_start([Node(token=commands.HLINE)]) is True
    assert _at_cell_start([Node(token=commands.HDASHLINE)]) is True
    assert _at_cell_start([Node(token=commands.CARRIAGERETURN)]) is True


def test_call_keeps_the_group_intact_after_it_returns() -> None:
    group = [Node(token="a", children=(Node(token="b"),)), Node(token="&")]
    snapshot = copy.deepcopy(group)
    assert _at_cell_start(group) is True
    assert group == snapshot
    assert len(group) == 2
    assert group[-1] == Node(token="&")


def test_result_is_a_bool_not_a_truthy_value() -> None:
    assert type(_at_cell_start([])) is bool
    assert type(_at_cell_start([Node(token="x")])) is bool
    assert type(_at_cell_start([Node(token="&")])) is bool
    assert _at_cell_start([]) is True
    assert _at_cell_start([Node(token="x")]) is False


def test_answer_depends_only_on_the_last_node() -> None:
    tail = Node(token="&")
    assert _at_cell_start([Node(token="x"), Node(token="y"), tail]) is True
    assert _at_cell_start([tail, Node(token="x"), Node(token="y")]) is False
    assert _at_cell_start([Node(token="y"), Node(token="x"), Node(token="z")]) is False
    assert _at_cell_start([Node(token="x"), Node(token="&"), Node(token="z")]) is False
