import copy

import pytest

from latex2mathml import commands
from latex2mathml.walker import Node, _cell_start

AMP = Node(token="&")
DBL = Node(token=commands.DOUBLEBACKSLASH)
CR = Node(token=commands.CARRIAGERETURN)
HLINE = Node(token=commands.HLINE)
HDASH = Node(token=commands.HDASHLINE)


def _a() -> Node:
    return Node(token="a")


def _b() -> Node:
    return Node(token="b")


def _c() -> Node:
    return Node(token="c")


@pytest.mark.parametrize(
    "group, expected, tail",
    [
        ([], 0, 0),
        ([_a()], 0, 1),
        ([AMP], 1, 0),
        ([DBL], 1, 0),
        ([_a(), AMP], 2, 0),
        ([AMP, _a()], 1, 1),
        ([_a(), _b()], 0, 2),
        ([AMP, AMP], 2, 0),
        ([_a(), _b(), AMP, _c()], 3, 1),
        ([_a(), DBL, _b(), AMP, _c()], 4, 1),
        ([_a(), DBL, _b(), AMP, _c(), HLINE], 6, 0),
        ([AMP, DBL, CR, HLINE, HDASH], 5, 0),
        ([_a(), AMP, _b(), _c()], 2, 2),
        ([Node(token="a&b"), Node(token="&amp")], 0, 2),
        ([Node(token="&", text="x", children=())], 1, 0),
        ([Node(token='"; echo injected'), _a()], 0, 2),
    ],
)
def test_cell_start_is_index_after_last_boundary(group: list[Node], expected: int, tail: int) -> None:
    start = _cell_start(group)
    assert start == expected
    assert 0 <= start <= len(group)
    assert len(group) - start == tail


def test_cell_start_repeat_call_same_input_same_result() -> None:
    group = [_a(), DBL, _b(), AMP, _c()]
    first = _cell_start(group)
    second = _cell_start(group)
    assert first == second == 4


def test_cell_start_no_bleed_through_between_inputs() -> None:
    with_boundary = [_a(), AMP, _b()]
    without_boundary = [_a(), _b()]
    assert _cell_start(with_boundary) == 2
    assert _cell_start(without_boundary) == 0
    assert _cell_start(with_boundary) == 2
    assert _cell_start([]) == 0
    assert _cell_start(without_boundary) == 0


def test_cell_start_leaves_group_as_given() -> None:
    group = [_a(), DBL, _b(), AMP, _c(), HLINE]
    snapshot = copy.deepcopy(group)
    start = _cell_start(group)
    assert start == 6
    assert group == snapshot
    assert len(group) == 6


@pytest.mark.parametrize(
    "group, expected",
    [
        ([_a(), AMP, _b(), _c()], 2),
        ([_a(), AMP, _c(), _b()], 2),
        ([_b(), _a(), AMP, _c()], 3),
        ([_a(), _b(), AMP, _c()], 3),
    ],
)
def test_cell_start_permutation_of_one_side_keeps_result(group: list[Node], expected: int) -> None:
    assert _cell_start(group) == expected


def test_cell_start_reverse_of_no_boundary_group_is_zero() -> None:
    group = [_a(), _b(), _c()]
    assert _cell_start(group) == 0
    assert _cell_start(list(reversed(group))) == 0
    assert _cell_start([_c(), _b(), _a(), AMP]) == 4
