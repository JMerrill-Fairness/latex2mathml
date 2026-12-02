import pytest

from latex2mathml.exceptions import (
    ExtraLeftOrMissingRightError,
    InvalidNumberOfArgumentsError,
    NoAvailableTokensError,
)
from latex2mathml.walker import Node, _parse_optional_int, _Tokens, _walk


def test_walk_stray_right_or_middle_raises_exact_extra_error() -> None:
    with pytest.raises(ExtraLeftOrMissingRightError) as right_no_terminator:
        _walk(_Tokens(["\\right", ")"]))
    assert type(right_no_terminator.value) is ExtraLeftOrMissingRightError

    with pytest.raises(ExtraLeftOrMissingRightError) as right_in_brace:
        _walk(_Tokens(["a", "\\right", ")"]), terminator="}")
    assert type(right_in_brace.value) is ExtraLeftOrMissingRightError

    with pytest.raises(ExtraLeftOrMissingRightError) as middle_no_terminator:
        _walk(_Tokens(["\\middle", "|"]))
    assert type(middle_no_terminator.value) is ExtraLeftOrMissingRightError

    with pytest.raises(ExtraLeftOrMissingRightError) as middle_in_brace:
        _walk(_Tokens(["a", "\\middle", "|", "}"]), terminator="}")
    assert type(middle_in_brace.value) is ExtraLeftOrMissingRightError


def test_walk_loop_zero_one_many_iterations_and_break_positions() -> None:
    with pytest.raises(NoAvailableTokensError) as empty:
        _walk(_Tokens([]))
    assert type(empty.value) is NoAvailableTokensError
    assert _walk(_Tokens(["x"])) == [Node(token="x")]
    assert _walk(_Tokens(["x", "y"])) == [Node(token="x"), Node(token="y")]
    assert _walk(_Tokens(["a", "b", "c", "d"])) == [Node(token="a"), Node(token="b"), Node(token="c"), Node(token="d")]
    assert _walk(_Tokens(["}", "a", "b"]), terminator="}") == [Node(token="}")]
    assert _walk(_Tokens(["a", "}", "b"]), terminator="}") == [Node(token="a"), Node(token="}")]
    assert _walk(_Tokens(["a", "b", "}"]), terminator="}") == [Node(token="a"), Node(token="b"), Node(token="}")]
    remaining = _Tokens(["a", "}", "b", "}", "c"])
    assert _walk(remaining, terminator="}") == [Node(token="a"), Node(token="}")]
    assert list(remaining) == ["b", "}", "c"]


def test_parse_optional_int_loop_zero_one_many_iterations_and_exhaustion() -> None:
    with pytest.raises(InvalidNumberOfArgumentsError) as empty_count:
        _parse_optional_int(iter(["[", "]", "a"]))
    assert type(empty_count.value) is InvalidNumberOfArgumentsError
    assert _parse_optional_int(iter(["[", "7", "]", "a"])) == (7, "a")
    assert _parse_optional_int(iter(["[", "7", "1", "]", "a"])) == (71, "a")
    assert _parse_optional_int(iter(["[", "1", "2", "3", "]", "b"])) == (123, "b")
    with pytest.raises(NoAvailableTokensError) as unclosed:
        _parse_optional_int(iter(["[", "7", "1"]))
    assert type(unclosed.value) is NoAvailableTokensError
