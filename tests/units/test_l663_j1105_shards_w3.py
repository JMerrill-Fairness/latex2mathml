from typing import Any

import pytest

from latex2mathml.exceptions import (
    InvalidStyleForGenfracError,
    MaxMacroDepthExceededError,
    MaxMacroExpansionsExceededError,
)
from latex2mathml.walker import Node, walk


@pytest.mark.parametrize(
    "latex, exception",
    [
        pytest.param(r"\genfrac(){0pt}{}ab", InvalidStyleForGenfracError, id="issue-663-genfrac-empty-style"),
        pytest.param(r"\def\A{\not\A}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-not"),
        pytest.param(
            r"\def\a{x}\def\b{\a\a}\def\c{\b\b}\def\d{\c\c}\def\e{\d\d}\def\f{\e\e}\def\g{\f\f}\def\h{\g\g}"
            r"\def\i{\h\h}\def\j{\i\i}\def\k{\j\j}\k",
            MaxMacroExpansionsExceededError,
            id="issue-663-macro-doubling",
        ),
    ],
)
def test_macro_and_genfrac_errors(latex: str, exception: Any) -> None:
    with pytest.raises(exception) as error:
        walk(latex)
    assert type(error.value) is exception


@pytest.mark.parametrize(
    ("inside", "expected"),
    [
        pytest.param(
            499,
            [Node(token="{}", children=(Node(token="x"),) * 499)] + [Node(token="x")] * 500,
            id="1000",
        ),
        pytest.param(
            500,
            "Maximum number of macro expansions (1000) exceeded",
            id="1001",
        ),
    ],
)
def test_macro_expansions_in_an_environment_count_toward_the_limit(inside: int, expected: Any) -> None:
    latex = r"\newenvironment{e}{}{}\def\a{x}\begin{e}" + r"\a" * inside + r"\end{e}" + r"\a" * 500
    try:
        outcome: Any = walk(latex)
    except MaxMacroExpansionsExceededError as error:
        outcome = str(error)
    assert outcome == expected
