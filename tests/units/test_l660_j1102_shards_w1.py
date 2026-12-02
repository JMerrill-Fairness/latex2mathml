from typing import cast
from xml.etree.ElementTree import Element

import pytest

from latex2mathml.converter import Converter
from latex2mathml.tokenizer import tokenize
from latex2mathml.walker import walk


def test_tokenize_zero_one_and_two_matches() -> None:
    # CTRL-LOOP-1 on the while at tokenizer.py:42: one and two iterations, then zero.
    assert list(tokenize("a")) == ["a"]
    assert list(tokenize("ab")) == ["a", "b"]
    assert list(tokenize("")) == []
    assert list(tokenize("a")) == ["a"], "reason: fails if tokenize stops yielding the token of a non-empty input"
    assert list(tokenize("   ")) == []
    assert list(tokenize(" a")) == ["a"], "reason: fails if tokenize stops yielding a token after leading spaces"


def test_tokenize_calls_do_not_share_state() -> None:
    # SHAPE-STATE-1 on tokenize: same input twice, then a different input, with no bleed-through.
    first = list(tokenize(r"a%b"))
    second = list(tokenize(r"a%b"))
    assert first == second == ["a"]
    assert list(tokenize("x")) == ["x"]
    assert list(tokenize("")) == []
    assert list(tokenize("x")) == ["x"], "reason: fails if a call after an empty input yields nothing for a letter"


def test_tokenize_returns_an_iterator_consumed_once() -> None:
    # PY-ITER-3 on tokenize: a returned iterator yields its tokens once, the second pass sees nothing.
    tokens = tokenize("ab")
    assert list(tokens) == ["a", "b"]
    assert list(tokens) == []
    assert list(tokenize("ab")) == ["a", "b"], "reason: fails if a fresh call on the same input yields no tokens"


def test_equation_counter_persists() -> None:
    c = Converter(display="block")
    r1 = c.convert(r"\begin{align} a &= 1 \end{align}")
    r2 = c.convert(r"\begin{align} b &= 2 \end{align}")
    assert "(1)" in r1
    assert "(2)" in r2
    assert "(3)" in c.convert(r"\begin{align} d &= 4 \end{align}")
    assert "(1)" in Converter(display="block").convert(r"\begin{align} d &= 4 \end{align}")


def test_macro_body_never_closed() -> None:
    converter = Converter()
    converter.convert(r"\newcommand{\R}{x")
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>'
    )


@pytest.mark.parametrize("k", [2, 3, 5])
def test_convert_command_hspace_width_scales_with_its_dimension(k: int) -> None:
    # ORACLE-MR-SCALE on _convert_command: multiply the \hspace dimension by k and the width written is multiplied by k.
    base = Element("math")
    Converter()._convert_command(next(iter(walk(r"\hspace{2em}"))), base)
    scaled = Element("math")
    Converter()._convert_command(next(iter(walk(rf"\hspace{{{2 * k}em}}"))), scaled)
    assert base[0].get("width") == "2em"
    assert scaled[0].get("width") == f"{2 * k}em"
    assert float(cast(str, scaled[0].get("width"))[:-2]) == k * float(cast(str, base[0].get("width"))[:-2])
