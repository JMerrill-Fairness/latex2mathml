from xml.etree.ElementTree import Element, tostring

import pytest

from latex2mathml.converter import Converter
from latex2mathml.walker import walk


@pytest.mark.parametrize(
    ("latex", "with_font", "without_font"),
    [
        pytest.param(
            r"\color{red}{x}",
            '<mrow><mstyle mathcolor="red"><mrow><mi mathvariant="italic">x</mi></mrow></mstyle></mrow>',
            '<mrow><mstyle mathcolor="red"><mrow><mi>x</mi></mrow></mstyle></mrow>',
            id="color",
        ),
        pytest.param(
            r"\frac{a}{b}",
            '<mrow><mfrac><mrow><mi mathvariant="italic">a</mi></mrow>'
            '<mrow><mi mathvariant="italic">b</mi></mrow></mfrac></mrow>',
            "<mrow><mfrac><mrow><mi>a</mi></mrow><mrow><mi>b</mi></mrow></mfrac></mrow>",
            id="frac",
        ),
        pytest.param(
            r"\sqrt{x}",
            '<mrow><msqrt><mrow><mi mathvariant="italic">x</mi></mrow></msqrt></mrow>',
            "<mrow><msqrt><mrow><mi>x</mi></mrow></msqrt></mrow>",
            id="sqrt",
        ),
        pytest.param(
            r"\text{ab}",
            '<mrow><mtext mathvariant="italic">ab</mtext></mrow>',
            "<mrow><mtext>ab</mtext></mrow>",
            id="text",
        ),
        pytest.param(
            r"\overset{a}{b}",
            '<mrow><mover><mrow><mi mathvariant="italic">b</mi></mrow>'
            '<mrow><mi mathvariant="italic">a</mi></mrow></mover></mrow>',
            "<mrow><mover><mrow><mi>b</mi></mrow><mrow><mi>a</mi></mrow></mover></mrow>",
            id="overset",
        ),
    ],
)
def test_convert_command_output_with_and_without_font(latex: str, with_font: str, without_font: str) -> None:
    font: dict[str, str | None] = {
        "mi": "italic",
        "mo": "italic",
        "mn": "italic",
        "mtext": "italic",
        "fence": "italic",
    }
    before = dict(font)
    parent = Element("mrow")
    Converter()._convert_command(walk(latex)[0], parent, font)
    assert font == before
    assert tostring(parent, encoding="unicode") == with_font
    bare = Element("mrow")
    Converter()._convert_command(walk(latex)[0], bare)
    assert tostring(bare, encoding="unicode") == without_font


def test_equation_counter_persists() -> None:
    c = Converter(display="block")
    r1 = c.convert(r"\begin{align} a &= 1 \end{align}")
    r2 = c.convert(r"\begin{align} b &= 2 \end{align}")
    assert "(1)" in r1
    assert "(2)" in r2
    assert "(3)" in c.convert(r"\begin{align} d &= 3 \end{align}")


def test_reusable_macro() -> None:
    c = Converter(display="block")
    c.convert(r"\newcommand{\R}{\mathbb{R}}")
    assert c.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>'
    )


def test_macro_body_never_closed() -> None:
    converter = Converter()
    converter.convert(r"\newcommand{\R}{x")
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>'
    )
