from latex2mathml.converter import Converter


def test_equation_counter_persists() -> None:
    c = Converter(display="block")
    r1 = c.convert(r"\begin{align} a &= 1 \end{align}")
    r2 = c.convert(r"\begin{align} b &= 2 \end{align}")
    assert "(1)" in r1
    assert "(2)" in r2
    assert c.equation_counter == 2


def test_reusable_macro() -> None:
    c = Converter(display="block")
    c.convert(r"\newcommand{\R}{\mathbb{R}}")
    expected = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>'
    assert c.convert(r"\R") == expected
