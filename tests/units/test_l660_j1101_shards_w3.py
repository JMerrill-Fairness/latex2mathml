import pytest

from latex2mathml.converter import convert


@pytest.mark.parametrize(
    ("latex", "display", "expected"),
    [
        pytest.param(
            r"\unicode 263",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>&#x263;</mi></mrow></math>',
            id="unicode-without-braces",
        ),
        pytest.param(
            r"\mathxyz{ab}",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            "<mrow><mrow><mi>a</mi><mi>b</mi></mrow></mrow></math>",
            id="unknown-math-command",
        ),
        pytest.param(
            r"\mathchoice abcd",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>b</mi></mrow></math>',
            id="mathchoice-without-braces-inline",
        ),
        pytest.param(
            r"\mathchoice abcd",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>a</mi></mrow></math>',
            id="mathchoice-without-braces-block",
        ),
    ],
)
def test_same_output(latex: str, display: str, expected: str) -> None:
    assert convert(latex, display=display) == expected
