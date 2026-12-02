import pytest

from latex2mathml.converter import convert


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            r"\text",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r"<mrow><mtext>a\\</mtext><mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mrow></math>",
        ),
        (
            r"\textbf",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r'<mrow><mtext mathvariant="bold">a\\</mtext><mrow><mi>x</mi></mrow>'
            r'<mtext mathvariant="bold">&#x000A0;b</mtext></mrow></math>',
        ),
        (
            r"\textit",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r'<mrow><mtext mathvariant="italic">a\\</mtext><mrow><mi>x</mi></mrow>'
            r'<mtext mathvariant="italic">&#x000A0;b</mtext></mrow></math>',
        ),
        (
            r"\textmd",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r"<mrow><mtext>a\\</mtext><mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mrow></math>",
        ),
        (
            r"\textnormal",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r"<mrow><mtext>a\\</mtext><mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mrow></math>",
        ),
        (
            r"\textrm",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r"<mrow><mtext>a\\</mtext><mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mrow></math>",
        ),
        (
            r"\textsf",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r'<mrow><mtext mathvariant="sans-serif">a\\</mtext><mrow><mi>x</mi></mrow>'
            r'<mtext mathvariant="sans-serif">&#x000A0;b</mtext></mrow></math>',
        ),
        (
            r"\texttt",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r'<mrow><mtext mathvariant="monospace">a\\</mtext><mrow><mi>x</mi></mrow>'
            r'<mtext mathvariant="monospace">&#x000A0;b</mtext></mrow></math>',
        ),
        (
            r"\textup",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
            r"<mrow><mtext>a\\</mtext><mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mrow></math>",
        ),
    ],
)
def test_backslash_pair_before_math_in_text(command: str, expected: str) -> None:
    assert convert(command + r"{a\\$x$ b}") == expected
    assert convert(command + r"{a\\}{x}" + command + "{ b}") == expected
