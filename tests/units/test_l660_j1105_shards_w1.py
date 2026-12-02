import pytest

from latex2mathml.converter import convert


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param(
            r"\clap",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mpadded lspace="-0.5width" width="0px"><mtext>\\a</mtext></mpadded></mrow></math>',
            id="clap",
        ),
        pytest.param(
            r"\emph",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mtext mathvariant="italic">\\a</mtext></mrow></math>',
            id="emph",
        ),
        pytest.param(
            r"\fbox",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<menclose notation="box"><mtext>\\a</mtext></menclose></mrow></math>',
            id="fbox",
        ),
        pytest.param(
            r"\hbox",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mstyle displaystyle="false" scriptlevel="0"><mtext>\\a</mtext></mstyle></mrow></math>',
            id="hbox",
        ),
        pytest.param(
            r"\llap",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mpadded lspace="-1width" width="0px"><mtext>\\a</mtext></mpadded></mrow></math>',
            id="llap",
        ),
        pytest.param(
            r"\mbox",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mstyle displaystyle="false" scriptlevel="0"><mtext>\\a</mtext></mstyle></mrow></math>',
            id="mbox",
        ),
        pytest.param(
            r"\rlap",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mpadded width="0px"><mtext>\\a</mtext></mpadded></mrow></math>',
            id="rlap",
        ),
        pytest.param(
            r"\tag",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>(\\a)</mtext></mrow></math>",
            id="tag",
        ),
        pytest.param(
            r"\tag*",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="tag-star",
        ),
        pytest.param(
            r"\text",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="text",
        ),
        pytest.param(
            r"\textbf",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mtext mathvariant="bold">\\a</mtext></mrow></math>',
            id="textbf",
        ),
        pytest.param(
            r"\textit",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mtext mathvariant="italic">\\a</mtext></mrow></math>',
            id="textit",
        ),
        pytest.param(
            r"\textmd",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="textmd",
        ),
        pytest.param(
            r"\textnormal",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="textnormal",
        ),
        pytest.param(
            r"\textrm",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="textrm",
        ),
        pytest.param(
            r"\textsf",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mtext mathvariant="sans-serif">\\a</mtext></mrow></math>',
            id="textsf",
        ),
        pytest.param(
            r"\texttt",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r'<mtext mathvariant="monospace">\\a</mtext></mrow></math>',
            id="texttt",
        ),
        pytest.param(
            r"\textup",
            r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            r"<mtext>\\a</mtext></mrow></math>",
            id="textup",
        ),
    ],
)
def test_group_after_a_backslash_pair_in_text(command: str, expected: str) -> None:
    assert convert(command + r"{\\{a}}") == expected
    assert convert(command + r"{\\a}") == expected
