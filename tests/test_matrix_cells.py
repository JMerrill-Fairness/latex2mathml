from typing import Any

import pytest

from latex2mathml.converter import convert
from latex2mathml.exceptions import LimitsMustFollowMathOperatorError, NumeratorNotFoundError

MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>{}</mrow></math>'
CHOOSE_B_C = (
    '<mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo>'
    '<mfrac linethickness="0"><mi>b</mi><mi>c</mi></mfrac>'
    '<mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo>'
)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(
            r"\begin{matrix} a & ^2 \end{matrix}",
            "<mtable><mtr><mtd><mi>a</mi></mtd><mtd><msup><mi /><mn>2</mn></msup></mtd></mtr></mtable>",
            id="superscript-after-a-cell-boundary",
        ),
        pytest.param(
            r"\begin{matrix} a \\ _2 \end{matrix}",
            "<mtable><mtr><mtd><mi>a</mi></mtd></mtr><mtr><mtd><msub><mi /><mn>2</mn></msub></mtd></mtr></mtable>",
            id="subscript-after-a-row-boundary",
        ),
        pytest.param(
            r"\matrix{a \cr ^2}",
            "<mtable><mtr><mtd><mi>a</mi></mtd></mtr><mtr><mtd><msup><mi /><mn>2</mn></msup></mtd></mtr></mtable>",
            id="superscript-after-cr",
        ),
        pytest.param(
            r"\begin{matrix} a & ' \end{matrix}",
            "<mtable><mtr><mtd><mi>a</mi></mtd><mtd><msup><mi /><mi>&#x02032;</mi></msup></mtd></mtr></mtable>",
            id="prime-after-a-cell-boundary",
        ),
        pytest.param(
            r"\begin{array}{c} \hline ^2 \end{array}",
            '<mtable rowlines="solid"><mtr><mtd columnalign="center"><msup><mi /><mn>2</mn></msup></mtd></mtr>'
            "</mtable>",
            id="superscript-after-hline",
        ),
        pytest.param(
            r"\begin{array}{c} \hdashline ^2 \end{array}",
            '<mtable rowlines="dashed"><mtr><mtd columnalign="center"><msup><mi /><mn>2</mn></msup></mtd></mtr>'
            "</mtable>",
            id="superscript-after-hdashline",
        ),
        pytest.param(
            r"\begin{matrix} a & b \over c & d \end{matrix}",
            "<mtable><mtr><mtd><mi>a</mi></mtd><mtd><mfrac><mi>b</mi><mi>c</mi></mfrac></mtd><mtd><mi>d</mi></mtd>"
            "</mtr></mtable>",
            id="over-within-a-cell",
        ),
        pytest.param(
            r"\begin{matrix} a \\ b \choose c \\ d \end{matrix}",
            f"<mtable><mtr><mtd><mi>a</mi></mtd></mtr><mtr><mtd>{CHOOSE_B_C}</mtd></mtr>"
            "<mtr><mtd><mi>d</mi></mtd></mtr></mtable>",
            id="choose-within-a-row",
        ),
        pytest.param(
            r"\begin{matrix} a & \color{red} b & c \end{matrix}",
            '<mtable><mtr><mtd><mi>a</mi></mtd><mtd><mstyle mathcolor="red"><mi>b</mi></mstyle></mtd><mtd><mi>c</mi>'
            "</mtd></mtr></mtable>",
            id="color-within-a-cell",
        ),
        pytest.param(
            r"{a \over b} \\ c",
            '<mrow><mfrac><mi>a</mi><mi>b</mi></mfrac></mrow><mspace linebreak="newline" /><mi>c</mi>',
            id="over-in-a-group-before-a-row-boundary",
        ),
    ],
)
def test_matrix_cells(latex: str, expected: str) -> None:
    assert convert(latex) == MATH.format(expected)


@pytest.mark.parametrize(
    ("latex", "exception"),
    [
        pytest.param(r"\begin{matrix} \sum \\ \limits_0 \end{matrix}", LimitsMustFollowMathOperatorError, id="limits"),
        pytest.param(r"\begin{matrix} a & \over b \end{matrix}", NumeratorNotFoundError, id="over-without-numerator"),
    ],
)
def test_matrix_cell_errors(latex: str, exception: Any) -> None:
    with pytest.raises(exception) as error:
        convert(latex)
    assert type(error.value) is exception
