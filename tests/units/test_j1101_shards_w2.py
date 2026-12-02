import pytest

from latex2mathml.converter import Converter, convert
from latex2mathml.exceptions import (
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    InvalidUnicodeError,
    MissingEndError,
    MissingSuperScriptOrSubscriptError,
)


@pytest.mark.parametrize(
    ("latex", "exception", "message"),
    [
        pytest.param("f^a^b", DoubleSuperscriptsError, "", id="double-superscript"),
        pytest.param("f''^2", DoubleSuperscriptsError, "", id="double-superscript-prime"),
        pytest.param("f_a_b", DoubleSubscriptsError, "", id="double-subscript"),
        pytest.param(
            r"\newenvironment{myenv}{\begin{bmatrix}}{\end{bmatrix}} \begin{myenv} 1 & 2",
            MissingEndError,
            "",
            id="newenvironment-missing-end",
        ),
        pytest.param(
            r"\def\A{\A} \A",
            Exception,
            "Maximum macro expansion depth (100) exceeded",
            id="macro-recursion-depth",
        ),
        pytest.param(r"\sideset a b \sum", MissingSuperScriptOrSubscriptError, "", id="sideset-without-braces"),
        pytest.param(r"\unicode{}", InvalidUnicodeError, "", id="unicode-empty"),
        pytest.param(r"\unicode x263A", InvalidUnicodeError, "", id="unicode-x-alone"),
        pytest.param(r"\unicode{zz}", InvalidUnicodeError, "", id="unicode-not-hexadecimal"),
        pytest.param(r"\unicode\def\a{}", InvalidUnicodeError, "", id="unicode-without-argument"),
    ],
)
def test_converter_raises(latex: str, exception: type[BaseException], message: str) -> None:
    with pytest.raises(exception) as info:
        convert(latex)
    assert str(info.value) == message


@pytest.mark.parametrize(
    ("latex", "display", "expected"),
    [
        pytest.param(
            r"\DeclareMathOperator{\Res}{Res} \Res_{z=0}",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>Res</mo>'
            "<mrow><mi>z</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></msub></mrow></math>",
            id="declare-math-operator",
        ),
        pytest.param(
            r"\newcommand{\R}{\mathbb{R}} \R",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            id="newcommand-no-args",
        ),
        pytest.param(
            r"\newcommand{\norm}[1]{\left\|#1\right\|} \norm{x}",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow>'
            '<mo stretchy="true" fence="true" form="prefix">&#x02016;</mo><mi>x</mi>'
            '<mo stretchy="true" fence="true" form="postfix">&#x02016;</mo></mrow></mrow></math>',
            id="newcommand-with-args",
        ),
        pytest.param(
            r"\newcommand{\greeting}[1][Hello]{#1} \greeting{world}",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>w</mi><mi>o</mi>'
            "<mi>r</mi><mi>l</mi><mi>d</mi></mrow></math>",
            id="newcommand-optional-default",
        ),
        pytest.param(
            r"\newcommand{\myfrac}{\frac} \myfrac{a}{b}",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mfrac><mrow><mi>a</mi></mrow>'
            "<mrow><mi>b</mi></mrow></mfrac></mrow></math>",
            id="newcommand-expands-to-command",
        ),
        pytest.param(
            r"\newcommand{\nothing}{} \nothing x",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>',
            id="newcommand-empty-body",
        ),
        pytest.param(
            r"\def\R{\mathbb{R}} \R",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            id="def-command",
        ),
        pytest.param(
            r"\newenvironment{myenv}{\begin{bmatrix}}{\end{bmatrix}} \begin{myenv} 1 & 2 \\ 3 & 4 \end{myenv}",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>&#x0005B;</mo>'
            "<mtable><mtr><mtd><mn>1</mn></mtd><mtd><mn>2</mn></mtd></mtr>"
            "<mtr><mtd><mn>3</mn></mtd><mtd><mn>4</mn></mtd></mtr></mtable><mo>&#x0005D;</mo></mrow></math>",
            id="newenvironment",
        ),
        pytest.param(
            r"\newenvironment{paren}[1]{\left( #1 +}{\right)} \begin{paren}{x} y \end{paren}",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow>'
            '<mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>x</mi><mo>&#x0002B;</mo><mi>y</mi>'
            '<mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math>',
            id="newenvironment-with-args",
        ),
        pytest.param(
            r"\newcommand\R{\mathbb{R}} \R",
            "block",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            id="newcommand-bare-name",
        ),
        pytest.param(
            r"\newcommand{\R}x \R",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>',
            id="newcommand-body-without-braces",
        ),
        pytest.param(
            r"\newenvironment{e}x{y}\begin{e}a\end{e}",
            "inline",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mrow><mi>x</mi><mi>a</mi>'
            "<mi>y</mi></mrow></mrow></math>",
            id="newenvironment-begin-without-braces",
        ),
    ],
)
def test_macro(latex: str, display: str, expected: str) -> None:
    assert convert(latex, display=display) == expected


def test_macro_body_never_closed() -> None:
    converter = Converter()
    converter.convert(r"\newcommand{\R}{x")
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>'
    )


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
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mrow><mi>a</mi><mi>b</mi>'
            "</mrow></mrow></math>",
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


def test_converter_state_sequence() -> None:
    converter = Converter(display="block")
    numbered = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mtable displaystyle="true" rowspacing="3pt" columnspacing="">'
        '<mtr><mtd columnalign="right"><mi>{}</mi></mtd><mtd><mtext>({})</mtext></mtd></mtr></mtable></mrow></math>'
    )
    assert converter.convert(r"\begin{align} a \end{align}") == numbered.format("a", 1)
    assert converter.convert(r"\newcommand{\R}{x}") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow /></math>'
    )
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>x</mi></mrow></math>'
    )
    assert converter.convert(r"\begin{align} b \end{align}") == numbered.format("b", 2)
    converter.reset()
    assert converter.convert(r"\R") == (
        r'<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>\R</mi></mrow></math>'
    )
    assert converter.convert(r"\begin{align} a \end{align}") == numbered.format("a", 1)
