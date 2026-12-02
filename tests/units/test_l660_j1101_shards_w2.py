import pytest

from latex2mathml.converter import Converter, convert
from latex2mathml.exceptions import (
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    InvalidUnicodeError,
    MissingEndError,
    MissingSuperScriptOrSubscriptError,
)
from latex2mathml.tokenizer import tokenize


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param(
            r"\clap",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mpadded lspace="-0.5width" width="0px"><mtext>a&#x000A0;b&#x000A0;c</mtext></mpadded>'
            "</mrow></math>",
            id="clap",
        ),
        pytest.param(
            r"\emph",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mtext mathvariant="italic">a&#x000A0;b&#x000A0;c</mtext></mrow></math>',
            id="emph",
        ),
        pytest.param(
            r"\fbox",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<menclose notation="box"><mtext>a&#x000A0;b&#x000A0;c</mtext></menclose>'
            "</mrow></math>",
            id="fbox",
        ),
        pytest.param(
            r"\hbox",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;b&#x000A0;c</mtext></mstyle>'
            "</mrow></math>",
            id="hbox",
        ),
        pytest.param(
            r"\llap",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mpadded lspace="-1width" width="0px"><mtext>a&#x000A0;b&#x000A0;c</mtext></mpadded>'
            "</mrow></math>",
            id="llap",
        ),
        pytest.param(
            r"\mbox",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;b&#x000A0;c</mtext></mstyle>'
            "</mrow></math>",
            id="mbox",
        ),
        pytest.param(
            r"\rlap",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mpadded width="0px"><mtext>a&#x000A0;b&#x000A0;c</mtext></mpadded>'
            "</mrow></math>",
            id="rlap",
        ),
        pytest.param(
            r"\tag",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>(a b c)</mtext></mrow></math>",
            id="tag",
        ),
        pytest.param(
            r"\tag*",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a b c</mtext></mrow></math>",
            id="tag-star",
        ),
        pytest.param(
            r"\text",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a&#x000A0;b&#x000A0;c</mtext></mrow></math>",
            id="text",
        ),
        pytest.param(
            r"\textbf",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mtext mathvariant="bold">a&#x000A0;b&#x000A0;c</mtext></mrow></math>',
            id="textbf",
        ),
        pytest.param(
            r"\textit",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mtext mathvariant="italic">a&#x000A0;b&#x000A0;c</mtext></mrow></math>',
            id="textit",
        ),
        pytest.param(
            r"\textmd",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a&#x000A0;b&#x000A0;c</mtext></mrow></math>",
            id="textmd",
        ),
        pytest.param(
            r"\textnormal",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a&#x000A0;b&#x000A0;c</mtext></mrow></math>",
            id="textnormal",
        ),
        pytest.param(
            r"\textrm",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a&#x000A0;b&#x000A0;c</mtext></mrow></math>",
            id="textrm",
        ),
        pytest.param(
            r"\textsf",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mtext mathvariant="sans-serif">a&#x000A0;b&#x000A0;c</mtext></mrow></math>',
            id="textsf",
        ),
        pytest.param(
            r"\texttt",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            '<mtext mathvariant="monospace">a&#x000A0;b&#x000A0;c</mtext></mrow></math>',
            id="texttt",
        ),
        pytest.param(
            r"\textup",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mtext>a&#x000A0;b&#x000A0;c</mtext></mrow></math>",
            id="textup",
        ),
    ],
)
def test_braces_in_text_only_group(command: str, expected: str) -> None:
    assert convert(command + "{a {b} c}") == expected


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
            RuntimeError,
            "Maximum macro expansion depth (100) exceeded",
            id="macro-recursion-depth",
        ),
        pytest.param(
            r"\sideset a b \sum",
            MissingSuperScriptOrSubscriptError,
            "",
            id="sideset-without-braces",
        ),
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
    ("latex", "expected", "display"),
    [
        pytest.param(
            r"\DeclareMathOperator{\Res}{Res} \Res_{z=0}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
            "<msub><mo>Res</mo><mrow><mi>z</mi><mo>&#x0003D;</mo><mn>0</mn></mrow></msub></mrow></math>",
            "block",
            id="declare-math-operator",
        ),
        pytest.param(
            r"\newcommand{\R}{\mathbb{R}} \R",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            "block",
            id="newcommand-no-args",
        ),
        pytest.param(
            r"\newcommand{\norm}[1]{\left\|#1\right\|} \norm{x}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
            '<mrow><mo stretchy="true" fence="true" form="prefix">&#x02016;</mo><mi>x</mi>'
            '<mo stretchy="true" fence="true" form="postfix">&#x02016;</mo></mrow></mrow></math>',
            "block",
            id="newcommand-with-args",
        ),
        pytest.param(
            r"\newcommand{\greeting}[1][Hello]{#1} \greeting{world}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mi>w</mi><mi>o</mi><mi>r</mi><mi>l</mi><mi>d</mi></mrow></math>",
            "inline",
            id="newcommand-optional-default",
        ),
        pytest.param(
            r"\newcommand{\myfrac}{\frac} \myfrac{a}{b}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mfrac><mrow><mi>a</mi></mrow><mrow><mi>b</mi></mrow></mfrac></mrow></math>",
            "inline",
            id="newcommand-expands-to-command",
        ),
        pytest.param(
            r"\newcommand{\nothing}{} \nothing x",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>',
            "inline",
            id="newcommand-empty-body",
        ),
        pytest.param(
            r"\def\R{\mathbb{R}} \R",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            "block",
            id="def-command",
        ),
        pytest.param(
            r"\newenvironment{myenv}{\begin{bmatrix}}{\end{bmatrix}} \begin{myenv} 1 & 2 \\ 3 & 4 \end{myenv}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
            "<mo>&#x0005B;</mo><mtable><mtr><mtd><mn>1</mn></mtd><mtd><mn>2</mn></mtd></mtr>"
            "<mtr><mtd><mn>3</mn></mtd><mtd><mn>4</mn></mtd></mtr></mtable>"
            "<mo>&#x0005D;</mo></mrow></math>",
            "block",
            id="newenvironment",
        ),
        pytest.param(
            r"\newenvironment{paren}[1]{\left( #1 +}{\right)} \begin{paren}{x} y \end{paren}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
            '<mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>x</mi>'
            '<mo>&#x0002B;</mo><mi>y</mi><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo>'
            "</mrow></mrow></math>",
            "block",
            id="newenvironment-with-args",
        ),
        pytest.param(
            r"\newcommand\R{\mathbb{R}} \R",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>',
            "block",
            id="newcommand-bare-name",
        ),
        pytest.param(
            r"\newcommand{\R}x \R",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>x</mi></mrow></math>',
            "inline",
            id="newcommand-body-without-braces",
        ),
        pytest.param(
            r"\newenvironment{e}x{y}\begin{e}a\end{e}",
            '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>'
            "<mrow><mi>x</mi><mi>a</mi><mi>y</mi></mrow></mrow></math>",
            "inline",
            id="newenvironment-begin-without-braces",
        ),
    ],
)
def test_macro(latex: str, expected: str, display: str) -> None:
    assert convert(latex, display=display) == expected


def test_reusable_macro() -> None:
    c = Converter(display="block")
    c.convert(r"\newcommand{\R}{\mathbb{R}}")
    assert (
        c.convert(r"\R")
        == '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>'
    )


def test_reset() -> None:
    converter = Converter(display="block")
    converter.convert(r"\begin{align} a \end{align}")
    converter.convert(r"\newcommand{\R}{x}")
    converter.reset()
    assert converter.convert(r"\begin{align} a \end{align}") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mtable displaystyle="true" rowspacing="3pt" columnspacing=""><mtr>'
        '<mtd columnalign="right"><mi>a</mi></mtd><mtd><mtext>(1)</mtext></mtd></mtr></mtable></mrow></math>'
    )
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>\\R</mi></mrow></math>'
    )


def test_converter_state_sequence() -> None:
    converter = Converter(display="block")
    assert converter.convert(r"\begin{align} a \end{align}") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mtable displaystyle="true" rowspacing="3pt" columnspacing=""><mtr>'
        '<mtd columnalign="right"><mi>a</mi></mtd><mtd><mtext>(1)</mtext></mtd></mtr></mtable></mrow></math>'
    )
    assert converter.convert(r"\begin{align} b \end{align}") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mtable displaystyle="true" rowspacing="3pt" columnspacing=""><mtr>'
        '<mtd columnalign="right"><mi>b</mi></mtd><mtd><mtext>(2)</mtext></mtd></mtr></mtable></mrow></math>'
    )
    converter.convert(r"\newcommand{\R}{\mathbb{R}}")
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x0211D;</mi></mrow></math>'
    )
    converter.reset()
    converter.reset()
    assert converter.convert(r"\R") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>\\R</mi></mrow></math>'
    )
    assert converter.convert(r"\begin{align} c \end{align}") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mtable displaystyle="true" rowspacing="3pt" columnspacing=""><mtr>'
        '<mtd columnalign="right"><mi>c</mi></mtd><mtd><mtext>(1)</mtext></mtd></mtr></mtable></mrow></math>'
    )


def test_converter_compile_patterns() -> None:
    assert convert(r"\hbox{a $x$ b}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;</mtext>'
        "<mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mstyle></mrow></math>"
    )
    assert convert(r"\hbox{cost \$5 and {b} \{c\}}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mstyle displaystyle="false" scriptlevel="0">'
        "<mtext>cost&#x000A0;\\$5&#x000A0;and&#x000A0;b&#x000A0;\\{c\\}</mtext></mstyle></mrow></math>"
    )
    assert convert(r"\hbox{a $\$x$ \\ \}}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;</mtext>'
        "<mrow><mi>&#x00024;</mi><mi>x</mi></mrow><mtext>&#x000A0;\\\\&#x000A0;\\}</mtext></mstyle></mrow></math>"
    )
    assert convert(r"\hbox{x $y}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mstyle displaystyle="false" scriptlevel="0"><mtext>x&#x000A0;</mtext>'
        "<mrow><mi>y</mi></mrow></mstyle></mrow></math>"
    )
    assert convert(r"\hbox{a\$b}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        '<mstyle displaystyle="false" scriptlevel="0"><mtext>a\\$b</mtext></mstyle></mrow></math>'
    )
    assert convert(r"\text{cost \$5 and $x$ {b} \{c\}}", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        "<mtext>cost&#x000A0;\\$5&#x000A0;and&#x000A0;</mtext><mrow><mi>x</mi></mrow>"
        "<mtext>&#x000A0;b&#x000A0;\\{c\\}</mtext></mrow></math>"
    )
    assert convert(r"1.5 1. .5 a1 3.x", display="block") == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'
        "<mn>1.5</mn><mn>1</mn><mo>&#x0002E;</mo><mi>.5</mi><mi>a</mi><mn>1</mn><mn>3</mn>"
        "<mo>&#x0002E;</mo><mi>x</mi></mrow></math>"
    )


def test_tokenizer_compile_patterns() -> None:
    assert list(tokenize(r"\alpha_1 x^2 3.5em -2pt \frac12 \mathbb{R} \operatorname{foo}")) == [
        "\\alpha",
        "_",
        "1",
        "x",
        "^",
        "2",
        "3.5em",
        "-2pt",
        "\\frac",
        "1",
        "2",
        "&#x0211D;",
        "\\operatorname{foo}",
    ]
    assert list(tokenize(r"1 cm 2mm 3 pt x_2 y^3 \textbf{q} \text{x{y{z}}w} \text{abc")) == [
        "1cm",
        "2mm",
        "3pt",
        "x",
        "_",
        "2",
        "y",
        "^",
        "3",
        "\\textbf",
        "q",
        "\\text",
        "x{y{z}}w",
        "\\text",
        "abc",
    ]
    assert list(tokenize(r"\begin{align}\end{align} \text{a{b}}")) == [
        "\\begin{align}",
        "\\end{align}",
        "\\text",
        "a{b}",
    ]
    assert list(tokenize(r"\verb|x{y}| % c")) == ["\\verb", "x{y}"]
    assert list(tokenize(r"\verb|x{y}| % c", skip_comments=False)) == ["\\verb", "x{y}", "% c"]
    assert list(tokenize("%c\nx")) == ["x"]
    assert list(tokenize("%c\nx", skip_comments=False)) == ["%c", "x"]
    assert list(tokenize(r"a\,b \{ \} \\ \& \$ \#")) == [
        "a",
        "\\,",
        "b",
        "\\{",
        "\\}",
        "\\\\",
        "\\&",
        "\\$",
        "\\#",
    ]
    assert list(tokenize(r"\unicode{263A}")) == ["\\unicode", "{", "263", "A", "}"]
    assert list(tokenize(r"\mathrm{x} \sqrt[3]{x}")) == [
        "&#x00078;",
        "\\sqrt",
        "[",
        "3",
        "]",
        "{",
        "x",
        "}",
    ]
    assert list(tokenize(r"\frac{1}{2} \dfrac12 \mathbf{x} 1.2.3 5. 12.34")) == [
        "\\frac",
        "{",
        "1",
        "}",
        "{",
        "2",
        "}",
        "\\dfrac",
        "1",
        "2",
        "&#x1D431;",
        "1.2",
        ".3",
        "5",
        ".",
        "12.34",
    ]
    assert list(tokenize(r"\text{a}b \textit{c{d}} \mathit{e}")) == [
        "\\text",
        "a",
        "b",
        "\\textit",
        "c{d}",
        "&#x1D452;",
    ]
    assert list(tokenize(r"\operatorname*{arg} \mathop x")) == ["\\operatorname*{arg}", "\\mathop", "x"]
