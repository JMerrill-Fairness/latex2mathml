import itertools
import string
from itertools import product
from typing import Any, Optional, Union

import pytest

from latex2mathml.exceptions import (
    DenominatorNotFoundError,
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    ExtraLeftOrMissingRightError,
    InvalidAlignmentError,
    InvalidNumberOfArgumentsError,
    InvalidStyleForGenfracError,
    InvalidWidthError,
    LimitsMustFollowMathOperatorError,
    MaxMacroDepthExceededError,
    MaxMacroExpansionsExceededError,
    MissingEndError,
    MissingSuperScriptOrSubscriptError,
    NoAvailableTokensError,
    NumeratorNotFoundError,
)
from latex2mathml.walker import MAX_MACRO_DEPTH, Node, walk


def _skew_base(base: str) -> Node:
    r"""The base group of \skew1, {\mkern-h{base}\mkern h}."""
    return Node(
        token="{}",
        children=(
            Node(token=r"\mkern", attributes={"width": "-0.028em"}),
            Node(token="{}", children=(Node(token=base),)),
            Node(token=r"\mkern", attributes={"width": "0.028em"}),
        ),
    )


def _skew_definition(*accent: Node, base: Optional[str]) -> Node:
    r"""What \skew1 sets, {\mkern h accent{\mkern-h{base}\mkern h}\mkern-h}; base None if the accent took the group."""
    return Node(
        token="{}",
        children=(
            Node(token=r"\mkern", attributes={"width": "0.028em"}),
            *accent,
            *(() if base is None else (_skew_base(base),)),
            Node(token=r"\mkern", attributes={"width": "-0.028em"}),
        ),
    )


@pytest.mark.parametrize(
    "latex, expected",
    [
        pytest.param(string.ascii_letters, [Node(token=c) for c in string.ascii_letters], id="alphabets"),
        pytest.param("{{}}", [Node(token="{}", children=(Node(token="{}", children=()),))], id="empty-group"),
        pytest.param(string.digits, [Node(token=string.digits)], id="numbers"),
        pytest.param("12.56", [Node(token="12.56")], id="decimals"),
        pytest.param("5x", [Node(token="5"), Node(token="x")], id="numbers-and-alphabets"),
        pytest.param("5.8x", [Node(token="5.8"), Node(token="x")], id="decimals-and-alphabets"),
        pytest.param("3 x", [Node(token="3"), Node(token="x")], id="string-with-space"),
        pytest.param("+-*/=()[])]([", [Node(token=c) for c in "+-*/=()[])](["], id="operators"),
        pytest.param("3 + 5x - 5y = 7", [Node(token=c) for c in "3+5x-5y=7"], id="numbers-alphabets-and-operators"),
        pytest.param(r"\alpha\beta", [Node(token=r"\alpha"), Node(token=r"\beta")], id="symbols"),
        pytest.param(
            r"\frac2x",
            [Node(token=r"\frac", children=(Node(token="2"), Node(token="x")))],
            id="symbols-appended-with-number",
        ),
        pytest.param("{a}", [Node(token="{}", children=(Node(token="a"),))], id="single-group"),
        pytest.param(
            "{a}{b}",
            [Node(token="{}", children=(Node(token="a"),)), Node(token="{}", children=(Node(token="b"),))],
            id="multiple-groups",
        ),
        pytest.param(
            "{a+{b}}",
            [
                Node(
                    token="{}",
                    children=(Node(token="a"), Node(token="+"), Node(token="{}", children=(Node(token="b"),))),
                )
            ],
            id="inner-group",
        ),
        pytest.param("a_b", [Node(token="_", children=(Node(token="a"), Node(token="b")))], id="subscript-1"),
        pytest.param(
            "{a_b}",
            [Node(token="{}", children=(Node(token="_", children=(Node(token="a"), Node(token="b"))),))],
            id="subscript-2",
        ),
        pytest.param("1_2", [Node(token="_", children=(Node(token="1"), Node(token="2")))], id="subscript-3"),
        pytest.param("1.2_2", [Node(token="_", children=(Node(token="1.2"), Node(token="2")))], id="subscript-4"),
        pytest.param("a^b", [Node(token="^", children=(Node(token="a"), Node(token="b")))], id="superscript-1"),
        pytest.param(
            "{a^b}",
            [Node(token="{}", children=(Node(token="^", children=(Node(token="a"), Node(token="b"))),))],
            id="superscript-2",
        ),
        pytest.param(
            "a^{i+1}_3",
            [
                Node(
                    token="_^",
                    children=(
                        Node(token="a"),
                        Node(token="3"),
                        Node(token="{}", children=(Node(token="i"), Node(token="+"), Node(token="1"))),
                    ),
                )
            ],
            id="superscript-3",
        ),
        pytest.param(
            "a_b^c",
            [Node(token="_^", children=(Node(token="a"), Node(token="b"), Node(token="c")))],
            id="subscript-and-superscript-1",
        ),
        pytest.param(
            "a^b_c",
            [Node(token="_^", children=(Node(token="a"), Node(token="c"), Node(token="b")))],
            id="subscript-and-superscript-2",
        ),
        pytest.param(
            r"\sqrt[3]{2}",
            [Node(token=r"\root", children=(Node(token="{}", children=(Node(token="2"),)), Node(token="3")))],
            id="root",
        ),
        pytest.param(
            r"\frac{1}{2}",
            [
                Node(
                    token=r"\frac",
                    children=(
                        Node(token="{}", children=(Node(token="1"),)),
                        Node(token="{}", children=(Node(token="2"),)),
                    ),
                ),
            ],
            id="fraction-1",
        ),
        pytest.param(
            r"1 \over 2",
            [Node(token=r"\frac", children=(Node(token="1"), Node(token="2")))],
            id="fraction-2",
        ),
        pytest.param(
            r"{1 \over 2}",
            [Node(token="{}", children=(Node(token=r"\frac", children=(Node(token="1"), Node(token="2"))),))],
            id="fraction-3",
        ),
        pytest.param(
            r"\left\{\right.",
            [Node(token=r"\left", children=(Node(token=r"\right", delimiter="."),), delimiter=r"\{")],
            id="null-delimiter-1",
        ),
        pytest.param(
            r"\matrix{a & b \\ c & d}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(token="a"),
                        Node(token="&"),
                        Node(token="b"),
                        Node(token=r"\\"),
                        Node(token="c"),
                        Node(token="&"),
                        Node(token="d"),
                    ),
                    alignment="",
                )
            ],
            id="matrix-1",
        ),
        pytest.param(
            r"\begin{matrix}a & b \\ c & d \end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(token="a"),
                        Node(token="&"),
                        Node(token="b"),
                        Node(token=r"\\"),
                        Node(token="c"),
                        Node(token="&"),
                        Node(token="d"),
                    ),
                    alignment="",
                )
            ],
            id="matrix-2",
        ),
        pytest.param(
            r"\left\{ \begin{array} { l } { 3x - 5y + 4z = 0} \\ { x - y + 8z = 0} \\ { 2x - 6y + z = 0} "
            r"\end{array}\right.",
            [
                Node(
                    token=r"\left",
                    children=(
                        Node(
                            token=r"\array",
                            alignment="l",
                            children=(
                                Node(
                                    token="{}",
                                    children=(
                                        Node(token="3"),
                                        Node(token="x"),
                                        Node(token="-"),
                                        Node(token="5"),
                                        Node(token="y"),
                                        Node(token="+"),
                                        Node(token="4"),
                                        Node(token="z"),
                                        Node(token="="),
                                        Node(token="0"),
                                    ),
                                ),
                                Node(token=r"\\"),
                                Node(
                                    token="{}",
                                    children=(
                                        Node(token="x"),
                                        Node(token="-"),
                                        Node(token="y"),
                                        Node(token="+"),
                                        Node(token="8"),
                                        Node(token="z"),
                                        Node(token="="),
                                        Node(token="0"),
                                    ),
                                ),
                                Node(token=r"\\"),
                                Node(
                                    token="{}",
                                    children=(
                                        Node(token="2"),
                                        Node(token="x"),
                                        Node(token="-"),
                                        Node(token="6"),
                                        Node(token="y"),
                                        Node(token="+"),
                                        Node(token="z"),
                                        Node(token="="),
                                        Node(token="0"),
                                    ),
                                ),
                            ),
                        ),
                        Node(token=r"\right", delimiter="."),
                    ),
                    delimiter=r"\{",
                )
            ],
            id="null-delimiter-2",
        ),
        pytest.param(
            r"\begin{matrix*}[r]a & b \\ c & d \end{matrix*}",
            [
                Node(
                    token=r"\matrix*",
                    children=(
                        Node(token="a"),
                        Node(token="&"),
                        Node(token="b"),
                        Node(token=r"\\"),
                        Node(token="c"),
                        Node(token="&"),
                        Node(token="d"),
                    ),
                    alignment="r",
                )
            ],
            id="matrix-with-alignment",
        ),
        pytest.param(
            r"\begin{matrix*}[]a & b \\ c & d \end{matrix*}",
            [
                Node(
                    token=r"\matrix*",
                    children=(
                        Node(token="a"),
                        Node(token="&"),
                        Node(token="b"),
                        Node(token=r"\\"),
                        Node(token="c"),
                        Node(token="&"),
                        Node(token="d"),
                    ),
                    alignment="",
                )
            ],
            id="matrix-with-empty-alignment",
        ),
        pytest.param(
            r"\begin{matrix}-a & b \\ c & d \end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(token="-"),
                        Node(token="a"),
                        Node(token="&"),
                        Node(token="b"),
                        Node(token=r"\\"),
                        Node(token="c"),
                        Node(token="&"),
                        Node(token="d"),
                    ),
                    alignment="",
                )
            ],
            id="matrix-with-negative-sign",
        ),
        pytest.param(
            r"\begin{matrix}-\end{matrix}",
            [Node(token=r"\matrix", children=(Node(token="-"),), alignment="")],
            id="matrix-with-just-negative-sign-1",
        ),
        pytest.param(
            r"\begin{matrix}a_{1} & b_{2} \\ c_{3} & d_{4} \end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(token="_", children=(Node(token="a"), Node(token="{}", children=(Node(token="1"),)))),
                        Node(token="&"),
                        Node(token="_", children=(Node(token="b"), Node(token="{}", children=(Node(token="2"),)))),
                        Node(token=r"\\"),
                        Node(token="_", children=(Node(token="c"), Node(token="{}", children=(Node(token="3"),)))),
                        Node(token="&"),
                        Node(token="_", children=(Node(token="d"), Node(token="{}", children=(Node(token="4"),)))),
                    ),
                    alignment="",
                ),
            ],
            id="complex-matrix",
        ),
        pytest.param(
            r"\begin{array}{cc} 1 & 2 \\ 3 & 4 \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(
                        Node(token="1"),
                        Node(token="&"),
                        Node(token="2"),
                        Node(token=r"\\"),
                        Node(token="3"),
                        Node(token="&"),
                        Node(token="4"),
                    ),
                    alignment="cc",
                )
            ],
            id="simple-array",
        ),
        pytest.param(
            r"""\begin{bmatrix}
             a_{1,1} & a_{1,2} & \cdots & a_{1,n} \\
             a_{2,1} & a_{2,2} & \cdots & a_{2,n} \\
             \vdots  & \vdots  & \ddots & \vdots  \\
             a_{m,1} & a_{m,2} & \cdots & a_{m,n}
            \end{bmatrix}""",
            [
                Node(
                    token=r"\bmatrix",
                    children=(
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="1"), Node(token=","), Node(token="1"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="1"), Node(token=","), Node(token="2"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(token=r"\cdots"),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="1"), Node(token=","), Node(token="n"))),
                            ),
                        ),
                        Node(token=r"\\"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="2"), Node(token=","), Node(token="1"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="2"), Node(token=","), Node(token="2"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(token=r"\cdots"),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="2"), Node(token=","), Node(token="n"))),
                            ),
                        ),
                        Node(token=r"\\"),
                        Node(token=r"\vdots"),
                        Node(token="&"),
                        Node(token=r"\vdots"),
                        Node(token="&"),
                        Node(token=r"\ddots"),
                        Node(token="&"),
                        Node(token=r"\vdots"),
                        Node(token=r"\\"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="m"), Node(token=","), Node(token="1"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="m"), Node(token=","), Node(token="2"))),
                            ),
                        ),
                        Node(token="&"),
                        Node(token=r"\cdots"),
                        Node(token="&"),
                        Node(
                            token="_",
                            children=(
                                Node(token="a"),
                                Node(token="{}", children=(Node(token="m"), Node(token=","), Node(token="n"))),
                            ),
                        ),
                    ),
                    alignment="",
                )
            ],
            id="issue-33",
        ),
        pytest.param(
            r"\sqrt { ( - 25 ) ^ { 2 } } = \pm 25",
            [
                Node(
                    token=r"\sqrt",
                    children=(
                        Node(
                            token="{}",
                            children=(
                                Node(token="("),
                                Node(token="-"),
                                Node(token="25"),
                                Node(
                                    token="^", children=(Node(token=")"), Node(token="{}", children=(Node(token="2"),)))
                                ),
                            ),
                        ),
                    ),
                ),
                Node(token="="),
                Node(token=r"\pm"),
                Node(token="25"),
            ],
            id="issue-42",
        ),
        pytest.param(
            r"\left(- x^{3} + 5\right)^{5}",
            [
                Node(
                    token="^",
                    children=(
                        Node(
                            token=r"\left",
                            children=(
                                Node(token="-"),
                                Node(
                                    token="^", children=(Node(token="x"), Node(token="{}", children=(Node(token="3"),)))
                                ),
                                Node(token="+"),
                                Node(token="5"),
                                Node(token=r"\right", delimiter=")"),
                            ),
                            delimiter="(",
                        ),
                        Node(token="{}", children=(Node(token="5"),)),
                    ),
                )
            ],
            id="issue-44",
        ),
        pytest.param(
            r"\begin{array}{rcl}ABC&=&a\\A&=&abc\end{array}",
            [
                Node(
                    token=r"\array",
                    children=(
                        Node(token="A"),
                        Node(token="B"),
                        Node(token="C"),
                        Node(token="&"),
                        Node(token="="),
                        Node(token="&"),
                        Node(token="a"),
                        Node(token=r"\\"),
                        Node(token="A"),
                        Node(token="&"),
                        Node(token="="),
                        Node(token="&"),
                        Node(token="a"),
                        Node(token="b"),
                        Node(token="c"),
                    ),
                    alignment="rcl",
                )
            ],
            id="issue-55",
        ),
        pytest.param(
            r"\begin{array}{cr} 1 & 2 \\ 3 & 4 \\ \hline 5 & 6 \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(
                        Node(token="1"),
                        Node(token="&"),
                        Node(token="2"),
                        Node(token=r"\\"),
                        Node(token="3"),
                        Node(token="&"),
                        Node(token="4"),
                        Node(token=r"\\"),
                        Node(token=r"\hline"),
                        Node(token="5"),
                        Node(token="&"),
                        Node(token="6"),
                    ),
                    alignment="cr",
                )
            ],
            id="array-with-horizontal-line",
        ),
        pytest.param(
            r"\begin{array}{cr} 1 & 2 \\ \hline 3 & 4 \\ \hline 5 & 6 \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(
                        Node(token="1"),
                        Node(token="&"),
                        Node(token="2"),
                        Node(token=r"\\"),
                        Node(token=r"\hline"),
                        Node(token="3"),
                        Node(token="&"),
                        Node(token="4"),
                        Node(token=r"\\"),
                        Node(token=r"\hline"),
                        Node(token="5"),
                        Node(token="&"),
                        Node(token="6"),
                    ),
                    alignment="cr",
                )
            ],
            id="array-with-horizontal-lines",
        ),
        pytest.param(
            r"\mathrm{...}",
            [
                Node(
                    token=r"\mathrm",
                    children=(Node(token="{}", children=(Node(token="."), Node(token="."), Node(token="."))),),
                )
            ],
            id="issue-60",
        ),
        pytest.param(
            r"\frac{x + 4}{x + \frac{123 \left(\sqrt{x} + 5\right)}{x + 4} - 8}",
            [
                Node(
                    token=r"\frac",
                    children=(
                        Node(token="{}", children=(Node(token="x"), Node(token="+"), Node(token="4"))),
                        Node(
                            token="{}",
                            children=(
                                Node(token="x"),
                                Node(token="+"),
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(token="123"),
                                                Node(
                                                    token=r"\left",
                                                    children=(
                                                        Node(
                                                            token=r"\sqrt",
                                                            children=(Node(token="{}", children=(Node(token="x"),)),),
                                                        ),
                                                        Node(token="+"),
                                                        Node(token="5"),
                                                        Node(token=r"\right", delimiter=")"),
                                                    ),
                                                    delimiter="(",
                                                ),
                                            ),
                                        ),
                                        Node(token="{}", children=(Node(token="x"), Node(token="+"), Node(token="4"))),
                                    ),
                                ),
                                Node(token="-"),
                                Node(token="8"),
                            ),
                        ),
                    ),
                )
            ],
            id="issue-61",
        ),
        pytest.param(
            r"\sqrt {\sqrt {\left( x^{3}\right) + v}}",
            [
                Node(
                    token=r"\sqrt",
                    children=(
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\sqrt",
                                    children=(
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(
                                                    token=r"\left",
                                                    children=(
                                                        Node(
                                                            token="^",
                                                            children=(
                                                                Node(token="x"),
                                                                Node(token="{}", children=(Node(token="3"),)),
                                                            ),
                                                        ),
                                                        Node(token=r"\right", delimiter=")"),
                                                    ),
                                                    delimiter="(",
                                                ),
                                                Node(token="+"),
                                                Node(token="v"),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
            ],
            id="issue-63",
        ),
        pytest.param(
            r"\left(\left(x\right)\right)",
            [
                Node(
                    token=r"\left",
                    children=(
                        Node(
                            token=r"\left",
                            children=(Node(token="x"), Node(token=r"\right", delimiter=")")),
                            delimiter="(",
                        ),
                        Node(token=r"\right", delimiter=")"),
                    ),
                    delimiter="(",
                )
            ],
            id=r"nested-left-right",
        ),
        pytest.param(
            r"\left(x\right){5}",
            [
                Node(
                    token=r"\left",
                    children=(Node(token="x"), Node(token=r"\right", delimiter=")")),
                    delimiter="(",
                ),
                Node(token="{}", children=(Node(token="5"),)),
            ],
            id=r"group-after-right",
        ),
        pytest.param(
            r"\sqrt[3]{}",
            [Node(token=r"\root", children=(Node(token="{}", children=()), Node(token="3")))],
            id="empty-nth-root",
        ),
        pytest.param(
            r"1_{}", [Node(token="_", children=(Node(token="1"), Node(token="{}", children=())))], id="empty-subscript"
        ),
        pytest.param(
            r"\array{}",
            [Node(token=r"\array", children=(Node(token="{}", children=()),), alignment="")],
            id="empty-array",
        ),
        pytest.param(
            r"\array{{}}",
            [Node(token=r"\array", children=(Node(token="{}", children=()),), alignment="")],
            id="empty-array-with-empty-group",
        ),
        pytest.param(
            r"\left[\begin{matrix}1 & 0 & 0 & 0\\0 & 1 & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]",
            [
                Node(
                    token=r"\left",
                    children=(
                        Node(
                            token=r"\matrix",
                            children=(
                                Node(token="1"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token=r"\\"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="1"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token=r"\\"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="1"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token=r"\\"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="0"),
                                Node(token="&"),
                                Node(token="1"),
                            ),
                            alignment="",
                        ),
                        Node(token=r"\right", delimiter="]"),
                    ),
                    delimiter="[",
                )
            ],
            id="issue-77",
        ),
        pytest.param(
            r"\left({x}\right)",
            [
                Node(
                    token=r"\left",
                    children=(
                        Node(token="{}", children=(Node(token="x"),)),
                        Node(token=r"\right", delimiter=")"),
                    ),
                    delimiter="(",
                )
            ],
            id="issue-78-1",
        ),
        pytest.param(
            r"\left(\frac{x^{x^{x}}}{x}\right)",
            [
                Node(
                    token=r"\left",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(
                                Node(
                                    token="{}",
                                    children=(
                                        Node(
                                            token="^",
                                            children=(
                                                Node(token="x"),
                                                Node(
                                                    token="{}",
                                                    children=(
                                                        Node(
                                                            token="^",
                                                            children=(
                                                                Node(token="x"),
                                                                Node(token="{}", children=(Node(token="x"),)),
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                Node(token="{}", children=(Node(token="x"),)),
                            ),
                        ),
                        Node(token=r"\right", delimiter=")"),
                    ),
                    delimiter="(",
                )
            ],
            id="issue-78-2",
        ),
        pytest.param(
            r"x^{x^{x^{x}}} \left(x^{x^{x}} \left(x^{x} \left(\log{\left(x \right)} + 1\right) \log{\left(x \right)} + "
            r"\frac{x^{x}}{x}\right) \log{\left(x \right)} + \frac{x^{x^{x}}}{x}\right)",
            [
                Node(
                    token="^",
                    children=(
                        Node(token="x"),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token="^",
                                    children=(
                                        Node(token="x"),
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(
                                                    token="^",
                                                    children=(
                                                        Node(token="x"),
                                                        Node(token="{}", children=(Node(token="x"),)),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Node(
                    token=r"\left",
                    children=(
                        Node(
                            token="^",
                            children=(
                                Node(token="x"),
                                Node(
                                    token="{}",
                                    children=(
                                        Node(
                                            token="^",
                                            children=(Node(token="x"), Node(token="{}", children=(Node(token="x"),))),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        Node(
                            token=r"\left",
                            children=(
                                Node(
                                    token="^", children=(Node(token="x"), Node(token="{}", children=(Node(token="x"),)))
                                ),
                                Node(
                                    token=r"\left",
                                    children=(
                                        Node(token=r"\log"),
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(
                                                    token=r"\left",
                                                    children=(Node(token="x"), Node(token=r"\right", delimiter=")")),
                                                    delimiter="(",
                                                ),
                                            ),
                                        ),
                                        Node(token="+"),
                                        Node(token="1"),
                                        Node(token=r"\right", delimiter=")"),
                                    ),
                                    delimiter="(",
                                ),
                                Node(token=r"\log"),
                                Node(
                                    token="{}",
                                    children=(
                                        Node(
                                            token=r"\left",
                                            children=(Node(token="x"), Node(token=r"\right", delimiter=")")),
                                            delimiter="(",
                                        ),
                                    ),
                                ),
                                Node(token="+"),
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(
                                                    token="^",
                                                    children=(
                                                        Node(token="x"),
                                                        Node(token="{}", children=(Node(token="x"),)),
                                                    ),
                                                ),
                                            ),
                                        ),
                                        Node(token="{}", children=(Node(token="x"),)),
                                    ),
                                ),
                                Node(token=r"\right", delimiter=")"),
                            ),
                            delimiter="(",
                        ),
                        Node(token=r"\log"),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\left",
                                    children=(Node(token="x"), Node(token=r"\right", delimiter=")")),
                                    delimiter="(",
                                ),
                            ),
                        ),
                        Node(token="+"),
                        Node(
                            token=r"\frac",
                            children=(
                                Node(
                                    token="{}",
                                    children=(
                                        Node(
                                            token="^",
                                            children=(
                                                Node(token="x"),
                                                Node(
                                                    token="{}",
                                                    children=(
                                                        Node(
                                                            token="^",
                                                            children=(
                                                                Node(token="x"),
                                                                Node(token="{}", children=(Node(token="x"),)),
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                Node(token="{}", children=(Node(token="x"),)),
                            ),
                        ),
                        Node(token=r"\right", delimiter=")"),
                    ),
                    delimiter="(",
                ),
            ],
            id="issue-78-3",
        ),
        pytest.param(
            r"\log_2{x}",
            [
                Node(token="_", children=(Node(token=r"\log"), Node(token="2"))),
                Node(token="{}", children=(Node(token="x"),)),
            ],
            id="logarithm-with-base",
        ),
        pytest.param(
            r"\sqrt[]{3}",
            [Node(token=r"\sqrt", children=(Node(token="{}", children=(Node(token="3"),)),))],
            id="issue-79-empty-root",
        ),
        pytest.param(
            r"\frac{3}{\frac{1}{2}{x}^{2}}",
            [
                Node(
                    token=r"\frac",
                    children=(
                        Node(token="{}", children=(Node(token="3"),)),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(token="{}", children=(Node(token="1"),)),
                                        Node(token="{}", children=(Node(token="2"),)),
                                    ),
                                ),
                                Node(
                                    token="^",
                                    children=(
                                        Node(token="{}", children=(Node(token="x"),)),
                                        Node(token="{}", children=(Node(token="2"),)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
            ],
            id="issue-79-exponent-after-fraction",
        ),
        pytest.param(
            r"\frac{3}{\frac{1}{2}{x}^{2}-\frac{3\sqrt[]{3}}{2}x+3}",
            [
                Node(
                    token=r"\frac",
                    children=(
                        Node(token="{}", children=(Node(token="3"),)),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(token="{}", children=(Node(token="1"),)),
                                        Node(token="{}", children=(Node(token="2"),)),
                                    ),
                                ),
                                Node(
                                    token="^",
                                    children=(
                                        Node(token="{}", children=(Node(token="x"),)),
                                        Node(token="{}", children=(Node(token="2"),)),
                                    ),
                                ),
                                Node(token="-"),
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(
                                            token="{}",
                                            children=(
                                                Node(token="3"),
                                                Node(
                                                    token=r"\sqrt",
                                                    children=(Node(token="{}", children=(Node(token="3"),)),),
                                                ),
                                            ),
                                        ),
                                        Node(token="{}", children=(Node(token="2"),)),
                                    ),
                                ),
                                Node(token="x"),
                                Node(token="+"),
                                Node(token="3"),
                            ),
                        ),
                    ),
                )
            ],
            id="issue-79",
        ),
        pytest.param(
            "^3", [Node(token="^", children=(Node(token=""), Node(token="3")))], id="superscript-without-base-works"
        ),
        pytest.param(
            "_3", [Node(token="_", children=(Node(token=""), Node(token="3")))], id="subscript-without-base-works"
        ),
        pytest.param(
            r"\lim_{x \to +\infty} f(x)",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\lim"),
                        Node(
                            token="{}",
                            children=(Node(token="x"), Node(token=r"\to"), Node(token="+"), Node(token=r"\infty")),
                        ),
                    ),
                ),
                Node(token="f"),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
            ],
            id="limit-at-plus-infinity",
        ),
        pytest.param(
            r"\inf_{x > s}f(x)",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\inf"),
                        Node(token="{}", children=(Node(token="x"), Node(token=">"), Node(token="s"))),
                    ),
                ),
                Node(token="f"),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
            ],
            id="inf",
        ),
        pytest.param(
            r"\sup_{x \in \mathbb{R}}f(x)",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\sup"),
                        Node(token="{}", children=(Node(token="x"), Node(token=r"\in"), Node(token="&#x0211D;"))),
                    ),
                ),
                Node(token="f"),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
            ],
            id="sup",
        ),
        pytest.param(
            r"\max_{x \in [a,b]}f(x)",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\max"),
                        Node(
                            token="{}",
                            children=(
                                Node(token="x"),
                                Node(token=r"\in"),
                                Node(token="["),
                                Node(token="a"),
                                Node(token=","),
                                Node(token="b"),
                                Node(token="]"),
                            ),
                        ),
                    ),
                ),
                Node(token="f"),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
            ],
            id="max",
        ),
        pytest.param(
            r"\min_{x \in [\alpha,\beta]}f(x)",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\min"),
                        Node(
                            token="{}",
                            children=(
                                Node(token="x"),
                                Node(token=r"\in"),
                                Node(token="["),
                                Node(token=r"\alpha"),
                                Node(token=","),
                                Node(token=r"\beta"),
                                Node(token="]"),
                            ),
                        ),
                    ),
                ),
                Node(token="f"),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
            ],
            id="min",
        ),
        pytest.param(
            r"\int\limits_{0}^{\pi}",
            [
                Node(
                    token="_^",
                    children=(
                        Node(token=r"\int"),
                        Node(token="{}", children=(Node(token="0"),)),
                        Node(token="{}", children=(Node(token=r"\pi"),)),
                    ),
                    modifier=r"\limits",
                ),
            ],
            id="issue-76",
        ),
        pytest.param(
            r"\sum_{\substack{1\le i\le n\\ i\ne j}}",
            [
                Node(
                    token="_",
                    children=(
                        Node(token=r"\sum"),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\substack",
                                    children=(
                                        Node(token="1"),
                                        Node(token=r"\le"),
                                        Node(token="i"),
                                        Node(token=r"\le"),
                                        Node(token="n"),
                                        Node(token=r"\\"),
                                        Node(token="i"),
                                        Node(token=r"\ne"),
                                        Node(token="j"),
                                    ),
                                    alignment="",
                                ),
                            ),
                        ),
                    ),
                )
            ],
            id="issue-75",
        ),
        pytest.param(
            r"\mathrm{AA}",
            [Node(token=r"\mathrm", children=(Node(token="{}", children=(Node(token="A"), Node(token="A"))),))],
            id="issue-94",
        ),
        pytest.param(
            r"(1+(x-y)^{2})",
            [
                Node(token="("),
                Node(token="1"),
                Node(token="+"),
                Node(token="("),
                Node(token="x"),
                Node(token="-"),
                Node(token="y"),
                Node(token="^", children=(Node(token=")"), Node(token="{}", children=(Node(token="2"),)))),
                Node(token=")"),
            ],
            id="issue-96",
        ),
        pytest.param(
            r"p_{\max}",
            [Node(token="_", children=(Node(token="p"), Node(token="{}", children=(Node(token=r"\max"),))))],
            id="issue-98",
        ),
        pytest.param(
            r"\vec{AB}",
            [Node(token=r"\vec", children=(Node(token="{}", children=(Node(token="A"), Node(token="B"))),))],
            id="issue-103",
        ),
        pytest.param(r"\max f", [Node(token=r"\max"), Node(token="f")], id="issue-108-1"),
        pytest.param(
            r"\max \{a, b, c\}",
            [
                Node(token=r"\max"),
                Node(token=r"\{"),
                Node(token="a"),
                Node(token=","),
                Node(token="b"),
                Node(token=","),
                Node(token="c"),
                Node(token=r"\}"),
            ],
            id="issue-108-2",
        ),
        pytest.param(
            r"\min{(x, y)}",
            [
                Node(token=r"\min"),
                Node(
                    token="{}",
                    children=(Node(token="("), Node(token="x"), Node(token=","), Node(token="y"), Node(token=")")),
                ),
            ],
            id="issue-108-3",
        ),
        pytest.param(
            r"x = {-b \pm \sqrt{b^2-4ac} \over 2a}",
            [
                Node(token="x"),
                Node(token="="),
                Node(
                    token="{}",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(
                                Node(
                                    token="{}",
                                    children=(
                                        Node(token="-"),
                                        Node(token="b"),
                                        Node(token=r"\pm"),
                                        Node(
                                            token=r"\sqrt",
                                            children=(
                                                Node(
                                                    token="{}",
                                                    children=(
                                                        Node(token="^", children=(Node(token="b"), Node(token="2"))),
                                                        Node(token="-"),
                                                        Node(token="4"),
                                                        Node(token="a"),
                                                        Node(token="c"),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                Node(token="{}", children=(Node(token="2"), Node(token="a"))),
                            ),
                        ),
                    ),
                ),
            ],
            id="quadratic-equation",
        ),
        pytest.param(
            r"\binom{2}{3}",
            [
                Node(
                    token=r"\binom",
                    children=(
                        Node(token="{}", children=(Node(token="2"),)),
                        Node(token="{}", children=(Node(token="3"),)),
                    ),
                )
            ],
            id="binomial",
        ),
        pytest.param(
            r"\overline{a}",
            [Node(token=r"\overline", children=(Node(token="{}", children=(Node(token="a"),)),))],
            id="overline",
        ),
        pytest.param(
            r"\bar{a}",
            [Node(token=r"\bar", children=(Node(token="{}", children=(Node(token="a"),)),))],
            id="bar",
        ),
        pytest.param(
            r"\underline{a}",
            [Node(token=r"\underline", children=(Node(token="{}", children=(Node(token="a"),)),))],
            id="underline",
        ),
        pytest.param(
            r"\overrightarrow{a}",
            [Node(token=r"\overrightarrow", children=(Node(token="{}", children=(Node(token="a"),)),))],
            id="overrightarrow",
        ),
        pytest.param(r"\text{Let}", [Node(token=r"\text", text="Let")], id="text"),
        pytest.param(
            r"F(a,n)=\overset{a-a-a\cdots-a}{}ntext{个}a",
            [
                Node(token="F"),
                Node(token="("),
                Node(token="a"),
                Node(token=","),
                Node(token="n"),
                Node(token=")"),
                Node(token="="),
                Node(
                    token=r"\overset",
                    children=(
                        Node(token="{}", children=()),
                        Node(
                            token="{}",
                            children=(
                                Node(token="a"),
                                Node(token="-"),
                                Node(token="a"),
                                Node(token="-"),
                                Node(token="a"),
                                Node(token=r"\cdots"),
                                Node(token="-"),
                                Node(token="a"),
                            ),
                        ),
                    ),
                ),
                Node(token="n"),
                Node(token="t"),
                Node(token="e"),
                Node(token="x"),
                Node(token="t"),
                Node(token="{}", children=(Node(token="个"),)),
                Node(token="a"),
            ],
            id="issue-125-overset",
        ),
        pytest.param(
            r"|\hspace1em|\hspace{10ex}|",
            [
                Node(token="|"),
                Node(token=r"\hspace", attributes={"width": "1em"}),
                Node(token="|"),
                Node(token=r"\hspace", attributes={"width": "10ex"}),
                Node(token="|"),
            ],
            id="issue-129-hspace",
        ),
        pytest.param(
            "f'(x) = 2x, f''(x) = 2",
            [
                Node(token="^", children=(Node(token="f"), Node(token=r"\prime"))),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
                Node(token="="),
                Node(token="2"),
                Node(token="x"),
                Node(token=","),
                Node(token="^", children=(Node(token="f"), Node(token=r"\dprime"))),
                Node(token="("),
                Node(token="x"),
                Node(token=")"),
                Node(token="="),
                Node(token="2"),
            ],
            id="prime",
        ),
        pytest.param(
            r"{a \above 1pt b} + {c \above {1.5pt} d}",
            [
                Node(
                    token="{}",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(Node(token="a"), Node(token="b")),
                            attributes={"linethickness": "1pt"},
                        ),
                    ),
                ),
                Node(token="+"),
                Node(
                    token="{}",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(Node(token="c"), Node(token="d")),
                            attributes={"linethickness": "1.5pt"},
                        ),
                    ),
                ),
            ],
            id="above",
        ),
        pytest.param(
            r"a \atop {b \atopwithdelims \{ \} c}",
            [
                Node(
                    token=r"\frac",
                    children=(
                        Node(token="a"),
                        Node(
                            token="{}",
                            children=(
                                Node(
                                    token=r"\frac",
                                    children=(
                                        Node(token="b"),
                                        Node(token="c"),
                                    ),
                                    attributes={"linethickness": "0"},
                                    delimiter=(r"\{", r"\}"),
                                ),
                            ),
                        ),
                    ),
                    attributes={"linethickness": "0"},
                ),
            ],
            id="atop-and-atopwithdelims",
        ),
        pytest.param(
            r"{a \abovewithdelims [ ] 1pt b} + {c \abovewithdelims . . {1.5pt} d}",
            [
                Node(
                    token="{}",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(
                                Node(token="a"),
                                Node(token="b"),
                            ),
                            attributes={"linethickness": "1pt"},
                            delimiter=("[", "]"),
                        ),
                    ),
                ),
                Node(token="+"),
                Node(
                    token="{}",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(
                                Node(token="c"),
                                Node(token="d"),
                            ),
                            attributes={"linethickness": "1.5pt"},
                            delimiter=(".", "."),
                        ),
                    ),
                ),
            ],
            id="abovewithdelims",
        ),
        # We don't want \Huge or \huge to make its siblings as children as it breaks groupings on deep-nesting
        pytest.param(
            r"[{[\Huge[\huge[[}[",
            [
                Node(token="["),
                Node(
                    token="{}",
                    children=(
                        Node(token="["),
                        Node(token=r"\Huge"),
                        Node(token="["),
                        Node(token=r"\huge"),
                        Node(token="["),
                        Node(token="["),
                    ),
                ),
                Node(token="["),
            ],
            id="huge",
        ),
        pytest.param(
            r"X_\mathrm{min}",
            [
                Node(
                    token="_",
                    children=(
                        Node(token="X"),
                        Node(
                            token=r"\mathrm",
                            children=(Node(token="{}", children=(Node(token="m"), Node(token="i"), Node(token="n"))),),
                        ),
                    ),
                )
            ],
            id="issue-203-1",
        ),
        pytest.param(
            r"a\mathop{t}b\mathop{t}c",
            [
                Node(token="a"),
                Node(token=r"\mathop", children=(Node(token="{}", children=(Node(token="t"),)),)),
                Node(token="b"),
                Node(token=r"\mathop", children=(Node(token="{}", children=(Node(token="t"),)),)),
                Node(token="c"),
            ],
            id="issue-203-2",
        ),
        pytest.param(r"\hbox{E=mc^2}", [Node(token=r"\hbox", text="E=mc^2")], id="hbox"),
        pytest.param(
            r"\style{color:red}{x+1}",
            [
                Node(
                    token="{}",
                    children=(Node(token="x"), Node(token="+"), Node(token="1")),
                    attributes={"style": "color:red"},
                )
            ],
            id="style",
        ),
        pytest.param(
            r"\sideset{_1^2}{_3^4}\sum",
            [
                Node(
                    token=r"\sideset",
                    children=(
                        Node(
                            token="_^",
                            children=(
                                Node(
                                    token=r"\vphantom",
                                    children=(Node(token=r"\sum", attributes={"movablelimits": "false"}),),
                                ),
                                Node(token="1"),
                                Node(token="2"),
                            ),
                        ),
                        Node(
                            token="_^",
                            children=(
                                Node(token=r"\sum", attributes={"movablelimits": "false"}),
                                Node(token="3"),
                                Node(token="4"),
                            ),
                        ),
                    ),
                )
            ],
            id="sideset",
        ),
        pytest.param(
            r"\sideset{^2}{_3}\sum",
            [
                Node(
                    token=r"\sideset",
                    children=(
                        Node(
                            token="^",
                            children=(
                                Node(
                                    token=r"\vphantom",
                                    children=(Node(token=r"\sum", attributes={"movablelimits": "false"}),),
                                ),
                                Node(token="2"),
                            ),
                        ),
                        Node(
                            token="_",
                            children=(
                                Node(token=r"\sum", attributes={"movablelimits": "false"}),
                                Node(token="3"),
                            ),
                        ),
                    ),
                )
            ],
            id="sideset-2",
        ),
        pytest.param(
            r"\root 3 \of x", [Node(token=r"\root", children=(Node(token="x"), Node(token="3")))], id="root-of"
        ),
        pytest.param(
            r"\root n+1 \of x + 2",
            [
                Node(
                    token=r"\root",
                    children=(
                        Node(token="x"),
                        Node(token="{}", children=(Node(token="n"), Node(token="+"), Node(token="1"))),
                    ),
                ),
                Node(token="+"),
                Node(token="2"),
            ],
            id="root-of-multiple",
        ),
        pytest.param(
            r"\root \of x",
            [Node(token=r"\root", children=(Node(token="x"), Node(token="{}", children=())))],
            id="root-of-without-root",
        ),
        pytest.param(
            r"\skew7\hat a\skew{8}\hat b",
            [
                Node(
                    token=r"\skew",
                    children=(Node(token=r"\hat", children=(Node(token="a"),)),),
                    attributes={"width": "0.389em"},
                ),
                Node(
                    token=r"\skew",
                    children=(Node(token=r"\hat", children=(Node(token="b"),)),),
                    attributes={"width": "0.444em"},
                ),
            ],
            id="skew-hat",
        ),
        pytest.param(r"\xleftarrow x", [Node(token=r"\xleftarrow", children=(Node(token="x"),))], id="xleftarrow"),
        pytest.param(
            r"\xleftarrow[y] x",
            [Node(token=r"\xleftarrow", children=(Node(token="{}", children=(Node(token="y"),)), Node(token="x")))],
            id="xleftarrow-with-argument",
        ),
        pytest.param(r"\xrightarrow x", [Node(token=r"\xrightarrow", children=(Node(token="x"),))], id="xrightarrow"),
        pytest.param(
            r"\xrightarrow[y] x",
            [Node(token=r"\xrightarrow", children=(Node(token="{}", children=(Node(token="y"),)), Node(token="x")))],
            id="xrightarrow-with-argument",
        ),
        pytest.param(
            r"\not \in \not\ni \not a \not\equiv \not\operatorname{R}\not",
            [
                Node(token=r"\nin"),
                Node(token=r"\nni"),
                Node(token=r"\not"),
                Node(token="a"),
                Node(token=r"\nequiv"),
                Node(token=r"\not"),
                Node(token=r"\operatorname{R}"),
                Node(token=r"\not"),
            ],
            id="not",
        ),
        pytest.param(
            "x_1'",
            [
                Node(
                    token="_^",
                    children=(Node(token="x"), Node(token="1"), Node(token="\\prime")),
                ),
            ],
            id="issue-392-subscript",
        ),
        pytest.param(
            "x'^2",
            [
                Node(
                    token="^",
                    children=(
                        Node(token="x"),
                        Node(
                            token="{}",
                            children=(Node(token="\\prime"), Node(token="2")),
                        ),
                    ),
                )
            ],
            id="issue-392-superscript",
        ),
        pytest.param(
            r"\genfrac(){0pt}{1}{a}{b}+c",
            [
                Node(
                    token=r"\genfrac",
                    children=(
                        Node(token="{}", children=(Node(token="a"),)),
                        Node(token="{}", children=(Node(token="b"),)),
                    ),
                    delimiter=("(", ")"),
                    attributes={"linethickness": "0pt"},
                    modifier=r"\textstyle",
                ),
                Node(token="+"),
                Node(token="c"),
            ],
            id="issue-677-genfrac-and-rest",
        ),
        pytest.param(r"\begin", [Node(token=r"\begin")], id="issue-663-begin-without-name"),
        pytest.param(r"\beginx", [Node(token=r"\beginx")], id="issue-663-command-named-begin-something"),
        pytest.param(r"\verbab", [Node(token=r"\verbab")], id="issue-663-command-named-verb-something"),
        pytest.param(r"x\not", [Node(token="x"), Node(token=r"\not")], id="issue-663-not-at-the-end"),
        pytest.param(
            r"\def\a{x}" + r"\a" * 101,
            [Node(token="x")] * 101,
            id="issue-663-macro-used-more-times-than-the-depth-limit",
        ),
        pytest.param(
            r"\def\a{x}" + r"\a" * 60 + "{" + r"\a" * 60 + "}",
            [Node(token="x")] * 60 + [Node(token="{}", children=(Node(token="x"),) * 60)],
            id="issue-663-macro-used-in-and-outside-a-group",
        ),
        pytest.param(
            r"\def\A{ab}x^\A",
            [Node(token="^", children=(Node(token="x"), Node(token="a"))), Node(token="b")],
            id="issue-678-macro-as-superscript",
        ),
        pytest.param(
            r"\def\A{ab}\sqrt\A",
            [Node(token=r"\sqrt", children=(Node(token="a"),)), Node(token="b")],
            id="issue-678-macro-as-radicand",
        ),
        pytest.param(
            r"\genfrac{(}{)}{0pt}{1}{a}{b}",
            [
                Node(
                    token=r"\genfrac",
                    children=(
                        Node(token="{}", children=(Node(token="a"),)),
                        Node(token="{}", children=(Node(token="b"),)),
                    ),
                    delimiter=("(", ")"),
                    attributes={"linethickness": "0pt"},
                    modifier=r"\textstyle",
                ),
            ],
            id="issue-664-genfrac-braced-delimiters",
        ),
        pytest.param(
            r"\genfrac{}{}{}{}{a}{b}",
            [
                Node(
                    token=r"\genfrac",
                    children=(
                        Node(token="{}", children=(Node(token="a"),)),
                        Node(token="{}", children=(Node(token="b"),)),
                    ),
                    delimiter=(".", "."),
                ),
            ],
            id="issue-664-genfrac-empty-arguments",
        ),
        pytest.param(
            r"\begin{array}[t]{c} a \end{array}",
            [Node(token=r"\array", children=(Node(token="a"),), alignment="c")],
            id="issue-665-array-position",
        ),
        pytest.param(
            r"\begin{array}\end{array}",
            [Node(token=r"\array", children=(), alignment="")],
            id="empty-array-environment",
        ),
        pytest.param(
            r"\begin{array}[t]{c} a \over b \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(Node(token=r"\frac", children=(Node(token="a"), Node(token="b"))),),
                    alignment="c",
                )
            ],
            id="over-after-the-position-and-the-column-specification",
        ),
        pytest.param(
            r"\begin{array}{c} a \over b \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(Node(token=r"\frac", children=(Node(token="a"), Node(token="b"))),),
                    alignment="c",
                )
            ],
            id="over-after-the-column-specification",
        ),
        pytest.param(
            r"\begin{array}{c} ^2 \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(Node(token="^", children=(Node(token=""), Node(token="2"))),),
                    alignment="c",
                )
            ],
            id="superscript-after-the-column-specification",
        ),
        pytest.param(
            r"\begin{array}[b]{c} ' \end{array}",
            [
                Node(
                    token=r"\array",
                    children=(Node(token="^", children=(Node(token=""), Node(token=r"\prime"))),),
                    alignment="c",
                )
            ],
            id="prime-after-the-position-and-the-column-specification",
        ),
        pytest.param(
            r"\begin{matrix*}[r] a \over b \end{matrix*}",
            [
                Node(
                    token=r"\matrix*",
                    children=(Node(token=r"\frac", children=(Node(token="a"), Node(token="b"))),),
                    alignment="r",
                )
            ],
            id="over-after-the-alignment-option",
        ),
        pytest.param(
            r"\begin{matrix*}[r] ^2 \end{matrix*}",
            [
                Node(
                    token=r"\matrix*",
                    children=(Node(token="^", children=(Node(token=""), Node(token="2"))),),
                    alignment="r",
                )
            ],
            id="superscript-after-the-alignment-option",
        ),
        pytest.param(
            r"\begin{array}[{]}]{c} a \end{array}",
            [Node(token=r"\array", children=(Node(token="a"),), alignment="c")],
            id="issue-665-array-position-with-a-bracket-in-braces",
        ),
        pytest.param(
            r"\begin{matrix} {x+c} \over b \end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(
                            token=r"\frac",
                            children=(
                                Node(token="{}", children=(Node(token="x"), Node(token="+"), Node(token="c"))),
                                Node(token="b"),
                            ),
                        ),
                    ),
                    alignment="",
                )
            ],
            id="over-after-a-group-that-is-not-a-column-specification",
        ),
        pytest.param(
            r"\begin{matrix} {l} x \end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(Node(token="{}", children=(Node(token="l"),)), Node(token="x")),
                    alignment="",
                )
            ],
            id="matrix-has-no-column-specification",
        ),
        pytest.param(
            r"\begin{array}{@{}c@{}} a \end{array}",
            [Node(token=r"\array", children=(Node(token="a"),), alignment="c")],
            id="column-specification-with-other-column-types",
        ),
        pytest.param(
            r"\def\x{cc} \begin{array}{\x} a & b \end{array}",
            [Node(token=r"\array", children=(Node(token="a"), Node(token="&"), Node(token="b")), alignment="cc")],
            id="column-specification-from-a-macro",
        ),
        pytest.param(
            r"\begin{subarray}{c} a \end{subarray}",
            [Node(token=r"\subarray", children=(Node(token="a"),), alignment="c")],
            id="subarray-column-specification",
        ),
        pytest.param(
            r"a \atopwithdelims\langle\| b",
            [
                Node(
                    token=r"\frac",
                    children=(Node(token="a"), Node(token="b")),
                    delimiter=(r"\langle", r"\|"),
                    attributes={"linethickness": "0"},
                )
            ],
            id="issue-681-atopwithdelims-commands",
        ),
        pytest.param(
            r"x^\not= y",
            [
                Node(token="^", children=(Node(token="x"), Node(token=r"\not"))),
                Node(token="="),
                Node(token="y"),
            ],
            id="issue-682-not-as-superscript",
        ),
        pytest.param(
            r"x^{\not}= y",
            [
                Node(token="^", children=(Node(token="x"), Node(token="{}", children=(Node(token=r"\not"),)))),
                Node(token="="),
                Node(token="y"),
            ],
            id="issue-682-not-before-closing-brace",
        ),
        pytest.param(
            r"\left(\not\right)x",
            [
                Node(
                    token=r"\left",
                    children=(Node(token=r"\not"), Node(token=r"\right", delimiter=")")),
                    delimiter="(",
                ),
                Node(token="x"),
            ],
            id="issue-682-not-before-right",
        ),
        pytest.param(
            r"\not\not\in x",
            [Node(token=r"\not"), Node(token=r"\not"), Node(token=r"\in"), Node(token="x")],
            id="issue-682-not-not",
        ),
        pytest.param(r"{\not\in}", [Node(token="{}", children=(Node(token=r"\nin"),))], id="issue-682-not-in-braces"),
        pytest.param(
            r"\skew{2}{\tilde}{b}c",
            [
                Node(
                    token=r"\skew",
                    children=(Node(token=r"\tilde", children=(Node(token="b"),)),),
                    attributes={"width": "0.111em"},
                ),
                Node(token="c"),
            ],
            id="issue-684-skew-three-arguments",
        ),
        pytest.param(r"\skew1ab", [_skew_definition(Node(token="a"), base="b")], id="issue-684-skew-not-an-accent"),
        pytest.param(
            r"\skew1{\hat x}y",
            [_skew_definition(Node(token=r"\hat", children=(Node(token="x"),)), base="y")],
            id="issue-684-skew-accent-with-its-own-base",
        ),
        pytest.param(
            r"\skew1\rm ab",
            [_skew_definition(Node(token=r"\rm"), base="a"), Node(token="b")],
            id="issue-684-skew-switch-stays-inside",
        ),
        pytest.param(
            r"\skew1{x^}a",
            [
                _skew_definition(
                    Node(token="^", children=(Node(token="x"), _skew_base("a"))),
                    base=None,
                )
            ],
            id="issue-684-skew-accent-takes-the-base",
        ),
        pytest.param(
            r"\skew1{\color{red}\hat}a",
            [
                _skew_definition(
                    Node(
                        token=r"\color",
                        children=(Node(token=r"\hat", children=(_skew_base("a"),)),),
                        attributes={"mathcolor": "red"},
                    ),
                    base=None,
                )
            ],
            id="issue-684-skew-color-then-accent",
        ),
        pytest.param(
            r"\skew1\substack{a}b",
            [
                _skew_definition(Node(token=r"\substack", children=_skew_base("a").children, alignment=""), base=None),
                Node(token="b"),
            ],
            id="issue-684-skew-substack",
        ),
        pytest.param(
            r"\newcommand{\la}{\langle}a \atopwithdelims\la\| b",
            [
                Node(
                    token=r"\frac",
                    children=(Node(token="a"), Node(token="b")),
                    delimiter=(r"\langle", r"\|"),
                    attributes={"linethickness": "0"},
                )
            ],
            id="issue-681-atopwithdelims-macro",
        ),
        pytest.param(
            r"\skew1\sqrt{ab}",
            [
                Node(
                    token=r"\skew",
                    children=(Node(token=r"\sqrt", children=(Node(token="a"), Node(token="b"))),),
                    attributes={"width": "0.056em"},
                ),
            ],
            id="issue-684-skew-sqrt",
        ),
        pytest.param(
            r"\skew1\smash a",
            [
                Node(
                    token=r"\skew",
                    children=(Node(token=r"\smash", children=(Node(token="a"),)),),
                    attributes={"width": "0.056em"},
                ),
            ],
            id="issue-684-skew-smash",
        ),
        pytest.param(
            r"\mathit\mathrm{d}",
            [
                Node(token=r"\mathit", children=(Node(token=r"\mathrm", children=(Node(token="{}", children=()),)),)),
                Node(token="d"),
            ],
            id="issue-686-math-alphabet-argument-of-math-alphabet",
        ),
        pytest.param(
            r"\mathbf{\mathrm}d",
            [
                Node(
                    token=r"\mathbf",
                    children=(
                        Node(token="{}", children=(Node(token=r"\mathrm", children=(Node(token="{}", children=()),)),)),
                    ),
                ),
                Node(token="d"),
            ],
            id="issue-686-math-alphabet-ends-math-alphabet-argument",
        ),
        pytest.param(
            r"\mathrm\def\x{y}", [Node(token=r"\mathrm", children=())], id="issue-686-definition-as-font-argument"
        ),
        pytest.param(
            r"{\tt \operatorname{2}}",
            [
                Node(
                    token="{}",
                    children=(
                        Node(token=r"\tt", children=(Node(token=r"\operatorname"),)),
                        Node(token="{}", children=(Node(token="2"),)),
                    ),
                )
            ],
            id="issue-687-operatorname-as-unbraced-argument",
        ),
        # LaTeX looks for the [ of an optional argument before it expands a macro, so a macro that expands to [3]
        # is the argument: pdflatex sets \def\A{[3]}\sqrt\A x as \sqrt{[}3]x, not as \sqrt[3]x.
        pytest.param(
            r"\def\A{[3]}\sqrt\A x",
            [Node(token=r"\sqrt", children=(Node(token="["),)), Node(token="3"), Node(token="]"), Node(token="x")],
            id="issue-663-macro-after-sqrt-is-not-an-index",
        ),
        pytest.param(
            r"\def\A{[}\xrightarrow\A x]y",
            [
                Node(token=r"\xrightarrow", children=(Node(token="["),)),
                Node(token="x"),
                Node(token="]"),
                Node(token="y"),
            ],
            id="issue-663-macro-after-arrow-is-not-an-option",
        ),
        pytest.param(
            r"\def\A{[}\smash\A t]x",
            [
                Node(token=r"\smash", children=(Node(token="["),), attributes={"height": "0px", "depth": "0px"}),
                Node(token="t"),
                Node(token="]"),
                Node(token="x"),
            ],
            id="issue-663-macro-after-smash-is-not-an-option",
        ),
        pytest.param(
            r"\def\A{[r]}\begin{matrix*}\A a\end{matrix*}",
            [
                Node(
                    token=r"\matrix*",
                    children=(Node(token="["), Node(token="r"), Node(token="]"), Node(token="a")),
                    alignment="",
                )
            ],
            id="issue-663-macro-after-begin-is-not-an-option",
        ),
        pytest.param(
            r"\def\A{\sqrt[3]}\A x",
            [Node(token=r"\root", children=(Node(token="x"), Node(token="3")))],
            id="issue-663-index-inside-a-macro",
        ),
        # \not at the end of the formula stands for itself (#678), after a definition too: pdflatex sets \not\def\a{}
        # as \not.
        pytest.param(r"\not\def\a{}", [Node(token=r"\not")], id="issue-663-not-argument-is-a-definition"),
        pytest.param(
            r"\matrix{a & b} c",
            [
                Node(token=r"\matrix", children=(Node(token="a"), Node(token="&"), Node(token="b")), alignment=""),
                Node(token="c"),
            ],
            id="matrix-without-begin-and-end-before-more",
        ),
        pytest.param(
            r"\matrix a & b",
            [Node(token=r"\matrix", children=(Node(token="a"), Node(token="&"), Node(token="b")), alignment="")],
            id="matrix-without-braces",
        ),
        pytest.param(
            r"{\matrix}",
            [Node(token="{}", children=(Node(token=r"\matrix", children=(), alignment=""),))],
            id="matrix-without-braces-in-a-group",
        ),
        pytest.param(
            r"\def\b{{a & b}} \matrix\b",
            [Node(token=r"\matrix", children=(Node(token="a"), Node(token="&"), Node(token="b")), alignment="")],
            id="matrix-with-a-macro-for-its-body",
        ),
        pytest.param(
            r"\matrix{a \over b & c}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(token=r"\frac", children=(Node(token="a"), Node(token="b"))),
                        Node(token="&"),
                        Node(token="c"),
                    ),
                    alignment="",
                )
            ],
            id="over-within-a-cell-of-a-matrix-without-begin-and-end",
        ),
        pytest.param(
            r"\color{red} a \\ b",
            [
                Node(
                    token=r"\color",
                    children=(Node(token="a"), Node(token=r"\\"), Node(token="b")),
                    attributes={"mathcolor": "red"},
                )
            ],
            id="color-before-a-line-break-outside-a-table",
        ),
        pytest.param(
            r"a \\ ^2",
            [Node(token="a"), Node(token=r"\\"), Node(token="^", children=(Node(token=""), Node(token="2")))],
            id="superscript-after-a-line-break-outside-a-table",
        ),
    ],
)
def test_walk(latex: str, expected: list) -> None:
    assert walk(latex) == expected


def _macro_chain(length: int) -> tuple[str, str]:
    # Defines `length` macros, each expanding to the next and the last to \langle. Returns the definitions and the
    # first macro.
    names = [rf"\zz{a}{b}" for a in string.ascii_letters for b in string.ascii_letters][:length]
    definitions = "".join(rf"\def{name}{{{target}}}" for name, target in zip(names, [*names[1:], r"\langle"]))
    return definitions, names[0]


_OVER_THE_LIMIT = _macro_chain(MAX_MACRO_DEPTH + 1)


def test_fraction_delimiters_at_macro_depth_limit() -> None:
    # Each delimiter is expanded to the depth limit, so the limit holds for each one, not for the two together.
    definitions, first = _macro_chain(MAX_MACRO_DEPTH)
    assert walk(rf"{definitions}a \atopwithdelims{first}{first} b") == walk(r"a \atopwithdelims\langle\langle b")


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\def\zzx{\zzx}a \atopwithdelims\zzx. b", id="recursive-macro"),
        pytest.param(
            rf"{_OVER_THE_LIMIT[0]}\genfrac.{_OVER_THE_LIMIT[1]}{{0pt}}{{1}}{{a}}{{b}}",
            id="one-expansion-over-the-limit",
        ),
    ],
)
def test_fraction_delimiter_over_macro_depth_limit(latex: str) -> None:
    with pytest.raises(RecursionError, match=rf"^Maximum macro expansion depth \({MAX_MACRO_DEPTH}\) exceeded$"):
        walk(latex)


@pytest.mark.parametrize(
    "latex, exception",
    [
        pytest.param(r"\right)", ExtraLeftOrMissingRightError, id=r"missing-\left"),
        pytest.param(r"\left(x", ExtraLeftOrMissingRightError, id=r"missing-\right"),
        pytest.param(r"\middle|", ExtraLeftOrMissingRightError, id=r"missing-\left"),
        pytest.param(r"{ \over 2}", NumeratorNotFoundError, id="fraction-without-numerator"),
        pytest.param(r"{1 \over }", DenominatorNotFoundError, id="fraction-without-denominator"),
        pytest.param(r"1_", MissingSuperScriptOrSubscriptError, id="missing-subscript"),
        pytest.param(r"1^", MissingSuperScriptOrSubscriptError, id="missing-superscript"),
        pytest.param(r"1_2_3", DoubleSubscriptsError, id="double-subscript"),
        pytest.param(r"1^2^3", DoubleSuperscriptsError, id="double-superscript"),
        pytest.param(r"\genfrac(){1pt}4ab", InvalidStyleForGenfracError, id="invalid-style-for-genfrac"),
        pytest.param(r"\begin{array}\end{array1}", MissingEndError, id="missing-end"),
        pytest.param(r"\begin{matrix*}[xxx]\end{matrix*}", InvalidAlignmentError, id="invalid-alignment"),
        pytest.param(
            r"\begin{matrix} \sum \\ \limits_0 \end{matrix}",
            LimitsMustFollowMathOperatorError,
            id="limits-after-a-row-boundary",
        ),
        pytest.param(
            r"\begin{matrix} x^\color{red} a & c \end{matrix}", MissingEndError, id="unbraced-color-as-a-superscript"
        ),
        pytest.param(
            r"\begin{matrix} \frac\color{red} a & c \end{matrix}", MissingEndError, id="unbraced-color-as-a-numerator"
        ),
        pytest.param(
            r"\begin{matrix} \sqrt\color{red} a & c \end{matrix}", MissingEndError, id="unbraced-color-under-a-root"
        ),
        pytest.param(r"\matrix", NoAvailableTokensError, id="matrix-at-the-end"),
        pytest.param(
            r"\sum \\ \limits_0", LimitsMustFollowMathOperatorError, id="limits-after-a-line-break-outside-a-table"
        ),
        pytest.param(
            r"\begin{array}[t {c} a \end{array}", InvalidAlignmentError, id="issue-665-array-position-not-closed"
        ),
        pytest.param(r"\begin{matrix*}[r \end{matrix*}", InvalidAlignmentError, id="alignment-not-closed"),
        pytest.param(r"\begin{matrix*}[\def\x{r}", InvalidAlignmentError, id="alignment-not-closed-after-a-definition"),
        pytest.param(r"\begin{array}[t]{c}", MissingEndError, id="missing-end-after-the-options"),
        pytest.param(r"\begin{array}", MissingEndError, id="missing-end-after-begin"),
        pytest.param(r"\skew{}\hat b", InvalidWidthError, id="invalid-width"),
        pytest.param(r"\skew{X}\hat b", InvalidWidthError, id="invalid-width-not-number"),
        pytest.param(r"\skew1", NoAvailableTokensError, id="issue-684-skew-without-accent"),
        pytest.param(r"\skew1\hat", NoAvailableTokensError, id="issue-684-skew-without-base"),
        pytest.param(r"\skew1\color{red} a", NoAvailableTokensError, id="issue-684-skew-color"),
        pytest.param(r"\skew1\textcolor{red}{x}", NoAvailableTokensError, id="issue-684-skew-textcolor"),
        pytest.param(r"\skew1\textbf a", NoAvailableTokensError, id="issue-684-skew-textbf"),
        pytest.param(r"\skew1\text{ab}c", NoAvailableTokensError, id="issue-684-skew-text"),
        pytest.param(r"\skew1\left( a", ExtraLeftOrMissingRightError, id="issue-684-skew-left"),
        pytest.param(r"\skew1\big a", NoAvailableTokensError, id="issue-684-skew-big"),
        pytest.param(
            r"\newcommand{\h}[1]{\hat{#1}}\skew1\h", NoAvailableTokensError, id="issue-684-skew-macro-without-base"
        ),
        pytest.param(r"{\skew1\hat}x", NoAvailableTokensError, id="issue-684-skew-base-at-closing-brace"),
        pytest.param(r"{\skew1}a", NoAvailableTokensError, id="issue-684-skew-accent-at-closing-brace"),
        pytest.param(r"\frac{\skew1}{y}", NoAvailableTokensError, id="issue-684-skew-in-a-numerator"),
        # A script lets its operand's own error through (#663), so this is not a missing superscript.
        pytest.param(r"x^{\skew1}y", NoAvailableTokensError, id="issue-684-skew-in-a-superscript"),
        pytest.param(r"\skew1}a", NoAvailableTokensError, id="issue-684-skew-extra-closing-brace"),
        pytest.param(r"{\skew1", NoAvailableTokensError, id="issue-684-skew-in-an-unclosed-group"),
        pytest.param(r"\left(\skew1\hat\right)", NoAvailableTokensError, id="issue-684-skew-base-at-right"),
        pytest.param(r"\sqrt[\skew1\hat]{x}", NoAvailableTokensError, id="issue-684-skew-base-at-closing-bracket"),
        pytest.param(r"\skew1\hat&b", NoAvailableTokensError, id="issue-684-skew-base-at-ampersand"),
        pytest.param(r"\begin{matrix}\skew1&b\end{matrix}", NoAvailableTokensError, id="issue-684-skew-in-a-cell"),
        pytest.param(r"\skew1\hskip a", NoAvailableTokensError, id="issue-684-skew-dimension-accent"),
        pytest.param(r"\skew1{\colorbox{red}}a", NoAvailableTokensError, id="issue-684-skew-text-accent"),
        pytest.param(r"\skew1\leftroot a", NoAvailableTokensError, id="issue-684-skew-discarded-base"),
        pytest.param(r"\skew1\def a", NoAvailableTokensError, id="issue-684-skew-definition-accent"),
        pytest.param(r"\skew1\newcommand a", NoAvailableTokensError, id="issue-684-skew-newcommand-accent"),
        pytest.param(r"\skew1\newenvironment a", NoAvailableTokensError, id="issue-684-skew-newenvironment-accent"),
        pytest.param(r"\skew1\color a", NoAvailableTokensError, id="issue-684-skew-color-accent"),
        pytest.param(r"\sideset a", NoAvailableTokensError, id="sideset-without-its-arguments"),
        pytest.param(r"{\mathchoice}", NoAvailableTokensError, id="mathchoice-without-arguments"),
        pytest.param(r"{\mathchoice{a}}", NoAvailableTokensError, id="mathchoice-with-one-argument"),
        pytest.param(r"\mathchoice{a}{b}{c}", NoAvailableTokensError, id="mathchoice-with-three-arguments"),
        pytest.param(r"\skew1\sum\mathchoice", NoAvailableTokensError, id="issue-684-skew-mathchoice-base"),
        pytest.param(r"\skew1\genfrac}a", NoAvailableTokensError, id="issue-684-skew-base-is-a-closing-brace"),
        pytest.param(r"\skew1\sideset a", NoAvailableTokensError, id="issue-684-skew-sideset-accent"),
        pytest.param(r"\skew1\frac ab", NoAvailableTokensError, id="issue-684-skew-two-argument-accent"),
        pytest.param(r"\limits^{\pi}", LimitsMustFollowMathOperatorError, id="limits-must-follow-math-operator-blank"),
        pytest.param(r"5\limits^{\pi}", LimitsMustFollowMathOperatorError, id="limits-must-follow-math-operator"),
        pytest.param(r"x^2'", DoubleSuperscriptsError, id="issue-392"),
        pytest.param(r"\left", NoAvailableTokensError, id="issue-663-left-without-delimiter"),
        pytest.param(r"\left( x \right", NoAvailableTokensError, id="issue-663-right-without-delimiter"),
        pytest.param(r"\textcolor", NoAvailableTokensError, id="issue-663-textcolor-without-color"),
        pytest.param(r"\color", NoAvailableTokensError, id="issue-663-color-without-color"),
        pytest.param(r"\class", NoAvailableTokensError, id="issue-663-class-without-name"),
        pytest.param(r"\style", NoAvailableTokensError, id="issue-663-style-without-style"),
        pytest.param(r"\text", NoAvailableTokensError, id="issue-663-text-without-argument"),
        pytest.param(r"\fbox", NoAvailableTokensError, id="issue-663-fbox-without-argument"),
        pytest.param(r"\big", NoAvailableTokensError, id="issue-663-big-without-delimiter"),
        pytest.param(r"\href", NoAvailableTokensError, id="issue-663-href-without-url"),
        pytest.param(r"a \abovewithdelims", NoAvailableTokensError, id="issue-663-abovewithdelims-without-delimiters"),
        pytest.param(
            r"a \abovewithdelims(", NoAvailableTokensError, id="issue-663-abovewithdelims-without-second-delimiter"
        ),
        pytest.param(r"a \atopwithdelims", NoAvailableTokensError, id="issue-663-atopwithdelims-without-delimiters"),
        pytest.param(
            r"a \atopwithdelims(", NoAvailableTokensError, id="issue-663-atopwithdelims-without-second-delimiter"
        ),
        pytest.param(r"\genfrac", NoAvailableTokensError, id="issue-663-genfrac-without-delimiters"),
        pytest.param(r"\genfrac(", NoAvailableTokensError, id="issue-663-genfrac-without-second-delimiter"),
        pytest.param(r"\genfrac(){0pt}", NoAvailableTokensError, id="issue-663-genfrac-without-style"),
        pytest.param(r"\verb", NoAvailableTokensError, id="issue-663-verb-without-delimiter"),
        pytest.param(r"\verb|a", NoAvailableTokensError, id="issue-663-verb-without-closing-delimiter"),
        pytest.param(r"\newcommand", NoAvailableTokensError, id="issue-663-newcommand-without-name"),
        pytest.param(r"\newcommand{\a}", NoAvailableTokensError, id="issue-663-newcommand-without-body"),
        pytest.param(r"\newcommand{\a}[1]", NoAvailableTokensError, id="issue-663-newcommand-without-body-after-count"),
        pytest.param(
            r"\newcommand{\a}[1][x]", NoAvailableTokensError, id="issue-663-newcommand-without-body-after-default"
        ),
        pytest.param(r"\newcommand{\a}[1]{#1}\a", NoAvailableTokensError, id="issue-663-macro-without-argument"),
        pytest.param(r"\newenvironment{a}{}", NoAvailableTokensError, id="issue-663-newenvironment-without-end"),
        pytest.param(r"\DeclareMathOperator", NoAvailableTokensError, id="issue-663-declaremathoperator-without-name"),
        pytest.param(r"\def", NoAvailableTokensError, id="issue-663-def-without-name"),
        pytest.param(
            r"\newcommand{\foo}[x]{#1}\foo{b}", InvalidNumberOfArgumentsError, id="issue-663-newcommand-letter-count"
        ),
        pytest.param(r"\newcommand{\foo}[]{a}", InvalidNumberOfArgumentsError, id="issue-663-newcommand-empty-count"),
        pytest.param(
            r"\newenvironment{a}[x]{}{}", InvalidNumberOfArgumentsError, id="issue-663-newenvironment-letter-count"
        ),
        pytest.param(r"\def\a{\a}\a", MaxMacroDepthExceededError, id="issue-663-macro-recursion"),
        pytest.param(r"\kern{}", InvalidWidthError, id="issue-663-kern-empty-width"),
        pytest.param(r"\rule{}{1em}", InvalidWidthError, id="issue-663-rule-empty-width"),
        pytest.param(r"\raise{}{x}", InvalidWidthError, id="issue-663-raise-empty-dimension"),
        pytest.param(r"a \above{} b", InvalidWidthError, id="issue-663-above-empty-thickness"),
        pytest.param(r"\mathchoice{a}{b}{c}", NoAvailableTokensError, id="issue-663-mathchoice-three-arguments"),
        pytest.param(r"\sideset{a}{b}", NoAvailableTokensError, id="issue-663-sideset-two-arguments"),
        pytest.param(r"\skew{2}", NoAvailableTokensError, id="issue-663-skew-one-argument"),
        pytest.param(r"\xrightarrow\def\a{}", NoAvailableTokensError, id="issue-663-arrow-argument-is-a-definition"),
        pytest.param(r"\kern\def\a{}", NoAvailableTokensError, id="issue-663-kern-argument-is-a-definition"),
        pytest.param(r"\rule\def\a{}", NoAvailableTokensError, id="issue-663-rule-argument-is-a-definition"),
        pytest.param(r"\smash\def\a{}", NoAvailableTokensError, id="issue-663-smash-argument-is-a-definition"),
        pytest.param(r"\colorbox\def\a{}", NoAvailableTokensError, id="issue-663-colorbox-argument-is-a-definition"),
        pytest.param(r"\class{a}\def\a{}", NoAvailableTokensError, id="issue-663-class-argument-is-a-definition"),
        pytest.param(r"a \above\def\a{}", NoAvailableTokensError, id="issue-663-above-argument-is-a-definition"),
        pytest.param(r"\sqrt\def\a{}", NoAvailableTokensError, id="issue-663-sqrt-argument-is-a-definition"),
        pytest.param(
            r"\sqrt[2]\def\a{}", NoAvailableTokensError, id="issue-663-sqrt-with-index-argument-is-a-definition"
        ),
        pytest.param(r"\root 2 \of\def\a{}", NoAvailableTokensError, id="issue-663-root-argument-is-a-definition"),
        pytest.param(r"\not\frac", NoAvailableTokensError, id="issue-663-not-operand-without-arguments"),
        pytest.param(r"\not\text", NoAvailableTokensError, id="issue-663-not-operand-without-text"),
        pytest.param(r"x^\frac", NoAvailableTokensError, id="issue-663-superscript-without-arguments"),
        pytest.param(r"x_\text", NoAvailableTokensError, id="issue-663-subscript-without-text"),
        pytest.param(r"\def\A{{\A}}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-a-group"),
        pytest.param(
            r"\def\A{\frac\A1}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-an-argument"
        ),
        pytest.param(
            r"\def\A{\left(\A\right)}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-left-right"
        ),
        pytest.param(
            r"\newcommand{\A}{\sqrt\A}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-sqrt"
        ),
        pytest.param(r"\def\A{\not\A}\A", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-not"),
        pytest.param(
            r"\def\A{\begin{matrix}\A\end{matrix}}\A",
            MaxMacroDepthExceededError,
            id="issue-663-macro-recursion-through-an-environment",
        ),
        pytest.param(
            r"\newenvironment{r}{\begin{r}}{\end{r}}\begin{r}x\end{r}",
            MaxMacroDepthExceededError,
            id="issue-663-environment-recursion",
        ),
        pytest.param(
            r"\def\a{x}\def\b{\a\a}\def\c{\b\b}\def\d{\c\c}\def\e{\d\d}\def\f{\e\e}\def\g{\f\f}\def\h{\g\g}"
            r"\def\i{\h\h}\def\j{\i\i}\def\k{\j\j}\k",
            MaxMacroExpansionsExceededError,
            id="issue-663-macro-doubling",
        ),
        # each expansion doubles its second argument: 24 expansions would make 2**24 tokens
        pytest.param(
            r"\def\D#1#2{#1{#2#2}}" + r"\D{" * 24 + r"\F" + "}" * 24 + "{x}",
            MaxMacroExpansionsExceededError,
            id="issue-663-argument-doubling",
        ),
        pytest.param(r"{\mathrm}d", NoAvailableTokensError, id="issue-686-math-alphabet-takes-closing-brace"),
        pytest.param(r"\frac{\mathrm}{y}d", NoAvailableTokensError, id="issue-686-math-alphabet-ends-frac-argument"),
        pytest.param(r"{\boldsymbol}d", NoAvailableTokensError, id="issue-686-font-takes-closing-brace"),
        pytest.param(r"\mathrm{dx}\limits_x", LimitsMustFollowMathOperatorError, id="issue-686-limits-after-mathrm"),
        pytest.param(r"\mathbf{xy}\limits_z", LimitsMustFollowMathOperatorError, id="issue-686-limits-after-mathbf"),
        pytest.param(r"\Bbb{RC}\limits_x", LimitsMustFollowMathOperatorError, id="issue-686-limits-after-bbb"),
    ],
)
def test_error(latex: str, exception: Union[tuple[Any, ...], Any]) -> None:
    with pytest.raises(exception):
        walk(latex)


@pytest.mark.parametrize(
    "latex, expected",
    [
        pytest.param(
            r"\begin{matrix}\genfrac(){0pt}{1}{a}{b} & c \\ d\end{matrix}",
            [
                Node(
                    token=r"\matrix",
                    children=(
                        Node(
                            token=r"\genfrac",
                            children=(
                                Node(token="{}", children=(Node(token="a"),)),
                                Node(token="{}", children=(Node(token="b"),)),
                            ),
                            delimiter=("(", ")"),
                            attributes={"linethickness": "0pt"},
                            modifier=r"\textstyle",
                        ),
                        Node(token="&"),
                        Node(token="c"),
                        Node(token=r"\\"),
                        Node(token="d"),
                    ),
                    alignment="",
                )
            ],
            id="genfrac-then-cell-end",
        ),
    ],
)
def test_genfrac_in_cells(latex: str, expected: list) -> None:
    assert walk(latex) == expected


# \genfrac takes six arguments; pdflatex stops when the input, the group or the cell ends before the last.
@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\genfrac", id="no-arguments"),
        pytest.param(r"\genfrac(", id="one-delimiter"),
        pytest.param(r"\genfrac()", id="delimiters-only"),
        pytest.param(r"\genfrac(){0pt}", id="no-style"),
        pytest.param(r"\genfrac(){0pt}{1}", id="no-numerator"),
        pytest.param(r"\genfrac(){0pt}{1}{a}", id="no-denominator"),
        pytest.param(r"{\genfrac(", id="unclosed-group"),
        pytest.param(r"{\genfrac(}", id="group-ends-after-one-delimiter"),
        pytest.param(r"{\genfrac(}{0pt}{1}{a}{b}", id="closing-brace-as-delimiter"),
        pytest.param(r"\genfrac(}{0pt}{1}{a}{b}", id="stray-closing-brace-as-delimiter"),
        pytest.param(r"{\genfrac(){0pt}}", id="group-ends-before-style"),
        pytest.param(r"{\genfrac(){0pt}{1}{a}}", id="group-ends-before-denominator"),
        pytest.param(r"\genfrac(){0pt}{1}{a}}", id="closing-brace-as-denominator"),
        pytest.param(r"\frac{\genfrac(){0pt}{1}{a}}{y}", id="numerator-ends-before-denominator"),
        pytest.param(r"\frac{{\genfrac(){0pt}{1}{a}}}{y}", id="group-in-numerator-ends-before-denominator"),
        pytest.param(r"\frac{{\genfrac(}{0pt}{1}{a}{b}}{y}", id="group-in-numerator-ends-after-one-delimiter"),
        pytest.param(r"\left(\genfrac(\right)", id="right-as-delimiter"),
        pytest.param(r"\left(\genfrac(\right{0pt}{1}{a}{b}\right", id="right-as-delimiter-before-arguments"),
        pytest.param(r"\left(\genfrac(){0pt}{1}{a}\right)", id="right-as-denominator"),
        pytest.param(r"\sqrt[\genfrac(){0pt}{1}{a}]{b}", id="bracket-as-denominator"),
        pytest.param(r"\begin{matrix}\genfrac( & a\end{matrix}", id="cell-end-as-delimiter"),
        pytest.param(
            r"\begin{matrix}\genfrac(&{0pt}{1}{a}{b}\end{matrix}", id="cell-end-as-delimiter-before-arguments"
        ),
        pytest.param(r"\genfrac&&{0pt}{1}{a}{b}", id="ampersands-as-delimiters"),
        pytest.param(r"\begin{matrix}\genfrac(){0pt} & a\end{matrix}", id="cell-end-as-style"),
        pytest.param(r"\begin{matrix}\genfrac(){0pt}{1} & a \\ b & c\end{matrix}", id="cell-end-as-numerator"),
        pytest.param(r"\begin{matrix}\genfrac(){0pt}{1}{a} & a \\ b & c\end{matrix}", id="cell-end-as-denominator"),
        pytest.param(r"\begin{matrix}\genfrac(){0pt}{1}{a} \\ b\end{matrix}", id="row-end-as-denominator"),
        pytest.param(r"\begin{matrix}\genfrac(){0pt}{1}{a} \cr b\end{matrix}", id="cr-as-denominator"),
    ],
)
def test_genfrac_missing_argument_at_a_group_or_cell_end(latex: str) -> None:
    with pytest.raises(NoAvailableTokensError):
        walk(latex)


# An argument cannot be the end of a cell or a row: pdflatex stops there with "Misplaced \cr" or "Missing } inserted".
@pytest.mark.parametrize(
    "latex, exception",
    [
        pytest.param(r"\begin{matrix}\frac{a} & b \\ c & d\end{matrix}", NoAvailableTokensError, id="frac"),
        pytest.param(r"\begin{matrix}\sqrt & b \\ c & d\end{matrix}", NoAvailableTokensError, id="sqrt"),
        pytest.param(r"\begin{matrix}\frac{a} \\ c\end{matrix}", NoAvailableTokensError, id="row-end"),
        pytest.param(
            r"\begin{matrix}x^ & b \\ c & d\end{matrix}", MissingSuperScriptOrSubscriptError, id="superscript"
        ),
        pytest.param(
            r"\begin{matrix}\def\A{\genfrac}\frac\A(){0pt}{1}ab & a \\ b & c\end{matrix}",
            NoAvailableTokensError,
            id="macro-of-genfrac-as-numerator",
        ),
        pytest.param(
            r"\begin{matrix}\def\A{\genfrac(){0pt}}\frac\A{1}{a}{b} & a \\ b & c\end{matrix}",
            NoAvailableTokensError,
            id="macro-of-genfrac-and-delimiters-as-numerator",
        ),
        pytest.param(r"\begin{matrix}\def\A{x}\frac\A & b \\ c & d\end{matrix}", NoAvailableTokensError, id="macro"),
    ],
)
def test_argument_at_cell_end(latex: str, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        walk(latex)


# A command with two arguments needs both: pdflatex stops when the formula ends before the second, also after a macro
# read whole as the first (\def\A{ab}\frac\A is \frac{ab} with nothing after it).
@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\frac a", id="frac"),
        pytest.param(r"\binom a", id="binom"),
        pytest.param(r"\overset a", id="overset"),
        pytest.param(r"\def\A{ab}\frac\A", id="macro-read-whole"),
        pytest.param(r"\def\A{ab}\def\B{\A}\frac\B", id="macro-of-a-macro-read-whole"),
        pytest.param(r"\frac{\genfrac(){0pt}{}{a}{b}}", id="genfrac-as-the-only-argument"),
        pytest.param(r"\skew1\displaystyle a\frac1", id="one-digit"),
        pytest.param(r"\frac{\text{a {b}}{y}", id="unclosed-group-after-text"),
        pytest.param(r"\frac{\href{a{b}c}{y}", id="unclosed-group-after-href"),
        pytest.param(r"\frac{\begin%c{cases}x}{y}", id="comment-after-begin"),
    ],
)
def test_two_arguments_missing_one(latex: str) -> None:
    with pytest.raises(NoAvailableTokensError) as error:
        walk(latex)
    assert type(error.value) is NoAvailableTokensError


# \genfrac takes six arguments; pdflatex stops when the input or the group ends before the last.
@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\genfrac", id="no-arguments"),
        pytest.param(r"\genfrac(", id="one-delimiter"),
        pytest.param(r"\genfrac{", id="unclosed-brace"),
        pytest.param(r"\genfrac{}", id="one-empty-delimiter"),
        pytest.param(r"\genfrac{(", id="unclosed-delimiter"),
        pytest.param(r"\genfrac{(}", id="one-braced-delimiter"),
        pytest.param(r"\genfrac()", id="delimiters-only"),
        pytest.param(r"\genfrac(){0pt}", id="no-style"),
        pytest.param(r"\genfrac{(}{)}{0pt}", id="braced-delimiters-no-style"),
        pytest.param(r"\genfrac{}{}{0pt}", id="empty-delimiters-no-style"),
        pytest.param(r"\genfrac{}){0pt}", id="empty-left-delimiter-no-style"),
        pytest.param(r"\genfrac(){0pt}{1}", id="no-numerator"),
        pytest.param(r"\genfrac(){0pt}{1}{a}", id="no-denominator"),
        pytest.param(r"{\genfrac{(}{)}{0pt}}", id="no-style-in-group"),
        pytest.param(r"{\genfrac(", id="unclosed-group"),
        pytest.param(r"{\genfrac(}", id="group-ends-after-one-delimiter"),
        pytest.param(r"{\genfrac(}{0pt}{1}{a}{b}", id="closing-brace-as-delimiter"),
        pytest.param(r"\genfrac(}{0pt}{1}{a}{b}", id="stray-closing-brace-as-delimiter"),
        pytest.param(r"{\genfrac(){0pt}}", id="group-ends-before-style"),
        pytest.param(r"{\genfrac(){0pt}{1}{a}}", id="group-ends-before-denominator"),
        pytest.param(r"\genfrac(){0pt}{1}{a}}", id="closing-brace-as-denominator"),
        pytest.param(r"\left(\genfrac(\right)", id="right-as-delimiter"),
        pytest.param(r"\left(\genfrac(\right{0pt}{1}{a}{b}\right)", id="right-as-delimiter-before-arguments"),
        pytest.param(r"\left(\genfrac(){0pt}{1}{a}\right)", id="right-as-denominator"),
        pytest.param(r"\sqrt[\genfrac(){0pt}{1}{a}]{b}", id="bracket-as-denominator"),
    ],
)
def test_genfrac_missing_argument(latex: str) -> None:
    with pytest.raises(NoAvailableTokensError):
        walk(latex)


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param("\\begin\n{matrix}a&b\\end{matrix}", id="newline-after-begin"),
        pytest.param("\\begin\t{matrix}a&b\\end{matrix}", id="tab-after-begin"),
        pytest.param("\\begin%c\n{matrix}a&b\\end{matrix}", id="comment-after-begin"),
        pytest.param("\\begin{matrix}a&b\\end\n{matrix}", id="newline-after-end"),
        pytest.param("\\begin{matrix}a&b\\end%c\n{matrix}", id="comment-after-end"),
    ],
)
def test_begin_and_end_with_whitespace_or_a_comment(latex: str) -> None:
    # pdflatex sets each as \begin{matrix}a&b\end{matrix}
    assert walk(latex) == walk(r"\begin{matrix}a&b\end{matrix}")


def test_user_environment_after_a_newline() -> None:
    assert walk("\\newenvironment{r}{(}{)}\\begin\n{r}x\\end{r}") == walk(r"\newenvironment{r}{(}{)}\begin{r}x\end{r}")


def test_macro_tokens_limit() -> None:
    assert walk(r"\def\a{" + "x" * 100_000 + r"}\a") == [Node(token="x")] * 100_000
    with pytest.raises(
        MaxMacroExpansionsExceededError, match=r"^Macro expansions produced more than 100000 tokens$"
    ) as error:
        walk(r"\def\a{" + "x" * 100_001 + r"}\a")
    assert isinstance(error.value, RecursionError)


def test_macro_tokens_counted_together() -> None:
    latex = r"\def\a{" + "x" * 200 + r"}" + r"\a" * 500 + r"\def\b{x}"
    assert len(walk(latex)) == 100_000
    with pytest.raises(MaxMacroExpansionsExceededError, match=r"^Macro expansions produced more than 100000 tokens$"):
        walk(latex + r"\b")


def test_environment_tokens_count_toward_the_limit() -> None:
    definition = r"\newenvironment{e}{" + "x" * 50_000 + "}{}"
    assert len(walk(definition + r"\begin{e}\end{e}" * 2)) == 2
    with pytest.raises(MaxMacroExpansionsExceededError, match=r"^Macro expansions produced more than 100000 tokens$"):
        walk(definition + r"\begin{e}\end{e}" * 2 + r"\begin{e}\end{e}")


def test_nesting_limit_in_a_formula_with_macros() -> None:
    # a macro can nest its expansion again in each group it opens, so a formula that has expanded one may not nest
    # more than 200 deep (the formula's own walk is one level)
    assert walk(r"\def\a{x}\a" + "{" * 199 + "x" + "}" * 199)[0] == Node(token="x")
    with pytest.raises(
        MaxMacroDepthExceededError, match=r"^Maximum nesting depth \(200\) exceeded in a formula with macros$"
    ):
        walk(r"\def\a{x}\a" + "{" * 200 + "x" + "}" * 200)


def test_nesting_without_macros_is_not_limited() -> None:
    expected = Node(token="x")
    for _ in range(250):
        expected = Node(token="{}", children=(expected,))
    assert walk("{" * 250 + "x" + "}" * 250) == [expected]


def test_macro_recursion_error() -> None:
    with pytest.raises(MaxMacroDepthExceededError, match=r"^Maximum macro expansion depth \(100\) exceeded$") as error:
        walk(r"\def\a{\a}\a")
    assert isinstance(error.value, RecursionError)


def _nested_macros(count: int) -> str:
    names = [r"\level" + "".join(letters) for letters in product("abcdefghij", repeat=3)][:count]
    definitions = "".join(rf"\def{name}{{{inner}}}" for name, inner in zip(names, [*names[1:], "x"]))
    return definitions + names[0]


def test_macro_depth_limit() -> None:
    assert walk(_nested_macros(100)) == [Node(token="x")]
    with pytest.raises(MaxMacroDepthExceededError):
        walk(_nested_macros(101))


@pytest.mark.parametrize(
    ("definition", "use"),
    [
        pytest.param(r"\def\a{x}", r"\a", id="macro"),
        pytest.param(r"\newenvironment{e}{}{}", r"\begin{e}x\end{e}", id="environment"),
    ],
)
def test_macro_expansion_limit(definition: str, use: str) -> None:
    assert walk(definition + use * 1000) == [Node(token="x")] * 1000
    with pytest.raises(
        MaxMacroExpansionsExceededError, match=r"^Maximum number of macro expansions \(1000\) exceeded$"
    ) as error:
        walk(definition + use * 1001)
    assert isinstance(error.value, RecursionError)


@pytest.mark.parametrize(("inside", "error"), [pytest.param(499, False, id="1000"), pytest.param(500, True, id="1001")])
def test_macro_expansions_in_an_environment_count_toward_the_limit(inside: int, error: bool) -> None:
    latex = r"\newenvironment{e}{}{}\def\a{x}\begin{e}" + r"\a" * inside + r"\end{e}" + r"\a" * 500
    if error:
        with pytest.raises(MaxMacroExpansionsExceededError):
            walk(latex)
    else:
        assert walk(latex) == [Node(token="{}", children=(Node(token="x"),) * inside)] + [Node(token="x")] * 500


def _skew_through_macros(count: int) -> str:
    r"""\skew1 with its accent given through a chain of count macros, the last of which expands to \hat."""
    names = [rf"\macro{first}{second}" for first, second in itertools.product(string.ascii_lowercase, repeat=2)][:count]
    definitions = "".join(rf"\def{name}{{{body}}}" for name, body in zip(names, [*names[1:], r"\hat"]))
    return rf"{definitions}\skew1{names[0]} a"


def test_skew_accent_through_macros_to_the_depth_limit() -> None:
    assert walk(_skew_through_macros(MAX_MACRO_DEPTH)) == walk(r"\skew1\hat a")


def test_skew_accent_through_macros_past_the_depth_limit() -> None:
    with pytest.raises(RecursionError, match=rf"^Maximum macro expansion depth \({MAX_MACRO_DEPTH}\) exceeded$"):
        walk(_skew_through_macros(MAX_MACRO_DEPTH + 1))


def test_skew_accent_in_display() -> None:
    summation = Node(token="_", children=(Node(token=r"\sum"), Node(token="i")), modifier=r"\limits")
    assert walk(r"\skew1{\sum_i}a", display="block") == [_skew_definition(summation, base="a")]


def test_skew_in_a_macro_that_expands_to_itself() -> None:
    with pytest.raises(RecursionError, match=rf"^Maximum macro expansion depth \({MAX_MACRO_DEPTH}\) exceeded$"):
        walk(r"\def\h{\skew1{\h x}}\h a")


def test_skew_accent_macro_expanding_to_itself() -> None:
    with pytest.raises(RecursionError, match=rf"^Maximum macro expansion depth \({MAX_MACRO_DEPTH}\) exceeded$"):
        walk(r"\def\h{\h}\skew1\h a")
