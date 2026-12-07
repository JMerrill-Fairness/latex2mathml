import html
import string
from typing import Optional
from xml.etree.ElementTree import fromstring

import pytest

from latex2mathml.converter import Converter, convert, convert_to_element
from latex2mathml.exceptions import (
    ArgumentHasExtraCloseBraceError,
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    InvalidDelimiterError,
    InvalidUnicodeError,
    InvalidWidthError,
    LimitsMustFollowMathOperatorError,
    MaxMacroDepthExceededError,
    MaxMacroExpansionsExceededError,
    MissingEndError,
    NoAvailableTokensError,
    UseDoesNotMatchDefinitionError,
)
from latex2mathml.walker import MAX_MACRO_DEPTH


def _hbox_chain(levels: int) -> str:
    """Each macro uses the one before twice, inside \\hbox{$...$}: 2**(levels + 1) - 1 expansions in all."""
    names = [r"\c" + chr(97 + level % 26) + chr(97 + level // 26) for level in range(levels + 1)]
    definitions = "".join(rf"\def{name}{{\hbox{{${inner}{inner}$}}}}" for inner, name in zip(names, names[1:]))
    return rf"\def{names[0]}{{x}}" + definitions + names[-1]


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param("x", id="single-identifier"),
        pytest.param("xyz", id="multiple-identifier"),
        pytest.param("3", id="single-number"),
        pytest.param("333", id="multiple-numbers"),
        pytest.param("12.34", id="decimal-numbers"),
        pytest.param("12x", id="numbers-and-identifiers"),
        pytest.param("+", id="single-operator"),
        pytest.param("3-2", id="numbers-and-operators"),
        pytest.param(r"3 \times 2", id="numbers-and-operators-times"),
        pytest.param(r"3 \cdot 2", id="numbers-and-operators-cdot"),
        pytest.param(r"3 \div 2", id="numbers-and-operators-div"),
        pytest.param("3x*2", id="numbers-identifiers-and-operators"),
        pytest.param("{a}", id="single-group"),
        pytest.param("{a}{b}", id="multiple-groups"),
        pytest.param("{a+{b}}", id="inner-group"),
        pytest.param(r"1 \over 2", id="over"),
        pytest.param(r"{1 \over 2}", id="over-inside-braces"),
        pytest.param(r"\begin{matrix}a_{1} & b_{2} \\ c_{3} & d_{4} \end{matrix}", id="complex-matrix"),
        pytest.param(
            r"\left\{ \begin{array} { l } { 3x - 5y + 4z = 0} \\ { x - y + 8z = 0} \\ { 2x - 6y + z = 0} \end{array} "
            r"\right.",
            id="null-delimiter",
        ),
        pytest.param("a_b", id="subscript"),
        pytest.param("a^b", id="superscript"),
        pytest.param("a_b^c", id="subscript-and-superscript"),
        pytest.param("a^b_c", id="superscript-and-subscript"),
        pytest.param("{a_b}", id="subscript-within-curly-braces"),
        pytest.param("{a^b}", id="superscript-within-curly-braces"),
        pytest.param("a^{i+1}_3", id="superscript-subscript-and-curly-braces"),
        pytest.param(r"\frac{1}{2}", id="simple-fraction"),
        pytest.param(r"\sqrt{2}", id="square-root"),
        pytest.param(r"\sqrt[3]{2}", id="root"),
        pytest.param(r"\binom{2}{3}", id="binomial"),
        pytest.param(r"\left(x\right)", id="left-and-right"),
        pytest.param(r"\,", id="space"),
        pytest.param(r"\begin{matrix}a & b \\ c & d \end{matrix}", id="matrix"),
        pytest.param(r"\matrix{a & b \\ c & d}", id="matrix-without-begin-and-end"),
        pytest.param(r"\begin{matrix*}[r]a & b \\ c & d \end{matrix*}", id="matrix-with-alignment"),
        pytest.param(r"\begin{matrix}-a & b \\ c & d \end{matrix}", id="matrix-with-negative-sign"),
        pytest.param(r"\begin{pmatrix}a & b \\ c & d \end{pmatrix}", id="pmatrix"),
        pytest.param(r"\begin{array}{cr} 1 & 2 \\ 3 & 4 \end{array}", id="simple-array"),
        pytest.param(r"\begin{array}{c|rl} 1 & 2 & 3 \\ 4 & 5 & 6 \end{array}", id="array-with-vertical-bar"),
        pytest.param(
            r"\begin{array}{cr} 1 & 2 \\ 3 & 4 \\ \hline 5 & 6 \\ \hdashline 7 & 8 \end{array}",
            id="array-with-horizontal-lines",
        ),
        pytest.param(r"\begin{matrix} a & ^2 \end{matrix}", id="superscript-after-a-cell-boundary"),
        pytest.param(r"\begin{matrix} a \\ _2 \end{matrix}", id="subscript-after-a-row-boundary"),
        pytest.param(r"\matrix{a \cr ^2}", id="superscript-after-cr"),
        pytest.param(r"\begin{matrix} a & ' \end{matrix}", id="prime-after-a-cell-boundary"),
        pytest.param(r"\begin{array}{c} a \\ \hline ^2 \end{array}", id="superscript-after-hline"),
        pytest.param(r"\begin{array}{c} a \\ \hdashline ^2 \end{array}", id="superscript-after-hdashline"),
        pytest.param(r"\begin{matrix} a & b \over c & d \end{matrix}", id="over-within-a-cell"),
        pytest.param(r"\begin{matrix} a \\ b \choose c \\ d \end{matrix}", id="choose-within-a-row"),
        pytest.param(r"\begin{matrix} a & \color{red} b & c \end{matrix}", id="color-within-a-cell"),
        pytest.param(r"{a \over b} \\ c", id="over-in-a-group-before-a-row-boundary"),
        pytest.param(
            r"\begin{matrix} a \over \color{red} b & c \end{matrix}", id="color-in-a-denominator-within-a-cell"
        ),
        pytest.param(
            r"\begin{matrix} a \over \color{red} b \\ c \end{matrix}", id="color-in-a-denominator-within-a-row"
        ),
        pytest.param(r"\begin{matrix} \color{red} a \over b & c \end{matrix}", id="over-after-color-within-a-cell"),
        pytest.param(
            r"\def\x{b} \begin{matrix} a \over \x & c \end{matrix}", id="macro-in-a-denominator-within-a-cell"
        ),
        pytest.param(r"\def\x{b} \begin{matrix} \color{red} \x & c \end{matrix}", id="macro-after-color-within-a-cell"),
        pytest.param(
            r"""\begin{bmatrix}
             a_{1,1} & a_{1,2} & \cdots & a_{1,n} \\
             a_{2,1} & a_{2,2} & \cdots & a_{2,n} \\
             \vdots  & \vdots  & \ddots & \vdots  \\
             a_{m,1} & a_{m,2} & \cdots & a_{m,n}
            \end{bmatrix}""",
            id="issue-33",
        ),
        pytest.param(r"\sqrt { ( - 25 ) ^ { 2 } } = \pm 25", id="issue-42"),
        pytest.param("2 < 5", id="issue-45-lt"),
        pytest.param("2 > 5", id="issue-45-gt"),
        pytest.param(r"\And", id="And"),
        pytest.param(r"\left(- x^{3} + 5\right)^{5}", id="issue-44"),
        pytest.param(r"\mathbb{R}", id="issue-51"),
        pytest.param(r"\bar{z_1} = z_2", id="issue-52"),
        pytest.param(r"\mathrm{...}", id="issue-60-1"),
        pytest.param(r"\mathrm{...}+\mathrm{...}", id="issue-60-2"),
        pytest.param(r"\frac{x + 4}{x + \frac{123 \left(\sqrt{x} + 5\right)}{x + 4} - 8}", id="issue-61"),
        pytest.param(r"\sqrt {\sqrt {\left( x^{3}\right) + v}}", id="issue-63"),
        pytest.param(r"1_{}", id="empty-subscript"),
        pytest.param(r"\begin{Bmatrix}\end{Bmatrix}", id="Bmatrix"),
        pytest.param(r"\begin{vmatrix}\end{vmatrix}", id="vmatrix"),
        pytest.param(r"\begin{Vmatrix}\end{Vmatrix}", id="upper-Vmatrix"),
        pytest.param(r"\begin{matrix}1^2\end{matrix}", id="command-inside-matrix"),
        pytest.param(r"\begin{matrix} a & \end{matrix}", id="matrix-ending-in-an-empty-cell"),
        pytest.param(r"\begin{matrix} a & b \\ c & \end{matrix}", id="matrix-last-row-ending-in-an-empty-cell"),
        pytest.param(r"\begin{matrix} a & b \\ & \end{matrix}", id="matrix-last-row-of-empty-cells"),
        pytest.param(r"\begin{matrix} a & b \\ \end{matrix}", id="matrix-ending-in-a-line-break"),
        pytest.param(r"\e", id="backslash-e"),
        pytest.param(
            r"\left[\begin{matrix}1 & 0 & 0 & 0\\0 & 1 & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]",
            id="issue-77",
        ),
        pytest.param(r"\log{x}", id="logarithm"),
        pytest.param(r"\log_2{x}", id="logarithm-with-base"),
        pytest.param("^3", id="exponent-without-base-works"),
        pytest.param(r"\lim_{x \to +\infty} f(x)", id="limit-at-plus-infinity"),
        pytest.param(r"\inf_{x > s}f(x)", id="inf"),
        pytest.param(r"\int\limits_{0}^{\pi}", id="issue-76"),
        pytest.param(r"\int\limits^{\pi}_{0}", id="issue-301-a"),
        pytest.param(r"\int\limits_{\pi}", id="issue-301-b"),
        pytest.param(r"\int\limits^{\pi}", id="issue-301-c"),
        pytest.param(r"\substack{ \xi{2}=g{\left(x \right)}}", id="issue-75-1-row"),
        pytest.param(r"\sum_{\substack{1\le i\le n\\ i\ne j}}", id="issue-75-2-rows"),
        pytest.param(
            r"\tan x+\sec x+\cos x+\sin x+\cot x+\csc x+\arccos x+\arcsin x+\arctan x +\cosh x+\coth x+\sinh x+\tanh x",
            id="issue-91",
        ),
        pytest.param(r"p_{\max}", id="issue-98"),
        pytest.param(r"\vec{AB}", id="issue-103"),
        pytest.param(r"\begin{cases} {x=1} \\ {y=-2}\end{cases}", id="issue-106"),
        pytest.param(r"\max f", id="issue-108-1"),
        pytest.param(r"\max \{a, b, c\}", id="issue-108-2"),
        pytest.param(r"\min{(x, y)}", id="issue-108-3"),
        pytest.param(r"\dot A", id="issue-112-1"),
        pytest.param(r"\dot{A}", id="issue-112-2"),
        pytest.param(r"\operatorname{sn}x", id="issue-109-1"),
        pytest.param(r"\operatorname{sn}(x+y)", id="issue-109-2"),
        pytest.param(r"\text{Let}\ x=\text{number of cats}.", id="issue-118"),
        pytest.param(r"F(a,n)=\overset{a-a-a\cdots-a}{}ntext{个}a", id="issue-125-1-overset"),
        pytest.param(r"a\,\overset{?}{=}\,b", id="issue-125-2-overset"),
        pytest.param(r"\underset ab", id="issue-125-3-underset"),
        pytest.param(r"a\mathop{t}b\mathop{t}c", id="issue-125-4-mathop"),
        pytest.param(r"\mathop{x}\limits_0^1", id="issue-125-4-limits"),
        pytest.param(r"\Bigg[\bigg[\Big[\big[[", id="big"),
        pytest.param(r"x\rm {\text{var} = 1+\{b\}}\sf \Delta", id="global-fonts"),
        pytest.param("f'(x) = 2x, f''(x) = 2", id="prime"),
        pytest.param("f'''(x)", id="issue-462-triple-prime"),
        pytest.param("f''''(x)", id="issue-462-quadruple-prime"),
        pytest.param("f'''''(x)", id="issue-462-quintuple-prime"),
        pytest.param("f''''''''(x)", id="issue-462-octuple-prime"),
        pytest.param("'x", id="prime-no-base"),
        pytest.param(
            r"""|\,|\:|\>|\;|\\|\!|\quad|\qquad|\hspace1em|\hspace{10ex}|\enspace|\hskip1em|\kern-1.5pt|\mkern10mu|
            \mskip18mu|\mspace18mu|\negthinspace|\negmedspace|\negthickspace|\nobreakspace|\space|\thinspace|""",
            id="spaces",
        ),
        pytest.param(r"|x|", id="pipe"),
        pytest.param(r"\|x\|", id="double-pipe"),
        pytest.param("Hello~World", id="tilde"),
        pytest.param(r"\text{ Hello~World }", id="tilde-and-space-in-text"),
        pytest.param(
            r"""% this is hidden
            100\%!% this is hidden, too""",
            id="comments",
        ),
        pytest.param(r"\#\$\%\&\_\{\}", id="escaped-characters"),
        pytest.param(r"{a \above 1pt b} + {c \above {1.5pt} d}", id="above"),
        pytest.param(r"\acute a \acute{bc}", id="acute"),
        pytest.param(r"a \atop {b \atopwithdelims | \} c}", id="atop-and-atopwithdelims"),
        pytest.param(r"{a \abovewithdelims [ ] 1pt b} + {c \abovewithdelims . . {1.5pt} d}", id="abovewithdelims"),
        pytest.param(r"\Bbb {\text{var} = 1+\{b\}}", id="blackboard-bold"),
        pytest.param(r"\Bbb{AB}C", id="Bbb-group"),
        pytest.param(r"\bigcirc", id="bigcirc"),
        pytest.param(r"\boldsymbol {\text{var} = 1+\{b\}}", id="boldsymbol"),
        pytest.param(r"\boxed \Box", id="boxed-box"),
        pytest.param(r"\breve a \breve{bc}", id="breve"),
        pytest.param(r"{\brace} + {a \brace b}", id="brace"),
        pytest.param(r"{\brack} + {a \brack b}", id="brace-1"),
        pytest.param(r"{\cal {\text{var} = 1+\{b\}}} + B", id="calligraphic-mode"),
        pytest.param(r"a\centerdot b", id="centerdot"),
        pytest.param(r"\cfrac{2}{1+ \cfrac{2}{1}}", id="cfrac"),
        pytest.param(r"\check a \check{bc}", id="check"),
        pytest.param(r"a \choose b", id="choose"),
        pytest.param(r"\circledS", id="circledS"),
        pytest.param(r"{a\color{red}bc}d", id="color"),
        pytest.param(r"\color{}ab", id="empty-color-works"),
        pytest.param(r"\dbinom a b", id="binomial-coefficients"),
        pytest.param(r"\ddot a \dddot b \ddddot c", id="ddot-dddot-ddddot"),
        pytest.param(r"\deg(f(x))", id="degree-polynomial"),
        pytest.param(r"\det(A)", id="determinant"),
        pytest.param(r"\dim(A)", id="dimension-vector-space"),
        pytest.param(r"\dfrac a b", id="dfrac"),
        pytest.param(r"\diagdown \diagup", id="diagdown-diagup"),
        pytest.param(r"x_1, \dots, x_n", id="dots"),
        pytest.param(r"x_1 + \dotsb + x_n", id="dotsb"),
        pytest.param(r"x_1, \dotsc, x_n", id="dotsc"),
        pytest.param(r"A_1 \dotsi A_n", id="dotsi"),
        pytest.param(r"x_1 \dotsm x_n", id="dotsm"),
        pytest.param(r"A_1 \dotso A_n", id="dotso"),
        pytest.param(r"\frac ab + {\displaystyle \frac cd + \frac ef} + \frac gh", id="displaystyle"),
        pytest.param(
            r"\frac ab+\displaystyle\frac cd+\textstyle\frac ef+\scriptstyle\frac gh+\scriptscriptstyle\frac ij",
            id="styles",
        ),
        pytest.param(
            r"""
            \displaylines{
                a = a\cr
                \text{if } a=b \text{ then } b=a\\
                \text{if } a=b \text{ and } b=c \text{ then } a=c
            }
            """,
            id="displaylines",
        ),
        pytest.param(r"\emptyset", id="emptyset"),
        pytest.param(r"\exp x", id="exponential-function"),
        pytest.param(r"\fbox{ Hello! }", id="fbox"),
        pytest.param(r"{\frak {\text{var} = 1+\{b\}}} + B", id="fraktur"),
        pytest.param(r"\gcd_{\rm sub}^{\rm sup}", id="greatest-common-divisor"),
        pytest.param(r"\genfrac\{]{1pt}{0}{a+b}{c+d}", id="genfrac-displaystyle"),
        pytest.param(r"\genfrac(|{1pt}{1}{a+b}{c+d}", id="genfrac-textstyle"),
        pytest.param(r"\genfrac(.{1pt}{2}{a+b}{c+d}", id="genfrac-scriptstyle"),
        pytest.param(r"\genfrac\{\}{1pt}{3}{a+b}{c+d}", id="genfrac-scriptscriptstyle"),
        pytest.param(r"\gggtr", id="gggtr"),
        pytest.param(r"\gvertneqq", id="gvertneqq"),
        pytest.param(r"\gt", id="gt"),
        pytest.param(r"\grave a \grave{bc}", id="grave"),
        pytest.param(r"\hat a \hat{bc}", id="hat"),
        pytest.param(r"\hom", id="hom"),
        pytest.param(r"\href{https://github.com/roniemartinez/latex2mathml}{\text{latex2mathml}}", id="href"),
        pytest.param(r"[{[\Huge[\huge[[}[", id="huge"),
        pytest.param(r"\sqrt[abc]{123}", id="sqrt-with-multiple-root-nodes"),
        pytest.param(
            r"\begin{array}{l} \text{Side Angle Side}\\ \text{S}\hphantom{\text{ide }}\text{A}\hphantom{\text{ngle }}"
            r"\text{S} \end{array}",
            id="hphantom",
        ),
        pytest.param(r"\idotsint", id="idotsint"),
        pytest.param(r"\intop", id="intop"),
        pytest.param(r"\injlim", id="injlim"),
        pytest.param(r"\ker", id="ker"),
        pytest.param(r"[{[\LARGE[\Large[\large[[}[", id="large"),
        pytest.param(r"[{[\normalsize[\scriptsize[[}[", id="normalsize-scriptsize"),
        pytest.param(r"\mathbb{AB}C", id="mathbb"),
        pytest.param(r"\mathbf {\text{var} = 1+\{b\}}", id="mathbf"),
        pytest.param(r"{\mathcal {\text{var} = 1+\{b\}}} + B", id="mathcal"),
        pytest.param(r"{\mathfrak {\text{var} = 1+\{b\}}} + B", id="mathfrak"),
        pytest.param(r"{\mathit {\text{var} = 1+\{b\}}} + B", id="mathit"),
        pytest.param(r"{\mathrm {\text{var} = 1+\{b\}}} + B", id="mathrm"),
        pytest.param(r"{\mathscr {\text{var} = 1+\{b\}}} + B", id="mathscr"),
        pytest.param(r"{\mathsf {\text{var} = 1+\{b\}}} + B", id="mathsf"),
        pytest.param(r"{\mathtt {\text{var} = 1+\{b\}}} + B", id="mathtt"),
        pytest.param(
            r"\mathop{a}\mathord{b}\mathpunct{c}\mathbin{d}\mathrel{e}", id="math-commands-that-currently-does-nothing"
        ),
        pytest.param(r"\hbox{This is a sentence.}", id="hbox"),
        pytest.param(r"\hbox{left $x > 0$ center \$x > 0\$ right}", id="hbox-with-math-mode"),
        pytest.param(r"\hbox{\alpha $\alpha$}", id="hbox-with-backslash-in-text"),
        pytest.param(r"\begin{matrix} xxxxxx & xxxxxx & xxxxxx \cr ab & \hfil ab & ab\hfil\cr \end{matrix}", id="hfil"),
        pytest.param(r"\ldotp", id="ldotp"),
        pytest.param(r"\lg", id="lg"),
        pytest.param(r"\liminf", id="liminf"),
        pytest.param(r"\limsup", id="limsup"),
        pytest.param(r"\llless", id="llless"),
        pytest.param(r"\lt", id="lt"),
        pytest.param(r"\lvert", id="lvert"),
        pytest.param(r"\lVert", id="lVert-double"),
        pytest.param(r"\lvertneqq", id="lvertneqq"),
        pytest.param(r"\ngeqq", id="ngeqq"),
        pytest.param(r"\nshortmid", id="nshortmid"),
        pytest.param(r"\nshortparallel", id="nshortparallel"),
        pytest.param(r"\nsubseteqq", id="nsubseteqq"),
        pytest.param(r"\omicron", id="omicron"),
        pytest.param(r"\Pr", id="Pr"),
        pytest.param(r"\projlim", id="projlim"),
        pytest.param(r"\rvert", id="rvert"),
        pytest.param(r"\rVert", id="rVert-double"),
        pytest.param(r"\S", id="S"),
        pytest.param(r"\shortmid", id="shortmid"),
        pytest.param(r"\smallfrown", id="smallfrown"),
        pytest.param(r"\smallint", id="smallint"),
        pytest.param(r"\smallsmile", id="smallsmile"),
        pytest.param(r"\surd", id="surd"),
        pytest.param(r"\thicksim", id="thicksim"),
        pytest.param(r"\thickapprox", id="thickapprox"),
        pytest.param(r"\varsubsetneqq", id="varsubsetneqq"),
        pytest.param(r"\varsupsetneq", id="varsupsetneq"),
        pytest.param(r"\varsupsetneqq", id="varsupsetneqq"),
        pytest.param(r"[{[\small[\tiny[\Tiny[[}[", id="small-tiny"),
        pytest.param(r"\mbox{This is a sentence.}", id="mbox"),
        pytest.param(r"\frac{\style{color:red}{x+1}}{\style{color:green}y+2}", id="style"),
        pytest.param(r"\mathring a \mathring{bc}", id="mathring"),
        pytest.param(r"\overleftarrow a \overleftarrow{bc}", id="overleftarrow"),
        pytest.param(r"\overleftrightarrow a \overleftrightarrow{bc}", id="overleftrightarrow"),
        pytest.param(r"\overline a \overline{bc}", id="overline"),
        pytest.param(r"\overparen a \overparen{bc}", id="overparen"),
        pytest.param(r"\overrightarrow a \overrightarrow{bc}", id="overrightarrow"),
        pytest.param(r"\tilde a \tilde{bc}", id="tilde-1"),
        pytest.param(r"\underleftarrow a \underleftarrow{bc}", id="underleftarrow"),
        pytest.param(r"\underrightarrow a \underrightarrow{bc}", id="underrightarrow"),
        pytest.param(r"\underleftrightarrow a \underleftrightarrow{bc}", id="underleftrightarrow"),
        pytest.param(r"\underline a \underline{bc}", id="underline"),
        pytest.param(r"\underparen a \underparen{bc}", id="underparen"),
        pytest.param(r"\widehat a \widehat{bc}", id="widehat"),
        pytest.param(r"\widetilde a \widetilde{bc}", id="widetilde"),
        pytest.param(r"\phantom a", id="phantom"),
        pytest.param(r"\vphantom a", id="vphantom"),
        pytest.param(r"\sideset{_1^2}{_3^4}\sum", id="sideset"),
        pytest.param(r"\sideset{_1^2}{_3^4}{\sum}", id="307-a"),
        pytest.param(r"\sideset{^{°}}{}{C}", id="307-b"),
        pytest.param(r"\tbinom{2}{3}", id="tbinom"),
        pytest.param(r"\tfrac{1}{2}", id="tfrac"),
        pytest.param(r"{\mit {\text{var} = 1+\{b\}}} + B", id="mit"),
        pytest.param(r"{\oldstyle {\text{var} = 1+\{b\}}} + B", id="oldstyle"),
        pytest.param(r"{\scr {\text{var} = 1+\{b\}}} + B", id="scr"),
        pytest.param(r"{\tt {\text{var} = 1+\{b\}}} + B", id="tt"),
        pytest.param(r"\textbf{ Hello~World }", id="textbf"),
        pytest.param(r"\textit{ Hello~World }", id="textit"),
        pytest.param(r"\textrm{ Hello~World }", id="textrm"),
        pytest.param(r"\textsf{ Hello~World }", id="textsf"),
        pytest.param(r"\texttt{ Hello~World }", id="texttt"),
        pytest.param(r"\LaTeX", id="LaTeX"),
        pytest.param(r"\Bbb \LaTeX", id="LaTeX-with-style"),
        pytest.param(r"\TeX", id="TeX"),
        pytest.param(r"\rm \TeX", id="TeX-with-style"),
        pytest.param(r"\skew7\hat A", id="skew"),
        pytest.param(r"\skew{8}\tilde M", id="skew-with-braces"),
        pytest.param(r"\mod 5", id="mod"),
        pytest.param(r"\pmod 5", id="pmod"),
        pytest.param(r"\left\{\middle|\right\}", id="middle"),
        pytest.param(r"9 \bmod2", id="bmod"),
        pytest.param(r"\overbrace3", id="overbrace-a"),
        pytest.param(r"\overbrace3^a", id="overbrace-b"),
        pytest.param(r"\overbrace3^a_x", id="overbrace-c"),
        pytest.param(r"\underbrace3", id="underbrace-a"),
        pytest.param(r"\underbrace3_a", id="underbrace-b"),
        pytest.param(r"\underbrace3_a^x", id="underbrace-c"),
        pytest.param(r"\xleftarrow x", id="xleftarrow"),
        pytest.param(r"\xleftarrow[y] x", id="xleftarrow-with-argument"),
        pytest.param(r"\xrightarrow x", id="xrightarrow"),
        pytest.param(r"\xrightarrow[y] x", id="xrightarrow-with-argument"),
        pytest.param(
            r"\bigl(\begin{smallmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ \end{smallmatrix}\bigr)", id="bigl-smallmatrix-bigr"
        ),
        pytest.param(r"\not\in\not a\not\operatorname{R}\not", id="not"),
        pytest.param(r"\begin{split}  x &= y \\  &=z  \end{split}", id="split"),
        pytest.param(r"\begin{align*}x &=y & w &=z  & a&=b \end{align*}", id="align"),
        pytest.param(r"\sum_{0}^{\pi}", id="issue-498-sum"),
        pytest.param(r"\prod_{0}^{\pi}", id="issue-498-prod"),
        pytest.param(r"\arctg x", id="arctg"),
        pytest.param(r"\argmax_{x}", id="argmax"),
        pytest.param(r"\varinjlim", id="varinjlim"),
        pytest.param(r"\sum\nolimits_{i=0}^{n}", id="nolimits"),
        pytest.param(r"\bold{x}", id="bold"),
        pytest.param(r"\bm{x}", id="bm"),
        pytest.param(r"\mathsfit{x}", id="mathsfit"),
        pytest.param(r"\emph{ Hello }", id="emph"),
        pytest.param(r"\footnotesize x", id="footnotesize"),
        pytest.param(r"\thickspace", id="thickspace"),
        pytest.param(r"\stackrel{f}{\to}", id="stackrel"),
        pytest.param(r"90\degree", id="degree"),
        pytest.param(r"\cancel{x}", id="cancel"),
        pytest.param(r"\llap{x}", id="llap"),
        pytest.param(r"\mathllap{x}", id="mathllap"),
        pytest.param(r"\overbracket{x}", id="overbracket"),
        pytest.param(r"\widecheck{x}", id="widecheck"),
        pytest.param(r"\xLeftarrow[y] x", id="xLeftarrow-double"),
        pytest.param(r"\xleftrightarrow{x}", id="xleftrightarrow"),
        pytest.param(r"\xhookleftarrow{x}", id="xhookleftarrow"),
        pytest.param(r"\operatornamewithlimits{lim}_{x}", id="operatornamewithlimits"),
        pytest.param(r"\pod{a}", id="pod"),
        pytest.param(r"\textcolor{red}{x+y}", id="textcolor"),
        pytest.param(r"\colorbox{yellow}{x+y}", id="colorbox"),
        pytest.param(r"\fcolorbox{red}{yellow}{x+y}", id="fcolorbox"),
        pytest.param(r"\smash{x}", id="smash"),
        pytest.param(r"\smash[b]{x}", id="smash-bottom"),
        pytest.param(r"\rule{1em}{2em}", id="rule"),
        pytest.param(r"\bra{\psi}", id="bra"),
        pytest.param(r"\ket{\psi}", id="ket"),
        pytest.param(r"\braket{\phi|\psi}", id="braket"),
        pytest.param(r"\mathstrut", id="mathstrut"),
        pytest.param(r"\operatorname*{argmax}_{x}", id="operatorname-star"),
        pytest.param(r"\vcenter{x}", id="vcenter"),
        pytest.param(r"\mathbin{+}", id="mathbin"),
        pytest.param(r"\mathop{x}", id="mathop"),
        pytest.param(r"\mathord{x}", id="mathord"),
        pytest.param(r"\mathrel{=}", id="mathrel"),
        pytest.param(r"\unicode{x263A}", id="unicode"),
        pytest.param(r"\verb|hello world|", id="verb"),
        pytest.param(r"x^2 \tag{1}", id="tag"),
        pytest.param(r"x^2 \tag*{A}", id="tag-star"),
        pytest.param(r"\class{my-class}{x+y}", id="class"),
        pytest.param(r"\shoveleft{x}", id="shoveleft"),
        pytest.param(r"\raise{3pt}{x}", id="raise"),
        pytest.param(r"\lower{3pt}{x}", id="lower"),
        pytest.param(r"\moveleft{5pt}{x}", id="moveleft"),
        pytest.param(r"\moveright{5pt}{x}", id="moveright"),
        pytest.param(r"\smash[t]{x}", id="smash-top"),
        pytest.param(r"\mathchoice{D}{T}{S}{SS}", id="mathchoice-block"),
        pytest.param(r"\sqrt[\leftroot{2}\uproot{4} 3]{x}", id="leftroot-uproot"),
        pytest.param(r"\eqalign{a &= b \cr c &= d}", id="eqalign"),
        pytest.param("\\begin{align} x &= 1 \\\\ y &= 2 \\end{align}", id="align"),
        pytest.param("\\begin{align} x &= 1 \\nonumber \\\\ y &= 2 \\end{align}", id="align-nonumber"),
        pytest.param("\\begin{align} x &= 1 \\notag \\\\ y &= 2 \\end{align}", id="align-notag"),
        pytest.param(
            r"\newenvironment{wrapper}{a +}{+ c} \begin{wrapper} b \end{wrapper}",
            id="newenvironment-multi-node",
        ),
        pytest.param(r"\text{a {b} c}", id="issue-660-text"),
        pytest.param(r"\mbox{a {b} c}", id="issue-660-mbox"),
        pytest.param(r"\hbox{a {b} c}", id="issue-660-hbox"),
        pytest.param(r"\hbox{a $\frac{1}{2}$}", id="issue-660-hbox-math"),
        pytest.param(r"\textbf{{a}b}", id="issue-660-textbf"),
        pytest.param(r"\fbox{a{b}}", id="issue-660-fbox"),
        pytest.param(r"\tag{a{b}}", id="issue-660-tag"),
        pytest.param(r"\text{a \{ b}", id="issue-660-escaped-brace"),
        pytest.param(r"\verb|a{b}|", id="issue-660-verb"),
        pytest.param(r"\hbox{\\{a}}", id="issue-660-hbox-backslash-pair"),
        pytest.param("\\hbox{a\\\nb}", id="issue-660-hbox-backslash-before-line-break"),
        pytest.param(r"\text{a $x$ b}", id="issue-661-text"),
        pytest.param(r"\mbox{a $x$ b}", id="issue-661-mbox"),
        pytest.param(r"\textbf{a $x$ b}", id="issue-661-textbf"),
        pytest.param(r"\text{a $x$ and $y$}", id="issue-661-text-two-formulas"),
        pytest.param(r"\text{costs \$5}", id="issue-661-escaped-dollar"),
        pytest.param(r"\verb|a $x$|", id="issue-661-verb"),
        pytest.param(r"\text{a\\b}", id="issue-661-backslash-pair"),
        pytest.param(r"\hbox{a\\b}", id="issue-661-hbox-backslash-pair"),
        pytest.param(r"\text{a\\$x$}", id="issue-661-backslash-pair-before-math"),
        pytest.param(r"\hbox{a\\}", id="issue-661-backslash-pair-at-end"),
        pytest.param("\\text{a\\\nb}", id="issue-661-backslash-before-line-break"),
        pytest.param(r"\text{p < 0.05}", id="issue-662-text-less-than"),
        pytest.param(r"\verb|a<b|", id="issue-662-verb"),
        pytest.param(r"\href{a&b}{x}", id="issue-662-href"),
        pytest.param(r"\text{A \& B}", id="issue-662-text-ampersand"),
        pytest.param(r"\text{\# \$ \% \& \_ \{}", id="issue-662-text-escapes"),
        pytest.param(r"\text{]]>}", id="issue-662-text-cdata-end"),
        pytest.param(r"\text{a\\$b$}", id="issue-662-text-line-break"),
        pytest.param(r"\tag{a \& b}", id="issue-662-tag"),
        pytest.param(r"\verb|\&|", id="issue-662-verb-escape"),
        pytest.param(r"\unicode{x263a}", id="issue-662-lowercase-reference"),
        pytest.param(r"\genfrac{(}{)}{0pt}{1}{a}{b}", id="issue-664-braced-delimiters"),
        pytest.param(r"\genfrac{}{}{0pt}{1}{a}{b}", id="issue-664-empty-delimiters"),
        pytest.param(r"\genfrac{}){0pt}{1}{a}{b}", id="issue-664-empty-left-delimiter"),
        pytest.param(r"\genfrac(){}{1}{a}{b}", id="issue-664-empty-thickness"),
        pytest.param(r"\genfrac(){0pt}{}{a}{b}", id="issue-664-empty-style"),
        pytest.param(r"\begin{array}[t]{c} a \end{array}", id="issue-665-array-top"),
        pytest.param(r"\begin{array}[b]{cc} a & b \end{array}", id="issue-665-array-bottom"),
        pytest.param(r"\begin{array}[c]{c} a \end{array}", id="issue-665-array-center"),
        pytest.param(r"\text{a $x$ b}^2", id="issue-661-text-with-a-superscript"),
        pytest.param(r"\textbf{a $x$}_1", id="issue-661-textbf-with-a-subscript"),
        pytest.param(r"\mbox{a $x$}^2", id="issue-661-mbox-with-a-superscript"),
        pytest.param(r"\hbox{$\text{$c$}$}", id="issue-660-text-in-math-in-hbox"),
        pytest.param(r"\hbox{$x^{\text{a $y$}}$ b}", id="issue-660-text-in-a-script-in-hbox"),
        pytest.param(r"\text{\textbf{a}}", id="issue-660-command-in-text"),
        pytest.param(r"\text{\emph{a}b}", id="issue-660-command-before-text"),
        pytest.param(r"\text{\textcolor{red}{a} {b}}", id="issue-660-command-with-two-arguments"),
        pytest.param(r"\text{\LaTeX{}b}", id="issue-660-command-with-an-empty-argument"),
        pytest.param(r"\text{\textbf{{a}b}}", id="issue-660-group-in-a-command-argument"),
        pytest.param(r"\text{\begin{tabular}{c}a\end{tabular}}", id="issue-660-environment-in-text"),
        pytest.param(r"\hbox{\textbf{$x$}}", id="issue-660-command-around-math-in-hbox"),
        pytest.param(r"\text{a $\sum_i x$}", id="issue-661-text-sum-in-block"),
        pytest.param(r"\def\c{\mathchoice{D}{T}{S}{SS}}\text{$\c$}", id="issue-661-text-mathchoice-in-block"),
        pytest.param(r"\mbox{a $\sum_i x$}", id="issue-661-mbox-sum-in-block"),
        pytest.param(r"\frac{\text{$\sum_i x$}}{2}", id="issue-661-text-sum-in-a-fraction-in-block"),
        pytest.param(r"\text{a $$ b}", id="issue-661-empty-formula"),
        pytest.param(r"\textbf{$ $}", id="issue-661-blank-formula"),
        pytest.param(r"\mbox{a $$ b}", id="issue-661-mbox-empty-formula"),
        pytest.param(r"\hbox{a $$ b}", id="issue-661-hbox-empty-formula"),
        pytest.param(r"\colorbox{red}{A \& B}", id="issue-662-colorbox"),
        pytest.param(r"\fcolorbox{red}{blue}{A \# B}", id="issue-662-fcolorbox"),
        pytest.param(r"\colorbox{red}{\# \$ \% \& \_ \{ \}}", id="issue-662-colorbox-escapes"),
        pytest.param(r"\underbar{A \& B}", id="issue-662-underbar"),
        pytest.param(r"\underbar{\_}", id="issue-662-underbar-escape"),
    ],
)
def test_converter(snapshot: str, latex: str) -> None:
    assert convert(latex, display="block") == snapshot


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\sum_{0}^{\pi}", id="issue-498-sum"),
        pytest.param(r"\prod_{0}^{\pi}", id="issue-498-prod"),
        pytest.param(r"\sum_{\substack{1\le i\le n\\ i\ne j}}", id="issue-75-2-rows"),
        pytest.param(r"\mathchoice{D}{T}{S}{SS}", id="mathchoice-inline"),
        pytest.param(r"\text{a $\sum_i x$}", id="issue-661-text-sum-inline"),
        pytest.param(r"\def\bold#1{\mathbf{#1}} \bold{x}", id="def-with-args"),
        pytest.param(r"\newcommand{\foo}[1]{## #1} \foo{x}", id="newcommand-escaped-hash"),
        pytest.param(r"\begin{matrix}\displaystyle\frac12 & b\end{matrix}", id="issue-676-displaystyle-in-cell"),
        pytest.param(r"\begin{cases}\displaystyle\frac12 & x>0\end{cases}", id="issue-676-cases"),
        pytest.param(r"\begin{matrix}\displaystyle{\frac12} & b\end{matrix}", id="issue-676-braced-group"),
        pytest.param(r"\begin{matrix} a & \Large b \scriptstyle c \\ d \end{matrix}", id="issue-676-nested-sizes"),
        pytest.param(
            r"\begin{align} \textstyle a \nonumber &= b \\ c &= d \end{align}", id="issue-676-style-and-nonumber"
        ),
        pytest.param(r"\mathrm{d}x", id="issue-686-mathrm-letter"),
        pytest.param(r"\mathnormal{d}", id="issue-687-mathnormal"),
        pytest.param(r"\mathrm{\mathnormal{d}x}", id="issue-687-mathnormal-in-mathrm"),
        pytest.param(r"\unicode{9786}", id="issue-680-decimal"),
        pytest.param(r"\unicode{0x263A}", id="issue-679-0x-prefix"),
        pytest.param(r"\bigl\{ x \bigr\}", id="issue-674-braces"),
        pytest.param(r"\Bigl\langle x \Bigr\rangle", id="issue-674-angle-brackets"),
        pytest.param(r"\big. x", id="issue-674-empty-delimiter"),
        pytest.param(r"\genfrac(){0pt}{1}{a}{b}+c", id="issue-677-rest"),
        pytest.param(r"{\genfrac(){0pt}{1}{a}{b}}+c", id="issue-677-in-braces"),
        pytest.param(r"\genfrac(){0pt}{0}{a}{b}\sum_i x", id="issue-677-style-stays"),
        pytest.param(r"\genfrac\langle\rangle{0pt}{1}{a}{b}", id="issue-681-genfrac-angle-brackets"),
        pytest.param(r"x^\not= y", id="issue-682-not-superscript"),
        pytest.param(r"\frac a\not= b", id="issue-682-not-denominator"),
        pytest.param(r"\sqrt\not=x", id="issue-682-not-radicand"),
        pytest.param(r"x^{\not}= y", id="issue-682-not-braced-superscript"),
        pytest.param(r"\skew{1}{\hat}{a}", id="issue-684-braced-arguments"),
        pytest.param(r"\skew1a.", id="issue-684-not-an-accent"),
        pytest.param(r"\skew1{}a", id="issue-684-empty-accent"),
        pytest.param(r"\skew1a{}", id="issue-684-empty-base"),
        pytest.param("\\text{a % comment\nb}", id="issue-683-comment-in-text"),
        pytest.param("\\text{%c\nab} x", id="issue-683-text-starts-with-comment"),
        pytest.param(r"\def\A{ab}x^\A", id="issue-678-macro-superscript"),
        pytest.param(r"\def\A{\in b}x\not\A", id="issue-678-not-macro"),
        pytest.param(r"\big{(x} y", id="issue-674-braced-delimiter-and-more"),
        pytest.param(r"x^\big{(y} z", id="issue-674-braced-delimiter-as-argument"),
        pytest.param(r"\mathnormal{\mathrm{d}}", id="issue-687-mathrm-in-mathnormal"),
        pytest.param(r"\mathnormal{\mathrm{d}x}", id="issue-687-mathrm-and-letter-in-mathnormal"),
        pytest.param(r"\mathbf{\mathnormal{\mathrm{d}}}", id="issue-687-mathrm-in-mathnormal-in-mathbf"),
        pytest.param(r"\boldsymbol{\mathrm{d}}", id="issue-686-boldsymbol-mathrm"),
        pytest.param(r"\boldsymbol{\mathrm{dx}}", id="issue-686-boldsymbol-mathrm-letters"),
        pytest.param(r"\bm{\mathrm{d}}", id="issue-686-bm-mathrm"),
        pytest.param(r"\pmb{\mathrm{d}}x", id="issue-686-pmb-mathrm"),
        pytest.param(r"\mathbf{\mathrm{d}x}", id="issue-686-mathbf-mathrm"),
        pytest.param(r"\boldsymbol{\mathbb{RC}}", id="issue-686-boldsymbol-mathbb"),
        pytest.param(r"\boldsymbol{\mathrm{\text{a}}}", id="issue-686-boldsymbol-mathrm-text"),
        pytest.param(r"\skew1\sqrt a", id="issue-684-sqrt"),
        pytest.param(r"\skew1\xrightarrow a", id="issue-684-xrightarrow"),
        pytest.param(r"\genfrac(){0pt}{}{a}{b}", id="issue-664-empty-style"),
        pytest.param(r"\boldsymbol{\mathbf{\mathrm{d}x}}", id="issue-686-boldsymbol-mathbf-mathrm"),
        pytest.param(r"\boldsymbol{\mathbf{\mathrm{e}}^x}", id="issue-686-boldsymbol-mathbf-mathrm-superscript"),
        pytest.param(r"\mathnormal{\operatorname{\mathrm{d}x}}", id="issue-687-operatorname-in-mathnormal"),
        pytest.param(r"\mathnormal{\operatorname{\Delta}}", id="issue-687-operatorname-capital-greek-in-mathnormal"),
        pytest.param(r"\operatorname{x\Delta\alpha 2}", id="issue-687-operatorname-letters"),
        pytest.param(r"\operatorname{x_1\Omega}", id="issue-687-operatorname-subscript"),
        pytest.param(r"\operatorname{\bf x}", id="issue-687-operatorname-switch"),
        pytest.param(r"\operatorname{{\mit dx}}", id="issue-687-operatorname-mit"),
        pytest.param(r"\boldsymbol{\operatorname{x\alpha}}", id="issue-687-operatorname-in-boldsymbol"),
    ],
)
def test_converter_inline(snapshot: str, latex: str) -> None:
    assert convert(latex) == snapshot


@pytest.mark.parametrize("letter", list(string.ascii_letters))
def test_mathrm_braced_letter(letter: str) -> None:
    assert convert(rf"\mathrm{{{letter}}}") == convert(rf"\mathrm {letter}")


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\mathrm{e}^{x}", r"\mathrm e^{x}", id="superscript"),
        pytest.param(r"\frac{\mathrm{d}y}{\mathrm{d}x}", r"\frac{\mathrm d y}{\mathrm d x}", id="derivative"),
        pytest.param(r"\mathbf{\mathrm{d}x}", r"\mathbf{\mathrm d x}", id="inside-mathbf"),
    ],
)
def test_mathrm_braced_letter_in_formula(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "text"),
    [
        pytest.param(r"\text{p < 0.05}", "p\u00a0<\u00a00.05", id="less-than"),
        pytest.param(r"\text{p > 0.05}", "p\u00a0>\u00a00.05", id="greater-than"),
        pytest.param(r"\text{A \& B}", "A\u00a0&\u00a0B", id="ampersand"),
        pytest.param(r"\text{5 \% off}", "5\u00a0%\u00a0off", id="percent"),
        pytest.param(r"\text{]]>}", "]]>", id="cdata-end"),
        pytest.param(r"\verb|a<b|", "a<b", id="verb"),
        pytest.param(r"\mathbb{R} < \text{1 & 2}", "\u211d<1\u00a0&\u00a02", id="symbols-and-text"),
    ],
)
def test_text_parses_back(latex: str, text: str) -> None:
    assert "".join(fromstring(convert(latex)).itertext()) == text


@pytest.mark.parametrize(
    ("grouped", "plain"),
    [
        pytest.param("{a {b} c}", "{a b c}", id="group"),
        pytest.param(r"{\\{a}}", r"{\\a}", id="group-after-backslash-pair"),
        pytest.param("{{a}{b}}", "{ab}", id="group-after-group"),
        pytest.param("{a {b $x$} c}", "{a b $x$ c}", id="group-around-math"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        r"\clap",
        r"\emph",
        r"\fbox",
        r"\hbox",
        r"\llap",
        r"\mbox",
        r"\rlap",
        r"\tag",
        r"\tag*",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
        r"\underbar",
    ],
)
def test_braces_in_text_only_group(command: str, grouped: str, plain: str) -> None:
    assert convert(command + grouped) == convert(command + plain)


@pytest.mark.parametrize(
    "command",
    [
        r"\clap",
        r"\emph",
        r"\fbox",
        r"\hbox",
        r"\llap",
        r"\mbox",
        r"\rlap",
        r"\tag",
        r"\tag*",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
        r"\underbar",
    ],
)
def test_escaped_characters_in_text(command: str) -> None:
    # A bare % would start a comment, which hides the closing brace in LaTeX, so \% is left to the snapshot.
    assert convert(command + r"{a \& b \# d \_}") == convert(command + "{a & b # d _}")


def test_attribute_parses_back() -> None:
    assert fromstring(convert(r"\href{a&b<c}{x}"))[0][0].get("href") == "a&b<c"


@pytest.mark.parametrize(
    "command",
    [
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_math_in_text(command: str) -> None:
    pieces = "{" + command + "{a }{x}" + command + "{ b}}"
    assert convert(command + "{a $x$ b}") == convert(pieces)
    assert convert(command + "{a $x$ b}^2") == convert(pieces + "^2")


@pytest.mark.parametrize(
    "command",
    [
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_backslash_pair_before_math_in_text(command: str) -> None:
    assert convert(command + r"{a\\$x$ b}") == convert("{" + command + r"{a\\}{x}" + command + "{ b}}")


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\genfrac{(}{)}{0pt}{1}{a}{b}", r"\genfrac(){0pt}{1}{a}{b}", id="braced-delimiters"),
        pytest.param(r"\genfrac{\{}{\}}{1pt}{2}{a}{b}", r"\genfrac\{\}{1pt}{2}{a}{b}", id="braced-escaped-braces"),
        pytest.param(r"\genfrac{}{}{}0{a}{b}", r"\dfrac{a}{b}", id="dfrac"),
        pytest.param(r"\genfrac{}{}{}1{a}{b}", r"\tfrac{a}{b}", id="tfrac"),
        pytest.param(r"\genfrac{}{}{}{}{a}{b}", r"\frac{a}{b}", id="frac"),
    ],
)
def test_genfrac_arguments(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    "position",
    [
        pytest.param("t", id="top"),
        pytest.param("b", id="bottom"),
        pytest.param("c", id="center"),
        pytest.param("x", id="other-letter"),
    ],
)
def test_array_position(position: str) -> None:
    assert convert(rf"\begin{{array}}[{position}]{{c|l}} a & b \\ c & d \end{{array}}") == convert(
        r"\begin{array}{c|l} a & b \\ c & d \end{array}"
    )


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\mathnormal{dx}", "{dx}", id="letters"),
        pytest.param(r"\mathnormal{\alpha}", r"{\alpha}", id="greek"),
        pytest.param(r"\mathnormal d", "d", id="unbraced"),
        pytest.param(r"\mathnormal{2(}", "{2(}", id="number-and-fence"),
    ],
)
def test_mathnormal(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\operatorname*{\Delta}", r"\operatorname{\Delta}", id="star"),
        pytest.param(r"\operatornamewithlimits{\Delta}", r"\operatorname{\Delta}", id="withlimits"),
    ],
)
def test_operatorname_argument(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\unicode{65}", r"\unicode{x41}", id="decimal"),
        pytest.param(r"\unicode{0065}", r"\unicode{x41}", id="decimal-leading-zeros"),
        pytest.param(r"\unicode{120}", r"\unicode{x78}", id="decimal-three-digits"),
        pytest.param(r"\unicode{263A}", r"\unicode{x263A}", id="digits-and-letters"),
        pytest.param(r"\unicode{x65}", r"\unicode{101}", id="hexadecimal-after-x"),
        pytest.param(r"\unicode{1114111}", r"\unicode{x10FFFF}", id="decimal-last-code-point"),
        pytest.param("\\unicode{" + "0" * 4299 + "65}", r"\unicode{x41}", id="leading-zeros-past-int-digit-limit"),
        pytest.param(r"\unicode9786", r"\unicode{9}786", id="unbraced-one-digit"),
        pytest.param(r"\unicode 9786", r"\unicode{9}786", id="unbraced-after-a-space"),
        pytest.param(r"x^\unicode9786", r"x^\unicode{9}786", id="unbraced-as-a-superscript"),
        pytest.param(r"\def\u{\unicode}\u9786", r"\unicode{x9786}", id="unbraced-digits-after-a-macro"),
    ],
)
def test_unicode_code_point(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


def _outcome(latex: str) -> str:
    # The MathML, or the name of the latex2mathml exception that stopped the conversion
    try:
        return convert(latex)
    except Exception as error:
        if type(error).__module__ != "latex2mathml.exceptions":
            raise
        return type(error).__name__


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("\u0666\u0665", id="arabic-indic-digits"),
        pytest.param("\uff16\uff15", id="full-width-digits"),
        pytest.param("²", id="superscript-two"),
        pytest.param("1" + "0" * 7, id="eight-digits"),
        pytest.param("4" * 4301, id="past-int-digit-limit"),
    ],
)
def test_unicode_not_decimal(code: str) -> None:
    # Not ASCII digits, or more digits than 1114111 (U+10FFFF) has: the outcome of the same argument after x
    assert _outcome(rf"\unicode{{{code}}}") == _outcome(rf"\unicode{{x{code}}}")


@pytest.mark.parametrize(
    ("code", "reference"),
    [
        # Hexadecimal is written with x; an argument of one digit reads the same in decimal (#680)
        pytest.param("9", "&#x9;", id="tab"),
        pytest.param("xA", "&#xA;", id="line-feed"),
        pytest.param("xD", "&#xD;", id="carriage-return"),
        pytest.param("x20", "&#x20;", id="space"),
        pytest.param("xD7FF", "&#xD7FF;", id="below-surrogates"),
        pytest.param("xE000", "&#xE000;", id="above-surrogates"),
        pytest.param("xFFFD", "&#xFFFD;", id="fffd"),
        pytest.param("x10000", "&#x10000;", id="first-supplementary"),
        pytest.param("x10FFFF", "&#x10FFFF;", id="last-code-point"),
        pytest.param("x263a", "&#x263a;", id="lower-case"),
    ],
)
def test_unicode_well_formed(code: str, reference: str) -> None:
    mathml = convert(rf"\unicode{{{code}}}")
    assert mathml == (
        f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow><mi>{reference}</mi></mrow></math>'
    )
    fromstring(mathml)


@pytest.mark.parametrize(
    ("latex", "text"),
    [
        pytest.param(r"\big\|", "&#x02016;", id="double-bar"),
        pytest.param(r"\bigl\lfloor", "&#x0230A;", id="lfloor"),
        pytest.param(r"\Biggr\rfloor", "&#x0230B;", id="rfloor"),
        pytest.param(r"\bigm\vert", "&#x0007C;", id="vert"),
        pytest.param(r"\Bigg\backslash", "&#x0005C;", id="backslash"),
        pytest.param(r"\Big\uparrow", "&#x02191;", id="uparrow"),
        pytest.param(r"\bigg\foo", r"\foo", id="unknown-command"),
        pytest.param(r"\big(", "(", id="character"),
        pytest.param(r"\big[", "[", id="character-without-symbol"),
        pytest.param(r"\Bigr.", None, id="period"),
        pytest.param(r"\big\arrowvert", "&#x023D0;", id="arrowvert"),
        pytest.param(r"\bigl\Arrowvert", "&#x02016;", id="double-arrowvert"),
        pytest.param(r"\Bigg\bracevert", "&#x023AA;", id="bracevert"),
        pytest.param(r"\bigr>", "&#x027E9;", id="greater-than"),
        pytest.param(r"\big{\lfloor}", "&#x0230A;", id="braced-command"),
        pytest.param(r"\big{}", None, id="empty-group"),
        pytest.param(r"\big/", "/", id="slash"),
        pytest.param(r"\bigl\lvert", "&#x0007C;", id="lvert"),
        # MathJax's \lt and \gt, which its delimiter table maps to the angle brackets
        pytest.param(r"\big\lt", "&#x027E8;", id="lt"),
        pytest.param(r"\Biggr\gt", "&#x027E9;", id="gt"),
        pytest.param(r"\bigl{\lt}", "&#x027E8;", id="braced-lt"),
    ],
)
def test_big_delimiter(latex: str, text: Optional[str]) -> None:
    mo = convert_to_element(latex).find("mrow/mo")
    assert mo is not None
    assert mo.text == text


# pdflatex (amsmath) sets each pair in the same box; \big{} is its "Missing delimiter (. inserted)".
@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\bigl< x \bigr>", r"\bigl\langle x \bigr\rangle", id="less-and-greater-than"),
        pytest.param(r"\Bigl< x \Bigr>", r"\Bigl\langle x \Bigr\rangle", id="less-and-greater-than-big"),
        pytest.param(r"x \Bigr>", r"x \Bigr\rangle", id="greater-than-alone"),
        pytest.param(r"\big{(} x", r"\big( x", id="braced-character"),
        pytest.param(r"\Bigl{\{} x \Bigr{\}}", r"\Bigl\{ x \Bigr\}", id="braced-escaped-braces"),
        pytest.param(r"\big{<} x", r"\big< x", id="braced-less-than"),
        pytest.param(r"\big{.} x", r"\big. x", id="braced-period"),
        pytest.param(r"\big{} x", r"\big. x", id="empty-group"),
        pytest.param(r"\newcommand{\X}{x} \big{(\X} y", r"\big{(x} y", id="macro-after-braced-delimiter"),
        pytest.param(r"\def\X{(}\big\X x", r"\big( x", id="macro"),
        pytest.param(
            r"\newcommand{\la}{\langle}\bigl\la x \bigr\rangle", r"\bigl\langle x \bigr\rangle", id="macro-newcommand"
        ),
        pytest.param(r"\def\X{(}\big{\X} x", r"\big( x", id="macro-in-group"),
        pytest.param(r"\def\Y{(}\def\X{\Y}\big\X x", r"\big( x", id="macro-of-a-macro"),
        pytest.param(r"\def\X{(y}\big\X x", r"\big{(y} x", id="macro-of-delimiter-and-more"),
        pytest.param(r"\def\X{(}\big{\X y} x", r"\big{(y} x", id="macro-in-group-and-more"),
        pytest.param(r"\def\E{}\big\E x", r"\big. x", id="empty-macro"),
        pytest.param(r"\newcommand{\id}[1]{#1}\big{\id(} x", r"\big( x", id="macro-with-a-parameter"),
        pytest.param(r"\def\X{<}\Bigl\X x \Bigr>", r"\Bigl\langle x \Bigr\rangle", id="macro-of-less-than"),
        pytest.param(r"\def\X{\arrowvert}\big\X x", r"\big\arrowvert x", id="macro-of-arrowvert"),
        # The tokenizer reads .5 as one number; pdflatex reads the delimiter . and then 5.
        pytest.param(r"\big.5", r"\big. 5", id="period-then-digit"),
        pytest.param(r"\Bigg.25", r"\Bigg. 25", id="period-then-digits"),
        pytest.param(r"\bigl.5 x \bigr)", r"\bigl. 5 x \bigr)", id="period-then-digit-and-more"),
        pytest.param(r"\big.5^2", r"\big. 5^2", id="period-then-digit-with-superscript"),
        pytest.param(r"{\big.5}", r"{\big. 5}", id="period-then-digit-in-group"),
        pytest.param(r"\big{.5}", r"\big{. 5}", id="braced-period-then-digit"),
        pytest.param(r"\def\d{.5}\big\d", r"\big{. 5}", id="macro-of-period-then-digit"),
        pytest.param(r"\def\b{\big}\b.5", r"\big. 5", id="macro-of-big"),
    ],
)
def test_big_delimiter_as_pdflatex(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


def test_big_braced_delimiter_counts_macro_depth() -> None:
    with pytest.raises(RecursionError, match=r"^Maximum macro expansion depth \(\d+\) exceeded$"):
        convert(r"\def\x{\big{(\x}}\x")


def _big_macro_chain(length: int) -> str:
    # \big\ma x, where \ma expands to \mb, \mb to \mc, and so on for length macros, the last to "(".
    # TeX names are letters, so the digits of each index become letters.
    names = [r"\m" + "".join(chr(ord("a") + int(digit)) for digit in str(i)) for i in range(length)]
    definitions = "".join(rf"\def{name}{{{following}}}" for name, following in zip(names, [*names[1:], "("]))
    return definitions + r"\big" + names[0] + " x"


def test_big_macro_delimiter_at_depth_limit() -> None:
    assert convert(_big_macro_chain(MAX_MACRO_DEPTH)) == convert(r"\big( x")


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(_big_macro_chain(MAX_MACRO_DEPTH + 1), id="one-past-the-limit"),
        pytest.param(r"\def\x{\x}\big\x", id="recursive"),
    ],
)
def test_big_macro_delimiter_over_depth_limit(latex: str) -> None:
    # The delimiter's macros are expanded through the token stream, so its depth limit and its own error apply.
    with pytest.raises(MaxMacroDepthExceededError, match=r"^Maximum macro expansion depth \(100\) exceeded$") as error:
        convert(latex)
    assert type(error.value) is MaxMacroDepthExceededError


def test_big_macro_delimiter_arguments_past_the_delimiter() -> None:
    # pdflatex reports "Missing delimiter (. inserted)": the macro's argument is not in \big's.
    with pytest.raises(NoAvailableTokensError):
        convert(r"\newcommand{\id}[1]{#1}\big\id( x")


# pdflatex stops when the input or the group ends where \big's delimiter should be.
@pytest.mark.parametrize(
    ("latex", "exception"),
    [
        pytest.param(r"\big", NoAvailableTokensError, id="end-of-input"),
        # A script lets its operand's own error through (#663), so this is not a missing superscript.
        pytest.param(r"x^\big", NoAvailableTokensError, id="end-of-input-in-superscript"),
        pytest.param(r"{\big}", NoAvailableTokensError, id="closing-brace"),
        pytest.param(r"\big}", NoAvailableTokensError, id="stray-closing-brace"),
        pytest.param(r"{\big", NoAvailableTokensError, id="end-of-input-in-group"),
        pytest.param(r"\left(\big\right)", NoAvailableTokensError, id="right"),
        pytest.param(r"\sqrt[\big]{x}", NoAvailableTokensError, id="closing-bracket"),
    ],
)
def test_big_missing_delimiter(latex: str, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        convert(latex)


def test_big_period_then_digit_as_superscript() -> None:
    # pdflatex sets x^\big.5 as x^{\big.}5. The walker cannot hand the 5 back to the superscript's caller, so it
    # stays in the superscript, in the delimiter's box; the msup keeps its two children and the 5 is not lost.
    math = convert_to_element(r"x^\big.5")
    msup = math.find("mrow/msup")
    assert msup is not None
    assert len(msup) == 2
    assert [mn.text for mn in math.iter("mn")] == ["5"]


@pytest.mark.parametrize(
    ("latex", "texts"),
    [
        pytest.param(r"\genfrac\lfloor\rfloor{0pt}{1}{a}{b}", ["&#x0230A;", "&#x0230B;"], id="genfrac-floor"),
        pytest.param(r"\genfrac\vert\vert{0pt}{1}{a}{b}", ["&#x0007C;", "&#x0007C;"], id="genfrac-vert"),
        pytest.param(r"\genfrac\|\|{0pt}{1}{a}{b}", ["&#x02016;", "&#x02016;"], id="genfrac-double-bar"),
        pytest.param(r"\genfrac\{\}{0pt}{1}{a}{b}", ["&#x0007B;", "&#x0007D;"], id="genfrac-escaped-braces"),
        pytest.param(r"\genfrac.\rangle{0pt}{1}{a}{b}", ["&#x027E9;"], id="genfrac-empty-left"),
        pytest.param(r"\genfrac\langle.{0pt}{1}{a}{b}", ["&#x027E8;"], id="genfrac-empty-right"),
        pytest.param(r"\genfrac[|{0pt}{1}{a}{b}", ["[", "&#x0007C;"], id="genfrac-characters"),
        pytest.param(r"a \atopwithdelims\langle\rangle b", ["&#x027E8;", "&#x027E9;"], id="atopwithdelims"),
        pytest.param(r"a \abovewithdelims\langle\rangle 1pt b", ["&#x027E8;", "&#x027E9;"], id="abovewithdelims"),
        pytest.param(r"a \brace b", ["{", "}"], id="brace"),
        pytest.param(r"\genfrac<>{0pt}{1}{a}{b}", ["&#x027E8;", "&#x027E9;"], id="genfrac-less-and-greater-than"),
        pytest.param(r"\genfrac\arrowvert\Arrowvert{0pt}{1}{a}{b}", ["&#x023D0;", "&#x02016;"], id="genfrac-arrowvert"),
        pytest.param(r"\genfrac\bracevert\bracevert{0pt}{1}{a}{b}", ["&#x023AA;", "&#x023AA;"], id="genfrac-bracevert"),
        # MathJax's \lt and \gt, which its delimiter table maps to the angle brackets
        pytest.param(r"\genfrac\lt\gt{0pt}{1}{a}{b}", ["&#x027E8;", "&#x027E9;"], id="genfrac-lt-and-gt"),
        pytest.param(r"a \atopwithdelims\lt\gt b", ["&#x027E8;", "&#x027E9;"], id="atopwithdelims-lt-and-gt"),
        pytest.param(r"a \abovewithdelims\gt\lt 1pt b", ["&#x027E9;", "&#x027E8;"], id="abovewithdelims-gt-and-lt"),
    ],
)
def test_fraction_delimiters(latex: str, texts: list[str]) -> None:
    assert [mo.text for mo in convert_to_element(latex).iter("mo") if "minsize" in mo.attrib] == texts


# Each delimiter pdflatex accepts (with amsmath and amssymb), and MathJax's \lt and \gt, gives the character of
# MathJax's delimiter tables (BaseMappings.ts, and AmsMappings.ts for \lvert to \lrcorner).
@pytest.mark.parametrize(
    ("delimiter", "character"),
    [
        pytest.param("(", "(", id="left-parenthesis"),
        pytest.param(")", ")", id="right-parenthesis"),
        pytest.param("[", "[", id="left-bracket"),
        pytest.param("]", "]", id="right-bracket"),
        pytest.param("<", "\u27e8", id="less-than"),
        pytest.param(">", "\u27e9", id="greater-than"),
        pytest.param(r"\lt", "\u27e8", id="lt"),
        pytest.param(r"\gt", "\u27e9", id="gt"),
        pytest.param("/", "/", id="slash"),
        pytest.param("|", "|", id="bar"),
        pytest.param(r"\lmoustache", "\u23b0", id="lmoustache"),
        pytest.param(r"\rmoustache", "\u23b1", id="rmoustache"),
        pytest.param(r"\lgroup", "\u27ee", id="lgroup"),
        pytest.param(r"\rgroup", "\u27ef", id="rgroup"),
        pytest.param(r"\arrowvert", "\u23d0", id="arrowvert"),
        pytest.param(r"\Arrowvert", "\u2016", id="Arrowvert"),
        pytest.param(r"\bracevert", "\u23aa", id="bracevert"),
        pytest.param(r"\Vert", "\u2016", id="Vert"),
        pytest.param(r"\|", "\u2016", id="double-bar"),
        pytest.param(r"\vert", "|", id="vert"),
        pytest.param(r"\uparrow", "\u2191", id="uparrow"),
        pytest.param(r"\downarrow", "\u2193", id="downarrow"),
        pytest.param(r"\updownarrow", "\u2195", id="updownarrow"),
        pytest.param(r"\Uparrow", "\u21d1", id="Uparrow"),
        pytest.param(r"\Downarrow", "\u21d3", id="Downarrow"),
        pytest.param(r"\Updownarrow", "\u21d5", id="Updownarrow"),
        pytest.param(r"\backslash", "\\", id="backslash"),
        pytest.param(r"\rangle", "\u27e9", id="rangle"),
        pytest.param(r"\langle", "\u27e8", id="langle"),
        pytest.param(r"\rbrace", "}", id="rbrace"),
        pytest.param(r"\lbrace", "{", id="lbrace"),
        pytest.param(r"\}", "}", id="escaped-right-brace"),
        pytest.param(r"\{", "{", id="escaped-left-brace"),
        pytest.param(r"\rceil", "\u2309", id="rceil"),
        pytest.param(r"\lceil", "\u2308", id="lceil"),
        pytest.param(r"\rfloor", "\u230b", id="rfloor"),
        pytest.param(r"\lfloor", "\u230a", id="lfloor"),
        pytest.param(r"\lbrack", "[", id="lbrack"),
        pytest.param(r"\rbrack", "]", id="rbrack"),
        pytest.param(r"\lvert", "|", id="lvert"),
        pytest.param(r"\rvert", "|", id="rvert"),
        pytest.param(r"\lVert", "\u2016", id="lVert"),
        pytest.param(r"\rVert", "\u2016", id="rVert"),
        pytest.param(r"\ulcorner", "\u231c", id="ulcorner"),
        pytest.param(r"\urcorner", "\u231d", id="urcorner"),
        pytest.param(r"\llcorner", "\u231e", id="llcorner"),
        pytest.param(r"\lrcorner", "\u231f", id="lrcorner"),
    ],
)
def test_fraction_delimiter_characters(delimiter: str, character: str) -> None:
    for latex in (rf"\genfrac{delimiter}.{{0pt}}{{1}}{{a}}{{b}}", rf"a \atopwithdelims.{delimiter} b"):
        math = convert_to_element(latex)
        assert [html.unescape(mo.text or "") for mo in math.iter("mo") if "minsize" in mo.attrib] == [character]


# pdflatex stops with "Missing delimiter (. inserted)" where a fraction's delimiter is not one.
@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"a \atopwithdelims\vert y b", id="command-then-letter"),
        pytest.param(r"\genfrac\langle a{0pt}{1}{a}{b}", id="genfrac-command-then-letter"),
        pytest.param(r"a \abovewithdelims(y 1pt b", id="character-then-letter"),
        pytest.param(r"a \atopwithdelims xy b", id="letters"),
        pytest.param(r"\genfrac ab{0pt}{1}{x}{y}", id="genfrac-letters"),
        pytest.param(r"a \atopwithdelims 1) b", id="digit"),
        pytest.param(r"a \atopwithdelims+. b", id="plus"),
        pytest.param(r"a \atopwithdelims\mid. b", id="relation"),
        pytest.param(r"a \atopwithdelims\lparen. b", id="undefined-command"),
        pytest.param(r"\genfrac\text{}{0pt}{1}{a}{b}", id="text"),
        pytest.param(r"\genfrac\text{ab}{0pt}{1}{a}{b}", id="text-with-content"),
        pytest.param(r"\genfrac\verb||{0pt}{1}{a}{b}", id="verb"),
        pytest.param(r"a \atopwithdelims\text{} b", id="atopwithdelims-text"),
        pytest.param(r"a \atopwithdelims\foo) b", id="undefined-macro"),
        pytest.param(r"\genfrac\foo){0pt}{1}{a}{b}", id="genfrac-undefined-macro"),
        pytest.param(r"\def\y{y}a \atopwithdelims(\y b", id="macro-of-a-letter"),
        pytest.param("\\newcommand{\\e}{}a \\atopwithdelims\\e\\", id="empty-macro-then-backslash"),
        pytest.param(r"{a \atopwithdelims(} b", id="closing-brace"),
        pytest.param(r"\left(a \atopwithdelims(\right)", id="right"),
    ],
)
def test_fraction_delimiter_not_a_delimiter(latex: str) -> None:
    with pytest.raises(InvalidDelimiterError):
        convert(latex)


# A braced \genfrac delimiter holds one delimiter or none: pdflatex stops at {ab} and {X} ("Missing delimiter") and at
# {((} ("Missing number"), and sets a macro in braces as its expansion.
@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\genfrac{ab}{)}{0pt}{1}{a}{b}", id="letters"),
        pytest.param(r"\genfrac{X}{)}{0pt}{1}{a}{b}", id="letter"),
        pytest.param(r"\genfrac{((}{)}{0pt}{1}{a}{b}", id="two-delimiters"),
        pytest.param(r"\genfrac{(}{y}{0pt}{1}{a}{b}", id="right-letter"),
    ],
)
def test_genfrac_braced_delimiter_not_a_delimiter(latex: str) -> None:
    with pytest.raises(InvalidDelimiterError):
        convert(latex)


def test_genfrac_braced_delimiter_macro() -> None:
    assert convert(r"\def\l{\langle}\genfrac{\l}{\rangle}{0pt}{1}{a}{b}") == convert(
        r"\genfrac\langle\rangle{0pt}{1}{a}{b}"
    )


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"a \atopwithdelims", id="atopwithdelims"),
        pytest.param(r"a \atopwithdelims(", id="atopwithdelims-one-delimiter"),
        pytest.param(r"a \abovewithdelims", id="abovewithdelims"),
        pytest.param(r"\genfrac", id="genfrac"),
        pytest.param(r"\genfrac(", id="genfrac-one-delimiter"),
        pytest.param(r"\newcommand{\e}{}a \atopwithdelims(\e", id="empty-macro"),
        pytest.param(r"\newcommand{\id}[1]{#1}a \atopwithdelims\id", id="macro-without-its-argument"),
    ],
)
def test_fraction_delimiter_missing(latex: str) -> None:
    with pytest.raises(NoAvailableTokensError):
        convert(latex)


# pdflatex (amsmath) sets each pair in the same box.
@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\genfrac<>{0pt}{1}{a}{b}", r"\genfrac\langle\rangle{0pt}{1}{a}{b}", id="genfrac-less-than"),
        pytest.param(r"a \atopwithdelims<> b", r"a \atopwithdelims\langle\rangle b", id="atopwithdelims-less-than"),
        pytest.param(
            r"a \abovewithdelims<> 1pt b", r"a \abovewithdelims\langle\rangle 1pt b", id="abovewithdelims-less-than"
        ),
        pytest.param(
            r"\newcommand{\la}{\langle}\genfrac\la\rangle{0pt}{1}{a}{b}",
            r"\genfrac\langle\rangle{0pt}{1}{a}{b}",
            id="genfrac-macro-left",
        ),
        pytest.param(
            r"\def\ra{\rangle}\genfrac\langle\ra{0pt}{1}{a}{b}",
            r"\genfrac\langle\rangle{0pt}{1}{a}{b}",
            id="genfrac-macro-right",
        ),
        pytest.param(
            r"\newcommand{\la}{\langle}a \atopwithdelims\la\rangle b",
            r"a \atopwithdelims\langle\rangle b",
            id="atopwithdelims-macro-left",
        ),
        pytest.param(
            r"\newcommand{\ra}{\rangle}a \atopwithdelims\langle\ra b",
            r"a \atopwithdelims\langle\rangle b",
            id="atopwithdelims-macro-right",
        ),
        pytest.param(
            r"\newcommand{\la}{\langle}a \abovewithdelims\la\rangle 1pt b",
            r"a \abovewithdelims\langle\rangle 1pt b",
            id="abovewithdelims-macro-left",
        ),
        pytest.param(
            r"\newcommand{\ra}{\rangle}a \abovewithdelims\langle\ra 1pt b",
            r"a \abovewithdelims\langle\rangle 1pt b",
            id="abovewithdelims-macro-right",
        ),
        pytest.param(
            r"\newcommand{\lb}{\langle}\newcommand{\la}{\lb}\genfrac\la\rangle{0pt}{1}{a}{b}",
            r"\genfrac\langle\rangle{0pt}{1}{a}{b}",
            id="macro-of-a-macro",
        ),
        pytest.param(
            r"\newcommand{\la}{\langle}\newcommand{\g}{\genfrac\la\rangle{0pt}{1}{a}{b}}\g",
            r"\genfrac\langle\rangle{0pt}{1}{a}{b}",
            id="inside-a-macro",
        ),
        pytest.param(
            r"\newcommand{\lr}{\langle\rangle}a \atopwithdelims\lr b",
            r"a \atopwithdelims\langle\rangle b",
            id="macro-of-both",
        ),
        pytest.param(
            r"\newcommand{\e}{}a \atopwithdelims\e\langle\rangle b",
            r"a \atopwithdelims\langle\rangle b",
            id="empty-macro",
        ),
        pytest.param(
            r"\newcommand{\id}[1]{#1}a \atopwithdelims\id<> b",
            r"a \atopwithdelims\langle\rangle b",
            id="macro-with-argument",
        ),
        pytest.param(r"a \atopwithdelims(.5 b", r"a \atopwithdelims(. 5 b", id="period-then-digit"),
        pytest.param(r"a \atopwithdelims..5 b", r"a \atopwithdelims.. 5 b", id="periods-then-digit"),
    ],
)
def test_fraction_delimiters_as_pdflatex(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\skew{1}{\hat}{a}", r"\skew1\hat a", id="braced-arguments"),
        pytest.param(r"\skew1\hat{a}", r"\skew1\hat a", id="braced-base"),
        pytest.param(r"\skew1\hat{ab}", r"\skew{1}{\hat}{ab}", id="braced-base-two-letters"),
        pytest.param(r"\skew1ab", r"\skew1{a}b", id="letter"),
        pytest.param(r"\skew1{ab}{c}x", r"\skew1{ab}c x", id="two-letters"),
        pytest.param(r"\skew3\mathbf a", r"\skew3{\mathbf}a", id="font-command"),
        pytest.param(r"\newcommand{\h}{\hat}\skew1\h a", r"\skew1\hat a", id="macro"),
        pytest.param(r"\def\h{\hat}\skew1\h a", r"\skew1\hat a", id="macro-def"),
        pytest.param(r"\newcommand{\h}{\hat}\skew{1}{\h}{a}", r"\skew1\hat a", id="macro-braced"),
        pytest.param(r"\newcommand{\h}[1]{\hat{#1}}\skew1\h a", r"\skew1\hat a", id="macro-with-a-parameter"),
        pytest.param(r"\newcommand{\h}{\hat b}\skew1\h a", r"\skew1{\hat b}a", id="macro-of-two-tokens"),
        pytest.param(r"\newcommand{\h}{\hat}\skew1{\h b}a", r"\skew1{\hat b}a", id="macro-inside-the-accent"),
        pytest.param(r"\def\h{\hat}\skew{12}\h a", r"\skew{12}\hat a", id="macro-two-digit-amount"),
        pytest.param(r"\def\h{\hat}\skew1\h a\h b", r"\skew1\hat a\hat b", id="macro-used-again-after"),
        pytest.param(r"\def\h{\hat}\frac{\skew1\h a}{b}", r"\frac{\skew1\hat a}{b}", id="macro-in-a-group"),
        pytest.param(r"\def\h{b}x^\skew1\h a c", r"x^\skew1ba c", id="macro-as-an-argument"),
        pytest.param(r"\def\h{c}\frac a\skew1\h b d", r"\frac a\skew1cb d", id="macro-as-the-second-argument"),
    ],
)
def test_skew_arguments(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


def test_skew_macro_accent_in_display() -> None:
    latex = r"\def\h{\hat}\skew1\h a\sum_{i}^{n}"
    assert convert(latex, display="block") == convert(r"\skew1\hat a\sum_{i}^{n}", display="block")


def _skew_definition(half: str, accent: str, base: str) -> str:
    r"""What LaTeX sets for \skew{amount}{accent}{base}: {\mkern h accent{\mkern-h{base}\mkern h}\mkern-h}, h in em."""
    return rf"{{\mkern{half}em {accent}{{\mkern-{half}em{{{base}}}\mkern{half}em}}\mkern-{half}em}}"


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\skew8ab", _skew_definition("0.222", "a", "b"), id="not-an-accent"),
        pytest.param(r"x^\skew1ab c", rf"x^{_skew_definition('0.028', 'a', 'b')} c", id="as-an-argument"),
        pytest.param(r"\skew1a=b", _skew_definition("0.028", "a", "=") + "b", id="relation-as-the-base"),
        pytest.param(r"\skew1a+b", _skew_definition("0.028", "a", "+") + "b", id="binary-operator-as-the-base"),
        pytest.param(r"\skew1\rm ab", _skew_definition("0.028", r"\rm", "a") + "b", id="font-switch"),
        pytest.param(r"\skew1{\rm}ab", _skew_definition("0.028", r"\rm", "a") + "b", id="braced-font-switch"),
        pytest.param(r"\skew1\bf ab", _skew_definition("0.028", r"\bf", "a") + "b", id="bold-switch"),
        pytest.param(
            r"\skew1\scriptstyle ab", _skew_definition("0.028", r"\scriptstyle", "a") + "b", id="style-switch"
        ),
        pytest.param(
            r"\skew1\displaystyle a\frac12",
            _skew_definition("0.028", r"\displaystyle", "a") + r"\frac12",
            id="display-style-switch",
        ),
        pytest.param(r"\skew1{\hat\bar}a", _skew_definition("0.028", r"\hat\bar", "a"), id="two-accents"),
        pytest.param(r"\skew1{\hat\hat}a", _skew_definition("0.028", r"\hat\hat", "a"), id="accent-twice"),
        pytest.param(r"\skew1{\boldsymbol\hat}a", _skew_definition("0.028", r"\boldsymbol\hat", "a"), id="bold-accent"),
        pytest.param(r"\skew1{a\hat}b", _skew_definition("0.028", r"a\hat", "b"), id="letter-then-accent"),
        pytest.param(r"\skew1{\sqrt[3]}a", _skew_definition("0.028", r"\sqrt[3]", "a"), id="root-index"),
        pytest.param(r"\skew1{x^}a", _skew_definition("0.028", "x^", "a"), id="superscript"),
        pytest.param(r"\skew1{x_}a", _skew_definition("0.028", "x_", "a"), id="subscript"),
        pytest.param(r"\skew1{\frac a}b", _skew_definition("0.028", r"\frac a", "b"), id="numerator"),
        pytest.param(r"\skew1{\binom a}b", _skew_definition("0.028", r"\binom a", "b"), id="binom-top"),
        pytest.param(r"\skew1{\overset x}a", _skew_definition("0.028", r"\overset x", "a"), id="overset"),
        pytest.param(
            r"\newcommand{\h}[1]{\left(#1\right)}\skew1\h a",
            r"\newcommand{\h}[1]{\left(#1\right)}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-left-and-right",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\overset{x}{#1}}\skew1\h a",
            r"\newcommand{\h}[1]{\overset{x}{#1}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-overset",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{#1}\skew1\h ab",
            r"\newcommand{\h}[1]{#1}" + _skew_definition("0.028", r"\h", "a") + "b",
            id="macro-setting-its-argument",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\hat{\bar{#1}}}\skew1\h a",
            r"\newcommand{\h}[1]{\hat{\bar{#1}}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-two-accents",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\hat{#1x}}\skew1\h a",
            r"\newcommand{\h}[1]{\hat{#1x}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-an-accent-over-more-than-the-base",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\hat{x{#1}z}}\skew1\h a",
            r"\newcommand{\h}[1]{\hat{x{#1}z}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-an-accent-over-a-group-holding-the-base",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\xrightarrow[#1]{y}}\skew1\h a",
            r"\newcommand{\h}[1]{\xrightarrow[#1]{y}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-with-the-base-under-an-arrow",
        ),
        pytest.param(
            r"\newcommand{\h}[1]{\hat{\mkern-0.028em x\mkern0.028em}}\skew1\h a",
            r"\newcommand{\h}[1]{\hat{\mkern-0.028em x\mkern0.028em}}" + _skew_definition("0.028", r"\h", "a"),
            id="macro-dropping-the-base",
        ),
        pytest.param(
            r"\skew1{\textcolor{red}}a", _skew_definition("0.028", r"\textcolor{red}", "a"), id="color-taking-the-base"
        ),
        pytest.param(r"\skew1{\def\y{z}}\y", r"\skew1{}z", id="definition-in-the-accent"),
        pytest.param(r"\skew1{\newcommand{\y}{z}}\y a", r"\skew1{}za", id="newcommand-in-the-accent"),
    ],
)
def test_skew_as_tex_defines_it(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param("\\mbox{a % c\n  b}", r"\mbox{a b}", id="mbox"),
        pytest.param("\\hbox{%c\nab}", r"\hbox{ab}", id="hbox"),
        pytest.param("\\textrm{a%\nb}", r"\textrm{ab}", id="bare-percent"),
        pytest.param("\\textbf{a %c\nb %d\nc}", r"\textbf{a b c}", id="two-comments"),
        pytest.param("\\color{red%c\n}x", r"\color{red}x", id="color"),
        pytest.param("\\textcolor{red%c\n}{x}", r"\textcolor{red}{x}", id="textcolor"),
        pytest.param("\\text{a %c\rb}", r"\text{a b}", id="carriage-return"),
        pytest.param("\\mbox{a%c\rb}", r"\mbox{ab}", id="mbox-carriage-return"),
    ],
)
def test_comment_in_text(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    "command",
    [
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_math_in_text_takes_the_style_around_it(command: str) -> None:
    # amsmath sets the math in \text in the style around it: in a block formula \sum puts its limits below.
    assert convert(command + r"{a $\sum_i x$}", display="block") == convert(
        command + r"{a $\sum\limits_i x$}", display="block"
    )
    assert convert(command + r"{a $\sum_i x$}") == convert(command + r"{a $\sum\nolimits_i x$}")


@pytest.mark.parametrize("command", [r"\hbox", r"\mbox"])
def test_math_in_a_box_is_in_text_style(command: str) -> None:
    assert convert(command + r"{a $\sum_i x$}", display="block") == convert(
        command + r"{a $\sum\nolimits_i x$}", display="block"
    )


@pytest.mark.parametrize(
    "empty",
    [
        pytest.param("$$", id="empty"),
        pytest.param("$ $", id="blank"),
        pytest.param("$%c\n$", id="comment"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        r"\hbox",
        r"\mbox",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_empty_formula_in_text(command: str, empty: str) -> None:
    # pdflatex sets an empty formula in text without error.
    assert convert(command + "{a " + empty + " b}") == convert(command + "{a $$ b}")


@pytest.mark.parametrize(
    "argument",
    [
        pytest.param("{a $x}", id="unclosed"),
        pytest.param("{$}", id="dollar-alone"),
        pytest.param("{$x$ $}", id="second-formula"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        r"\hbox",
        r"\mbox",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_unterminated_formula_in_text_raises(command: str, argument: str) -> None:
    # pdflatex stops at a formula the argument ends inside ("Missing $ inserted"), and MathJax raises "Math mode is
    # not properly terminated".
    with pytest.raises(NoAvailableTokensError) as error:
        convert(command + argument)
    assert type(error.value) is NoAvailableTokensError


# With an empty style, pdflatex sets \genfrac in the current style: its delimiters are those of style 0 in display
# style and those of style 1, 2 or 3 elsewhere.
@pytest.mark.parametrize(
    ("latex", "display", "size"),
    [
        pytest.param(r"\genfrac(){0pt}{}{a}{b}", "inline", "1.2em", id="inline"),
        pytest.param(r"\genfrac(){0pt}{}{a}{b}", "block", "2.047em", id="block"),
        pytest.param(r"x^{\genfrac(){0pt}{}{a}{b}}", "inline", "1.2em", id="superscript"),
        pytest.param(r"x^{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="superscript-in-block"),
        pytest.param(r"x_{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="subscript-in-block"),
        pytest.param(r"x_1^{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="subscript-and-superscript-in-block"),
        pytest.param(r"\sum_{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="limit-in-block"),
        pytest.param(r"\sum_1^{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="limits-in-block"),
        pytest.param(r"\overbrace{x}^{\genfrac(){0pt}{}{a}{b}}", "block", "1.2em", id="overbrace-in-block"),
        pytest.param(r"\sqrt[{\genfrac(){0pt}{}{a}{b}}]{x}", "block", "1.2em", id="root-index-in-block"),
        pytest.param(r"\frac{\genfrac(){0pt}{}{a}{b}}{c}", "block", "1.2em", id="numerator-in-block"),
        pytest.param(r"\begin{matrix}{\genfrac(){0pt}{}{a}{b}}\end{matrix}", "block", "1.2em", id="matrix-in-block"),
        pytest.param(r"\textstyle\genfrac(){0pt}{}{a}{b}", "block", "1.2em", id="textstyle-in-block"),
        pytest.param(r"\displaystyle\genfrac(){0pt}{}{a}{b}", "inline", "2.047em", id="displaystyle"),
        pytest.param(r"a\sqrt{\genfrac(){0pt}{}{a}{b}}", "block", "2.047em", id="square-root-in-block"),
        pytest.param(r"\overset{x}{\genfrac(){0pt}{}{a}{b}}", "block", "2.047em", id="base-in-block"),
        pytest.param(r"\begin{align}{\genfrac(){0pt}{}{a}{b}}\end{align}", "block", "2.047em", id="align"),
    ],
)
def test_genfrac_empty_style_delimiters(latex: str, display: str, size: str) -> None:
    math = convert_to_element(latex, display=display)
    assert [mo.get("minsize") for mo in math.iter("mo") if "minsize" in mo.attrib] == [size, size]


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\boldsymbol{\mathbf{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-mathbf"),
        pytest.param(r"\bm{\mathbf{\mathrm{d}}}", r"\bm{{\mathrm{d}}}", id="bm-mathbf"),
        pytest.param(r"\pmb{\mathbf{\mathrm{d}}}", r"\pmb{{\mathrm{d}}}", id="pmb-mathbf"),
        pytest.param(r"\boldsymbol{\bold{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-bold"),
        pytest.param(r"\boldsymbol{{\bf \mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-bf-group"),
        pytest.param(r"\boldsymbol{\bf\mathrm{d}}", r"\boldsymbol{\mathrm{d}}", id="boldsymbol-bf"),
        pytest.param(r"\boldsymbol{\mathit{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-mathit"),
        pytest.param(r"\boldsymbol{\mathrm{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-mathrm"),
        pytest.param(r"\boldsymbol{\mathnormal{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-mathnormal"),
        pytest.param(r"\boldsymbol{\mathbb{\mathrm{d}}}", r"\boldsymbol{{\mathrm{d}}}", id="boldsymbol-mathbb"),
        pytest.param(r"\boldsymbol{\rm d}", r"\boldsymbol{\mathrm{d}}", id="boldsymbol-rm"),
        pytest.param(r"\pmb{\rm d}", r"\pmb{\mathrm{d}}", id="pmb-rm"),
    ],
)
def test_mathrm_inside_emboldening_font(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\mathit\mathrm{d}", r"{}d", id="mathit-mathrm"),
        pytest.param(r"\mathbf\mathrm{d}x", r"{}dx", id="mathbf-mathrm"),
        pytest.param(r"\mathbf\mathrm\mathrm{d}", r"{}\mathrm{d}", id="mathbf-mathrm-mathrm"),
        pytest.param(r"\Bbb\mathrm{d}", r"{}d", id="bbb-mathrm"),
        pytest.param(r"\mathbf{\mathrm}d", r"\mathbf{\mathrm{}}d", id="mathrm-ends-mathbf"),
        pytest.param(r"\mathbf{x\mathrm}d", r"\mathbf{x\mathrm{}}d", id="mathrm-ends-mathbf-after-x"),
        pytest.param(r"\bold{\mathrm}d", r"\bold{\mathrm{}}d", id="mathrm-ends-bold"),
        pytest.param(r"\mathbf{\color{red}\mathrm}d", r"\mathbf{\color{red}\mathrm{}}d", id="mathrm-ends-color"),
        pytest.param(r"\mathbf{x\over\mathrm}d", r"\mathbf{x\over\mathrm{}}d", id="mathrm-ends-denominator"),
        pytest.param(r"\mathbf{\substack{a}\mathrm}d", r"\mathbf{\substack{a}\mathrm{}}d", id="mathrm-ends-substack"),
        pytest.param(r"\def\g{\mathrm}\mathbf{x\g}d", r"\mathbf{x\mathrm{}}d", id="macro-ends-mathbf"),
        pytest.param(r"\newcommand{\f}[1]{\mathbf{#1}}\f\mathrm{d}", r"\mathbf{\mathrm{}}d", id="macro-mathbf"),
        pytest.param(r"\newcommand{\f}[1]{\mathsf{#1}}\f\mathrm{d}", r"\mathsf{\mathrm{}}d", id="macro-mathsf"),
        pytest.param(r"\newcommand{\f}[1]{\mathrm{#1}}\f\mathrm{d}", r"\mathrm{\mathrm{}}d", id="macro-mathrm"),
        pytest.param(r"\def\f#1{\mathbf{#1}}\f\mathrm{d}x", r"\mathbf{\mathrm{}}dx", id="def-mathbf"),
    ],
)
def test_math_alphabet_takes_closing_egroup(latex: str, expected: str) -> None:
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "exception"),
    [
        pytest.param("f^a^b", DoubleSuperscriptsError, id="double-superscript"),
        pytest.param("f''^2", DoubleSuperscriptsError, id="double-superscript-prime"),
        pytest.param("f_a_b", DoubleSubscriptsError, id="double-subscript"),
        pytest.param(
            r"\newenvironment{myenv}{\begin{bmatrix}}{\end{bmatrix}} \begin{myenv} 1 & 2",
            MissingEndError,
            id="newenvironment-missing-end",
        ),
        pytest.param(r"\def\A{\A} \A", RecursionError, id="macro-recursion-depth"),
        pytest.param(r"\unicode{}", InvalidUnicodeError, id="issue-679-unicode-empty"),
        pytest.param(r"\unicode{x}", InvalidUnicodeError, id="issue-679-unicode-prefix-only"),
        pytest.param(r"\unicode{0x}", InvalidUnicodeError, id="issue-679-unicode-0x-prefix-only"),
        pytest.param(r"\unicode{zz}", InvalidUnicodeError, id="issue-679-unicode-not-hexadecimal"),
        pytest.param(r"\unicode{x41z}", InvalidUnicodeError, id="issue-679-unicode-trailing-letter"),
        pytest.param(r"\unicode{xx41}", InvalidUnicodeError, id="issue-679-unicode-two-prefixes"),
        pytest.param(r"\unicode{0}", InvalidUnicodeError, id="issue-679-unicode-zero"),
        pytest.param(r"\unicode{5}", InvalidUnicodeError, id="issue-679-unicode-control-character"),
        pytest.param(r"\unicode{8}", InvalidUnicodeError, id="issue-679-unicode-below-tab"),
        pytest.param(r"\unicode{xB}", InvalidUnicodeError, id="issue-679-unicode-between-line-feed-and-return"),
        pytest.param(r"\unicode{x1F}", InvalidUnicodeError, id="issue-679-unicode-below-space"),
        pytest.param(r"\unicode{xD800}", InvalidUnicodeError, id="issue-679-unicode-first-surrogate"),
        pytest.param(r"\unicode{xDFFF}", InvalidUnicodeError, id="issue-679-unicode-last-surrogate"),
        pytest.param(r"\unicode{xFFFE}", InvalidUnicodeError, id="issue-679-unicode-fffe"),
        pytest.param(r"\unicode{xFFFF}", InvalidUnicodeError, id="issue-679-unicode-ffff"),
        pytest.param(r"\unicode{x110000}", InvalidUnicodeError, id="issue-679-unicode-above-unicode"),
        pytest.param(r"\unicode[.8,.2][Arial]{x263A}", InvalidUnicodeError, id="issue-679-unicode-optional-arguments"),
        pytest.param(r"\unicode{²}", InvalidUnicodeError, id="issue-680-superscript-two-is-not-decimal"),
        pytest.param(r"\def\A{\A} x^\A", RecursionError, id="issue-678-recursion-in-superscript"),
        pytest.param(r"\def\A{\A} \frac\A b", RecursionError, id="issue-678-recursion-in-frac"),
        pytest.param(r"\def\A{ab}\mathop\A\limits^2", LimitsMustFollowMathOperatorError, id="issue-678-mathop-limits"),
        pytest.param(r"\text{50%}", NoAvailableTokensError, id="issue-683-comment-to-the-end"),
        pytest.param(r"\text{a % b}", NoAvailableTokensError, id="issue-683-comment-after-text-to-the-end"),
        pytest.param(r"\newcommand{\f}[1]{\frac{#1}{y}}\f\mathrm{d}", NoAvailableTokensError, id="mathrm-ends-frac"),
        pytest.param(r"\def\f#1{\sqrt{#1}}\f\mathrm{d}", NoAvailableTokensError, id="mathrm-ends-sqrt"),
        pytest.param(r"\def\f#1{\hat{#1}}\f\mathrm{d}", NoAvailableTokensError, id="mathrm-ends-hat"),
        pytest.param(r"\mathbf{\boldsymbol}d", NoAvailableTokensError, id="boldsymbol-ends-mathbf"),
        pytest.param(r"{\mathrm\color{red}}x", NoAvailableTokensError, id="mathrm-takes-color-to-closing-brace"),
        pytest.param(
            r"\mathbf{\mathrm\color{red}}x", NoAvailableTokensError, id="mathrm-takes-color-to-closing-egroup"
        ),
        # A script lets its operand's own error through (#663), so this is not a missing subscript.
        pytest.param(r"\def\f#1{x_{#1}}\f\mathrm{d}", NoAvailableTokensError, id="mathrm-ends-subscript"),
        pytest.param(r"\mathrm{d}\limits_x", LimitsMustFollowMathOperatorError, id="mathrm-limits"),
        pytest.param(r"\mathrm{d}\nolimits_x", LimitsMustFollowMathOperatorError, id="mathrm-nolimits"),
        pytest.param(r"\mathrm{d}\limits^x_y", LimitsMustFollowMathOperatorError, id="mathrm-limits-subsup"),
        pytest.param(r"{\operatorname}x", NoAvailableTokensError, id="operatorname-takes-closing-brace"),
        pytest.param(r"\def\a{\hbox{$\a$}}\a", MaxMacroDepthExceededError, id="issue-663-macro-recursion-through-hbox"),
        pytest.param(
            r"\def\a{\hbox{$" + r"\left(" * 10 + r"\a" + r"\right)" * 10 + r"$}}\a",
            MaxMacroDepthExceededError,
            id="issue-663-macro-recursion-through-hbox-and-ten-left-right",
        ),
        pytest.param(_hbox_chain(20), MaxMacroExpansionsExceededError, id="issue-663-hbox-expansions-counted-together"),
        # A macro read whole is walked on its own, so a command at its end has nothing to read: pdflatex rejects the
        # first four. pdflatex accepts the next two and sets them as \frac{}xy and \mathbf{}xy; MathJax rejects them
        # ("Missing argument for \B").
        pytest.param(r"\def\A{\mbox}\frac\A{x}y", NoAvailableTokensError, id="issue-678-text-command-at-end-of-macro"),
        pytest.param(r"\def\A{\big}\frac\A(x", NoAvailableTokensError, id="issue-678-big-at-end-of-macro"),
        pytest.param(r"\def\A{\text}\hat\A{x}", NoAvailableTokensError, id="issue-678-text-at-end-of-macro"),
        pytest.param(r"\def\A{\hat}\frac\A ab", NoAvailableTokensError, id="issue-678-accent-at-end-of-macro"),
        pytest.param(
            r"\def\B#1{#1}\def\C{\B}\frac\C xy", NoAvailableTokensError, id="issue-678-macro-argument-at-end-of-macro"
        ),
        pytest.param(
            r"\newcommand{\B}[2]{#1#2}\newcommand{\C}{\B}\mathbf\C xy",
            NoAvailableTokensError,
            id="issue-678-macro-arguments-at-end-of-macro",
        ),
        pytest.param(r"\def\A{\text}x\not\A", NoAvailableTokensError, id="issue-678-not-text-macro"),
        pytest.param(r"\def\A{\left}\frac\A(x\right)y", NoAvailableTokensError, id="issue-678-left-at-end-of-macro"),
        pytest.param(r"\def\A{\left(x\right}\frac\A)y", NoAvailableTokensError, id="issue-678-right-at-end-of-macro"),
        pytest.param(
            r"\def\A{\textcolor}\frac\A{red}xy", NoAvailableTokensError, id="issue-678-textcolor-at-end-of-macro"
        ),
        pytest.param(r"\def\A{\color}\frac\A{red}y", NoAvailableTokensError, id="issue-678-color-at-end-of-macro"),
        pytest.param(r"\def\A{\class}\frac\A{c}xy", NoAvailableTokensError, id="issue-678-class-at-end-of-macro"),
        pytest.param(r"\def\A{\href}\frac\A{h}xy", NoAvailableTokensError, id="issue-678-href-at-end-of-macro"),
        pytest.param(
            r"\def\A{a\abovewithdelims}\frac\A()1pt b",
            NoAvailableTokensError,
            id="issue-678-abovewithdelims-at-end-of-macro",
        ),
        pytest.param(
            r"\def\A{a\atopwithdelims}\frac\A()b", NoAvailableTokensError, id="issue-678-atopwithdelims-at-end-of-macro"
        ),
        pytest.param(
            r"\def\A{\genfrac}\frac\A(){0pt}{1}ab",
            NoAvailableTokensError,
            id="issue-678-genfrac-delimiters-at-end-of-macro",
        ),
        pytest.param(r"\def\A{\def}\frac\A\x{y}z", NoAvailableTokensError, id="issue-678-def-at-end-of-macro"),
        pytest.param(r"\def\A{\newcommand}\frac\A{\x}{y}z", NoAvailableTokensError, id="issue-678-newcommand-name"),
        pytest.param(r"\def\A{\newcommand{\x}}\frac\A{y}z", NoAvailableTokensError, id="issue-678-newcommand-body"),
        pytest.param(
            r"\def\A{\newcommand{\x}[1]}\frac\A{y}z", NoAvailableTokensError, id="issue-678-newcommand-body-after-count"
        ),
        pytest.param(
            r"\def\A{\newcommand{\x}[1][a]}\frac\A{y}z",
            NoAvailableTokensError,
            id="issue-678-newcommand-body-after-default",
        ),
        pytest.param(
            r"\def\A{}\mathchoice\A{a}{b}{c}", NoAvailableTokensError, id="issue-678-mathchoice-three-choices"
        ),
        # an empty macro read in place at the end leaves nothing to read; pdflatex rejects each
        pytest.param(r"\def\A{}\sqrt\A", NoAvailableTokensError, id="issue-678-sqrt-empty-macro-at-end"),
        pytest.param(r"\def\A{}x\kern\A", NoAvailableTokensError, id="issue-678-kern-empty-macro-at-end"),
        pytest.param(r"\def\A{}a\above\A", NoAvailableTokensError, id="issue-678-above-empty-macro-at-end"),
        pytest.param(
            r"\def\A{\sideset{a}}\frac\A{b}{c}", NoAvailableTokensError, id="issue-678-sideset-at-end-of-macro"
        ),
        pytest.param(r"\def\A{\skew1}\frac\A{\hat a}{b}", NoAvailableTokensError, id="issue-678-skew-at-end-of-macro"),
        pytest.param(
            r"\def\A{\genfrac(){0pt}}\frac\A{1}{a}{b}", NoAvailableTokensError, id="issue-678-genfrac-at-end-of-macro"
        ),
        # pdflatex rejects these: "Missing number, treated as zero"
        pytest.param(r"\def\A{}\hspace\A{1em}", InvalidWidthError, id="issue-678-empty-macro-as-hspace"),
        pytest.param(r"\def\A{}\rule{1em}\A x", InvalidWidthError, id="issue-678-empty-macro-as-rule-height"),
        pytest.param(r"\def\A{}\genfrac()\A{1}ab", InvalidWidthError, id="issue-678-empty-macro-as-genfrac-thickness"),
        pytest.param(r"\def\A{}\genfrac(){\A}{1}ab", InvalidWidthError, id="empty-macro-as-braced-genfrac-thickness"),
        pytest.param(r"\def\p(#1){#1} \p x", UseDoesNotMatchDefinitionError, id="def-use-not-matching"),
        pytest.param(r"\def\p(#1){#1} \p", NoAvailableTokensError, id="def-use-ending-in-the-text"),
        pytest.param(r"\def\p(#1;#2){#1} \p(a,b)", NoAvailableTokensError, id="def-second-delimiter-never-found"),
        pytest.param(r"\def\first#1.{#1} \first ab", NoAvailableTokensError, id="def-delimiter-never-found"),
        pytest.param(r"{\def\first#1.{#1} \first a}.", ArgumentHasExtraCloseBraceError, id="def-argument-extra-brace"),
        pytest.param(r"\def\f#1{#1} \f", NoAvailableTokensError, id="def-argument-missing"),
        pytest.param(r"\def\f#1{#1} \f{a", NoAvailableTokensError, id="def-argument-group-unclosed"),
        pytest.param(r"\newcommand{\f}[1][x]{#1} \f[a", NoAvailableTokensError, id="optional-unclosed"),
        pytest.param(r"\newcommand{\f}[1][x{#1}", NoAvailableTokensError, id="default-unclosed"),
        pytest.param(r"\newcommand{\f}[1][x]{#1} \f[a}]", ArgumentHasExtraCloseBraceError, id="optional-extra-brace"),
    ],
)
def test_converter_raises(latex: str, exception: type[BaseException]) -> None:
    with pytest.raises(exception):
        convert(latex)


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        pytest.param("{", "}", id="group"),
        pytest.param(r"\sqrt{", "}", id="sqrt"),
        pytest.param(r"\left(", r"\right)", id="left-right"),
        pytest.param(r"\frac{", "}{1}", id="frac"),
        pytest.param("x^{", "}", id="superscript"),
        pytest.param(r"\begin{matrix}", r"\end{matrix}", id="matrix"),
    ],
)
@pytest.mark.parametrize("levels", [1, 10])
def test_macro_recursion_through_nested_levels(opening: str, closing: str, levels: int) -> None:
    with pytest.raises(MaxMacroDepthExceededError):
        convert(r"\def\a{" + opening * levels + r"\a" + closing * levels + r"}\a")


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\def\A{& a \over \A} \begin{matrix} \A \end{matrix}", id="through-a-denominator"),
        pytest.param(r"\def\A{& \color{red} \A} \begin{matrix} \A \end{matrix}", id="through-color"),
    ],
)
def test_macro_recursion_across_cells(latex: str) -> None:
    """What a cell boundary leaves of an expansion keeps its depth, so a macro that recurses across cells stops."""
    with pytest.raises(RecursionError, match=r"Maximum macro expansion depth \(100\) exceeded"):
        convert(latex)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\def\x{a} " + r"\x" * 100, "a" * 100, id="macro-used-100-times"),
        pytest.param(
            r"\def\y{b & d} \def\x{a} \begin{matrix} c \over \y & " + r"\x" * 100 + r" \end{matrix}",
            r"\begin{matrix} c \over b & d & " + "a" * 100 + r" \end{matrix}",
            id="macro-used-100-times-after-a-cell-boundary-in-an-expansion",
        ),
    ],
)
def test_macro_depth_limit(latex: str, expected: str) -> None:
    """The formula's own tokens after what a cell boundary left of an expansion are not counted in that expansion."""
    assert convert(latex) == convert(expected)


@pytest.mark.parametrize(
    ("latex", "exception", "message"),
    [
        pytest.param(
            r"\def\p(#1){#1} \p x",
            UseDoesNotMatchDefinitionError,
            r"Use of \p doesn't match its definition",
            id="use-not-matching",
        ),
        pytest.param(
            r"{\def\first#1.{#1} \first a}.",
            ArgumentHasExtraCloseBraceError,
            r"Argument of \first has an extra }",
            id="argument-extra-brace",
        ),
    ],
)
def test_macro_use_raises_what_tex_says(latex: str, exception: type[BaseException], message: str) -> None:
    with pytest.raises(exception) as raised:
        convert(latex)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("latex", "expected", "display"),
    [
        pytest.param(
            r"\DeclareMathOperator{\Res}{Res} \Res_{z=0}",
            r"\operatorname{Res}_{z=0}",
            "block",
            id="declare-math-operator",
        ),
        pytest.param(
            r"\newcommand{\R}{\mathbb{R}} \R",
            r"\mathbb{R}",
            "block",
            id="newcommand-no-args",
        ),
        pytest.param(
            r"\newcommand{\norm}[1]{\left\|#1\right\|} \norm{x}",
            r"\left\|x\right\|",
            "block",
            id="newcommand-with-args",
        ),
        # With no bracket after it, the command takes its default and {world} is set after it.
        pytest.param(
            r"\newcommand{\greeting}[1][Hello]{#1} \greeting{world}",
            r"Hello{world}",
            "inline",
            id="newcommand-optional-default",
        ),
        pytest.param(r"\newcommand{\f}[2][x]{#1+#2} \f{y}", r"x+y", "inline", id="optional-default"),
        pytest.param(r"\newcommand{\f}[2][x]{#1+#2} \f[z]{y}", r"z+y", "inline", id="optional-given"),
        pytest.param(r"\newcommand{\f}[1][x]{(#1)} \f", r"(x)", "inline", id="optional-at-the-end"),
        pytest.param(r"\newcommand{\f}[1][x]{(#1)} \f\alpha", r"(x)\alpha", "inline", id="optional-before-a-command"),
        pytest.param(r"\newcommand{\f}[2][x]{[#1|#2]} \f12", r"[x|1]2", "inline", id="optional-before-a-number"),
        # Looking for a bracket reads a number's first digit, which goes back to the number it came from.
        pytest.param(r"\newcommand{\f}[1][x]{(#1)} \f12", r"(x)12", "inline", id="optional-leaves-a-number-whole"),
        pytest.param(r"\newcommand{\f}[1][x]{(#1)} \f[{a]b}]", r"(a]b)", "inline", id="optional-bracket-in-braces"),
        pytest.param(r"\newcommand{\f}[1][x]{(#1)} \f[[a]]", r"([a)]", "inline", id="optional-ends-at-first-bracket"),
        pytest.param(r"\newcommand{\f}[1][{a]b}]{(#1)} \f", r"(a]b)", "inline", id="default-bracket-in-braces"),
        pytest.param(r"\newcommand{\f}[1][]{(#1)} \f", r"()", "inline", id="default-empty"),
        pytest.param(
            r"\newcommand{\myfrac}{\frac} \myfrac{a}{b}",
            r"\frac{a}{b}",
            "inline",
            id="newcommand-expands-to-command",
        ),
        pytest.param(
            r"\newcommand{\nothing}{} \nothing x",
            r"x",
            "inline",
            id="newcommand-empty-body",
        ),
        pytest.param(
            r"\def\R{\mathbb{R}} \R",
            r"\mathbb{R}",
            "block",
            id="def-command",
        ),
        pytest.param(
            r"\newenvironment{myenv}{\begin{bmatrix}}{\end{bmatrix}} \begin{myenv} 1 & 2 \\ 3 & 4 \end{myenv}",
            r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
            "block",
            id="newenvironment",
        ),
        pytest.param(
            r"\newenvironment{paren}[1]{\left( #1 +}{\right)} \begin{paren}{x} y \end{paren}",
            r"\left( x + y \right)",
            "block",
            id="newenvironment-with-args",
        ),
        pytest.param(r"\newcommand{\swap}[2]{#2#1}\swap{a}{b}", "ba", "inline", id="newcommand-two-args"),
        pytest.param(
            r"\newcommand\R{\mathbb{R}} \R",
            r"\mathbb{R}",
            "block",
            id="newcommand-bare-name",
        ),
        pytest.param(r"\def\A{ab}x^\A", "x^ab", "inline", id="issue-678-superscript"),
        pytest.param(r"\newcommand{\B}{ab}x_\B", "x_ab", "inline", id="issue-678-subscript"),
        pytest.param(r"\def\A{ab}\sqrt\A", r"\sqrt ab", "inline", id="issue-678-sqrt"),
        pytest.param(r"\def\A{ab}\sqrt[3]\A", r"\sqrt[3]{ab}", "inline", id="issue-678-root"),
        pytest.param(r"\def\B{\beta_1}x^\B y", r"x^\beta_1 y", "inline", id="issue-678-superscript-then-subscript"),
        pytest.param(r"\def\A{ab}\mathbf\A", r"\mathbf{ab}", "inline", id="issue-678-mathbf"),
        pytest.param(r"\def\A{abc}\frac\A d", r"\frac{abc}d", "inline", id="issue-678-frac-three-letters"),
        pytest.param(r"\def\A{ab}\frac\A c", r"\frac{ab}c", "inline", id="issue-678-frac"),
        pytest.param(r"\def\A{ab}\hat\A", r"\hat{ab}", "inline", id="issue-678-hat"),
        # pdflatex reads \widehat and \widetilde in place with amsmath alone, as here; with amssymb or amsfonts loaded
        # it takes the macro whole, \widehat{ab}.
        pytest.param(r"\def\A{ab}\widehat\A", r"\widehat ab", "inline", id="issue-678-widehat"),
        pytest.param(r"\def\A{ab}\widetilde\A", r"\widetilde ab", "inline", id="issue-678-widetilde"),
        pytest.param(r"\def\A{a}\frac\A c", r"\frac a c", "inline", id="issue-678-one-token"),
        pytest.param(r"\def\A{ab}\def\B{\A}x^\B", "x^ab", "inline", id="issue-678-macro-in-macro"),
        pytest.param(r"\def\A{ab}\def\B{\A}\frac\B c", r"\frac{ab}c", "inline", id="issue-678-frac-macro-in-macro"),
        pytest.param(r"\def\A{ab}\def\B{x^\A}\B", "x^ab", "inline", id="issue-678-in-expansion"),
        pytest.param(r"\def\A{ab}\frac\widehat c\A", r"\frac\widehat c{ab}", "inline", id="issue-678-after-widehat"),
        pytest.param(
            r"\newenvironment{e}{x^\A}{} \def\A{ab}\begin{e}c\end{e}",
            "{x^abc}",
            "inline",
            id="issue-678-in-environment",
        ),
        pytest.param(r"\def\A{ab}{x^\A}", "{x^ab}", "inline", id="issue-678-in-braces"),
        pytest.param(r"\def\A{ab}x'^\A", "x'^{ab}", "inline", id="issue-678-prime-superscript"),
        pytest.param(r"\def\A{ab}x_1'^\A", "x_1'^{ab}", "inline", id="issue-678-subscript-prime-superscript"),
        pytest.param(r"\def\A{ab}x'_\A", "x'_ab", "inline", id="issue-678-prime-subscript"),
        pytest.param(r"\def\A{ab}{\prime}^\A", r"{\prime}^ab", "inline", id="issue-678-braced-prime-superscript"),
        pytest.param(r"\def\A{ab}x\mathbin\A y", r"x\mathbin ab y", "inline", id="issue-678-mathbin"),
        pytest.param(r"\def\A{ab}x\mathclose\A y", r"x\mathclose ab y", "inline", id="issue-678-mathclose"),
        pytest.param(r"\def\A{ab}x\mathinner\A y", r"x\mathinner ab y", "inline", id="issue-678-mathinner"),
        pytest.param(r"\def\A{ab}x\mathop\A y", r"x\mathop ab y", "inline", id="issue-678-mathop"),
        pytest.param(r"\def\A{ab}x\mathopen\A y", r"x\mathopen ab y", "inline", id="issue-678-mathopen"),
        pytest.param(r"\def\A{ab}x\mathord\A y", r"x\mathord ab y", "inline", id="issue-678-mathord"),
        pytest.param(r"\def\A{ab}x\mathpunct\A y", r"x\mathpunct ab y", "inline", id="issue-678-mathpunct"),
        pytest.param(r"\def\A{ab}x\mathrel\A y", r"x\mathrel ab y", "inline", id="issue-678-mathrel"),
        pytest.param(r"\def\A{}\frac\A bc", r"\frac{}bc", "inline", id="issue-678-empty-frac"),
        pytest.param(r"\def\A{}\frac b\A c", r"\frac b{}c", "inline", id="issue-678-empty-frac-denominator"),
        pytest.param(r"\def\A{}\mathbf\A x", r"\mathbf{}x", "inline", id="issue-678-empty-mathbf"),
        pytest.param(r"\def\A{}x^\A y", "x^y", "inline", id="issue-678-empty-superscript"),
        pytest.param(r"\def\A{}x\A", "x", "inline", id="issue-678-empty-at-end"),
        pytest.param(r"\def\A{\in b}x\not\A", r"x\not\in b", "inline", id="issue-678-not-in"),
        pytest.param(r"\def\A{=b}x\not\A", r"x\not=b", "inline", id="issue-678-not-equals"),
        # TeX's primitives expand a macro and read on: \kern, \hskip, \mkern, \mskip, \above, \raise, \lower and
        # \mathchoice
        pytest.param(r"\def\A{}x\hskip\A 1em y", r"x\hskip1em y", "inline", id="issue-678-empty-macro-before-hskip"),
        pytest.param(r"\def\A{}x\kern\A 1em y", r"x\kern1em y", "inline", id="issue-678-empty-macro-before-kern"),
        pytest.param(r"\def\A{}x\mkern\A 3mu y", r"x\mkern3mu y", "inline", id="issue-678-empty-macro-before-mkern"),
        pytest.param(r"\def\A{}x\mskip\A 3mu y", r"x\mskip3mu y", "inline", id="issue-678-empty-macro-before-mskip"),
        pytest.param(r"\def\A{}a\above\A 1pt b", r"a\above1pt b", "inline", id="issue-678-empty-macro-before-above"),
        pytest.param(
            r"\def\A{}a\abovewithdelims()\A 1pt b",
            r"a\abovewithdelims()1pt b",
            "inline",
            id="issue-678-empty-macro-before-abovewithdelims",
        ),
        pytest.param(
            r"\def\A{}\raise\A 1pt\hbox{x}", r"\raise1pt\hbox{x}", "inline", id="issue-678-empty-macro-before-raise"
        ),
        pytest.param(
            r"\def\A{}\lower\A 1pt\hbox{x}", r"\lower1pt\hbox{x}", "inline", id="issue-678-empty-macro-before-lower"
        ),
        pytest.param(r"\def\A{1em x}\kern\A y", r"\kern1em xy", "inline", id="issue-678-kern-keeps-rest"),
        pytest.param(r"\def\A{1em x}\hskip\A y", r"\hskip1em xy", "inline", id="issue-678-hskip-keeps-rest"),
        pytest.param(r"\def\A{3mu x}\mkern\A y", r"\mkern3mu xy", "inline", id="issue-678-mkern-keeps-rest"),
        pytest.param(r"\def\A{3mu x}\mskip\A y", r"\mskip3mu xy", "inline", id="issue-678-mskip-keeps-rest"),
        pytest.param(r"\def\A{1pt x}a\above\A b", r"a\above1pt xb", "inline", id="issue-678-above-keeps-rest"),
        pytest.param(
            r"\def\A{1pt x}a\abovewithdelims()\A b",
            r"a\abovewithdelims()1pt xb",
            "inline",
            id="issue-678-abovewithdelims-keeps-rest",
        ),
        pytest.param(
            r"\def\A{}\mathchoice\A{a}{b}{c}{d}", r"\mathchoice{a}{b}{c}{d}", "inline", id="issue-678-empty-mathchoice"
        ),
        pytest.param(
            r"\def\A{}\mathchoice\A{a}{b}{c}{d}",
            r"\mathchoice{a}{b}{c}{d}",
            "block",
            id="issue-678-empty-mathchoice-block",
        ),
        pytest.param(
            r"\def\A{{a}{b}}\mathchoice\A{c}{d}",
            r"\mathchoice{a}{b}{c}{d}",
            "inline",
            id="issue-678-mathchoice-two-choices",
        ),
        pytest.param(r"\def\A{ab}\underbar\A c", r"\underbar{ab}c", "inline", id="issue-678-underbar"),
        pytest.param(r"\def\A{}x\not\A", r"x\not", "inline", id="issue-678-not-empty-macro-at-end"),
        pytest.param(r"\def\A{\hbox{x}y}\raise1pt\A", r"\raise1pt\hbox{x}y", "inline", id="issue-678-raise-box-macro"),
        # pdflatex sets an empty macro as \genfrac's style as it sets {}, the current style (#664)
        pytest.param(
            r"\def\A{}\genfrac(){0pt}\A ab",
            r"\genfrac(){0pt}{}ab",
            "inline",
            id="issue-678-empty-macro-as-genfrac-style",
        ),
        pytest.param(r"\def\T{2pt}\genfrac()\T{1}ab", r"\genfrac(){2pt}{1}ab", "inline", id="genfrac-thickness-macro"),
        pytest.param(r"\def\T{2pt}\genfrac(){\T}{1}ab", r"\genfrac(){2pt}{1}ab", "inline", id="genfrac-braced-macro"),
        pytest.param(r"\def\nn{\not\in}x^\nn", r"x^\not\in", "inline", id="issue-682-not-macro-as-superscript"),
        pytest.param(r"\def\nn{\not\in}x_\nn", r"x_\not\in", "inline", id="issue-682-not-macro-as-subscript"),
        pytest.param(r"\def\nn{\not\in}\sqrt\nn", r"\sqrt\not\in", "inline", id="issue-682-not-macro-as-radicand"),
        pytest.param(
            r"\newcommand{\n}[1]{\not#1}x^\n=", r"x^\not=", "inline", id="issue-682-not-macro-with-a-parameter"
        ),
        pytest.param(r"\def\nn{\not\in}{x^\nn}", r"{x^\not\in}", "inline", id="issue-682-not-macro-in-a-group"),
        pytest.param(r"\def\ab{ab}x^\ab", r"x^ab", "inline", id="macro-as-superscript"),
        pytest.param(r"\def\abc{abc}x^\abc_2", r"x^abc_2", "inline", id="macro-as-superscript-of-three-letters"),
        pytest.param(
            r"\newenvironment{e}{}{}\def\ab{ab}\begin{e}x^\ab\end{e}",
            r"{x^ab}",
            "inline",
            id="macro-as-superscript-in-an-environment",
        ),
        pytest.param(
            r"\def\x{b \\ d} a \over \x",
            r"a \over {b \\ d}",
            "inline",
            id="macro-holding-a-line-break-in-a-denominator",
        ),
        pytest.param(
            r"\def\x{b \\ d} \color{red} \x c",
            r"\color{red} b \\ d c",
            "inline",
            id="macro-holding-a-line-break-after-color",
        ),
        pytest.param(
            r"\newcommand{\x}{b \\ d} \frac{\color{red} \x}{e}",
            r"\frac{\color{red} b \\ d}{e}",
            "inline",
            id="macro-holding-a-line-break-after-color-in-an-argument",
        ),
        pytest.param(
            r"\def\x{b & d} \begin{matrix} a \over \x & c \end{matrix}",
            r"\begin{matrix} a \over b & d & c \end{matrix}",
            "inline",
            id="macro-holding-a-cell-boundary-in-a-denominator",
        ),
        pytest.param(
            r"\def\x{b \\ d} \begin{matrix} \color{red} \x & c \end{matrix}",
            r"\begin{matrix} \color{red} b \\ d & c \end{matrix}",
            "inline",
            id="macro-holding-a-row-boundary-after-color",
        ),
        pytest.param(
            r"\def\y{b & d f} \def\x{\y \\ e} \begin{matrix} a \over \x & c \end{matrix}",
            r"\begin{matrix} a \over b & d f \\ e & c \end{matrix}",
            "inline",
            id="macro-in-a-macro-holding-cell-boundaries",
        ),
        pytest.param(
            r"\def\f#1#2{#1 & #2} \begin{matrix} \color{red} a \over \f{b}{d} & c \end{matrix}",
            r"\begin{matrix} \color{red} a \over b & d & c \end{matrix}",
            "inline",
            id="macro-with-arguments-holding-a-cell-boundary",
        ),
        pytest.param(
            r"\def\pair(#1;#2){(#1;#2)} \pair(a;b)",
            r"(a;b)",
            "inline",
            id="def-delimited-parameters",
        ),
        pytest.param(
            r"\def\first#1.{[#1]} \first ab.c",
            r"[ab]c",
            "inline",
            id="def-delimited-shortest",
        ),
        pytest.param(
            r"\def\upto#1;{[#1]} \upto{a;b};",
            r"[a;b]",
            "inline",
            id="def-delimited-single-group-loses-braces",
        ),
        pytest.param(
            r"\def\upto#1;{[#1]} \upto{a}b;",
            r"[{a}b]",
            "inline",
            id="def-delimited-group-and-more-keeps-braces",
        ),
        pytest.param(
            r"\def\upto#1;{[#1]} \upto{a}{b};",
            r"[{a}{b}]",
            "inline",
            id="def-delimited-two-groups-keep-braces",
        ),
        pytest.param(
            r"\def\first#1.{[#1]} \first{a.b}c.",
            r"[{a.b}c]",
            "inline",
            id="def-delimiter-inside-braces-is-not-one",
        ),
        pytest.param(
            r"\def\e#1.{[#1]} \e.x",
            r"[]x",
            "inline",
            id="def-delimited-empty-argument",
        ),
        pytest.param(
            r"\def\tilstop#1\stop{(#1)} \tilstop ab\stop c",
            r"(ab)c",
            "inline",
            id="def-delimited-by-command",
        ),
        pytest.param(
            r"\def\d#1:={[#1]} \d a:b:=",
            r"[a:b]",
            "inline",
            id="def-delimited-by-two-tokens",
        ),
        pytest.param(
            r"\def\d#1:={[#1]} \d a::=",
            r"[a:]",
            "inline",
            id="def-delimited-by-two-tokens-after-a-false-start",
        ),
        pytest.param(
            r"\def\mix#1#2.{#2#1} \mix ab c.",
            r"bca",
            "inline",
            id="def-undelimited-then-delimited",
        ),
        pytest.param(
            r"\def\mix#1.#2{#2#1} \mix ab.cd",
            r"cabd",
            "inline",
            id="def-delimited-then-undelimited",
        ),
        pytest.param(
            r"\def\twice#1.{#1#1} \twice x.",
            r"xx",
            "inline",
            id="def-delimited-parameter-used-twice",
        ),
        pytest.param(
            r"\def\first#1.{[#1]} \first 12.5.",
            r"[12]5.",
            "inline",
            id="def-delimiter-inside-a-number",
        ),
        pytest.param(
            r"\def\first#1.{[#1]} \first 1.5",
            r"[1]5",
            "inline",
            id="def-delimiter-is-a-number-s-point",
        ),
        pytest.param(
            r"\def\u#1p{[#1]} \u 3pt",
            r"[3]t",
            "inline",
            id="def-delimiter-inside-a-dimension",
        ),
        pytest.param(
            r"\def\at@#1{[#1]} \at@x",
            r"[x]",
            "inline",
            id="def-text-before-the-first-parameter",
        ),
        pytest.param(
            r"\def\at@#1{[#1]} \at@{xy}",
            r"[xy]",
            "inline",
            id="def-text-before-an-undelimited-group",
        ),
        pytest.param(
            r"\def\f#1{[#1]} \f 12",
            r"[1]2",
            "inline",
            id="def-argument-is-one-digit",
        ),
        pytest.param(
            r"\newcommand{\f}[1]{[#1]} \f 12",
            r"[1]2",
            "inline",
            id="newcommand-argument-is-one-digit",
        ),
        pytest.param(
            r"\newcommand{\f}[2]{[#1|#2]} \f 123",
            r"[1|2]3",
            "inline",
            id="newcommand-two-arguments-from-one-number",
        ),
        pytest.param(
            r"\gdef\R{\mathbb{R}} \R",
            r"\mathbb{R}",
            "inline",
            id="gdef-command",
        ),
        pytest.param(
            r"\gdef\pair(#1;#2){(#1;#2)} \pair(a;b)",
            r"(a;b)",
            "inline",
            id="gdef-delimited-parameters",
        ),
        pytest.param(
            r"\def\a#1#{[#1]} \a xy{z}",
            r"[xy]{z}",
            "inline",
            id="def-last-parameter-delimited-by-a-brace",
        ),
        pytest.param(
            r"\def\f#12{[#1]} \f a2",
            r"[a]",
            "inline",
            id="def-parameter-followed-by-a-digit",
        ),
        pytest.param(
            r"\def\at@{x} \at@",
            r"x",
            "inline",
            id="def-text-and-no-parameter",
        ),
        pytest.param(
            r"\def\v1#1{[#1]} \v12",
            r"[2]",
            "inline",
            id="def-text-before-a-parameter-inside-a-number",
        ),
        pytest.param(
            r"\def\f#1{[#1]} \f{{a}b}",
            r"[{a}b]",
            "inline",
            id="def-argument-group-holding-a-group",
        ),
        pytest.param(
            r"\def\f#1{[#1]} \f\alpha",
            r"[\alpha]",
            "inline",
            id="def-argument-is-a-command",
        ),
        pytest.param(
            r"\def\f#1{[#1]} \f .5",
            r"[.]5",
            "inline",
            id="def-argument-from-a-decimal",
        ),
        pytest.param(
            r"\def\first#1.{[#1]} \first 1.25",
            r"[1]25",
            "inline",
            id="def-rest-of-a-number-is-one-number",
        ),
        pytest.param(
            r"\def\u#1p{[#1]} \u -3pt",
            r"[-3]t",
            "inline",
            id="def-delimiter-inside-a-negative-dimension",
        ),
        pytest.param(
            r"\def\vec#1{\overline{#1}} \vec x",
            r"\overline{x}",
            "inline",
            id="def-overrides-an-accent",
        ),
        pytest.param(
            r"\def\frac#1#2{#1/#2} \frac ab",
            r"a/b",
            "inline",
            id="def-overrides-frac",
        ),
        pytest.param(
            r"\def\left{L} \left",
            r"L",
            "inline",
            id="def-overrides-left",
        ),
        pytest.param(
            r"\def\mathbf#1{B} \mathbf x",
            r"B",
            "inline",
            id="def-overrides-a-font",
        ),
        pytest.param(
            r"\def\text#1{T} \text{ab}",
            r"T",
            "inline",
            id="def-overrides-text",
        ),
        pytest.param(
            r"\newcommand{\sqrt}[1]{r#1} \sqrt x",
            r"rx",
            "inline",
            id="newcommand-overrides-sqrt",
        ),
        pytest.param(
            r"\renewcommand{\vec}[1]{\overline{#1}} \vec x",
            r"\overline{x}",
            "inline",
            id="renewcommand",
        ),
        pytest.param(
            r"\renewcommand\vec[1]{\overline{#1}} \vec x",
            r"\overline{x}",
            "inline",
            id="renewcommand-bare-name",
        ),
        pytest.param(
            r"\newcommand*{\R}{\mathbb{R}} \R",
            r"\mathbb{R}",
            "inline",
            id="newcommand-star",
        ),
        pytest.param(
            r"\renewcommand*{\vec}[1]{\overline{#1}} \vec x",
            r"\overline{x}",
            "inline",
            id="renewcommand-star",
        ),
        pytest.param(
            r"\def\beginning{B} \beginning",
            r"B",
            "inline",
            id="def-named-like-begin",
        ),
        pytest.param(r"\relax x", r"x", "inline", id="relax"),
        pytest.param(r"a\relax\relax b", r"ab", "inline", id="relax-twice"),
        pytest.param(r"\protect\alpha", r"\alpha", "inline", id="protect"),
        pytest.param(r"\ensuremath{\alpha}", r"\alpha", "inline", id="ensuremath"),
        # The argument is set as it stands, without the braces that held it.
        pytest.param(r"\ensuremath{a+b}^2", r"a+b^2", "inline", id="ensuremath-argument-unbraced"),
        pytest.param(r"\ensuremath x^2", r"x^2", "inline", id="ensuremath-one-token"),
        pytest.param(
            r"\newcommand{\R}{\ensuremath{\mathbb{R}}} \R", r"\mathbb{R}", "inline", id="ensuremath-in-a-macro"
        ),
        pytest.param(r"\def\fix{\protect\vec} \fix x", r"\vec x", "inline", id="protect-in-a-macro"),
        pytest.param(r"\def\relax{r} \relax", r"r", "inline", id="relax-redefined"),
    ],
)
def test_macro(latex: str, expected: str, display: str) -> None:
    assert convert(latex, display=display) == convert(expected, display=display)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"a \\ b \over c", r"{a \\ b} \over c", id="over-after-a-line-break"),
        pytest.param(r"a \\ \over b", r"{a \\} \over b", id="over-right-after-a-line-break"),
        pytest.param(r"a \over b \\ c", r"a \over {b \\ c}", id="over-before-a-line-break"),
        pytest.param(
            r"\begin{matrix} a & \over b \end{matrix}",
            r"\begin{matrix} a & {} \over b \end{matrix}",
            id="over-at-the-start-of-a-cell",
        ),
        pytest.param(
            r"\begin{matrix} a & b \over & d \end{matrix}",
            r"\begin{matrix} a & b \over {} & d \end{matrix}",
            id="over-at-the-end-of-a-cell",
        ),
        pytest.param(
            r"\begin{matrix} \over b \end{matrix}",
            r"\begin{matrix} {} \over b \end{matrix}",
            id="over-first-in-a-table",
        ),
        pytest.param(
            r"\begin{matrix} a \\ b \choose \end{matrix}",
            r"\begin{matrix} a \\ b \choose {} \end{matrix}",
            id="choose-last-in-a-table",
        ),
    ],
)
def test_same_box_in_pdflatex(latex: str, expected: str) -> None:
    """pdflatex sets each pair in the same box, so each pair converts the same."""
    assert convert(latex) == convert(expected)


def _macro_chain(count: int) -> str:
    # \Ma expands to \Mb, and so on: count macros, the last one expanding to x.
    names = [rf"\M{''.join(chr(ord('a') + int(d)) for d in f'{i:03d}')}" for i in range(count)]
    return "".join(rf"\def{name}{{{following}}}" for name, following in zip(names, [*names[1:], "x"]))


@pytest.mark.parametrize(
    ("count", "raises"),
    [pytest.param(100, False, id="max-depth"), pytest.param(101, True, id="above-max-depth")],
)
def test_macro_depth_in_frac_argument(count: int, raises: bool) -> None:
    latex = _macro_chain(count) + r"\frac\Maaa b"
    if raises:
        with pytest.raises(RecursionError):
            convert(latex)
    else:
        assert convert(latex) == convert(r"\frac x b")


@pytest.mark.parametrize(
    "latex",
    [
        pytest.param(r"\def\A{a\mathrel\A}\A", id="mathrel"),
        pytest.param(r"\def\B{1\sqrt\B}\B", id="sqrt"),
        pytest.param(r"\def\A{a\not\A}\A", id="not"),
        pytest.param(r"\def\A{a\not\A}\A x", id="not-then-more"),
        pytest.param(r"\def\A{a\widehat\A}\A", id="widehat"),
        pytest.param(r"\def\A{a\kern\A}\A", id="kern"),
        pytest.param(r"\def\A{a\mathchoice\A}\A", id="mathchoice"),
        pytest.param(r"\def\A{a\frac\A\A}\A", id="frac"),
        pytest.param(r"\def\A{a\hat\A}x^\A", id="hat-in-a-superscript"),
    ],
)
def test_macro_recursion_through_an_argument_read_in_place(latex: str) -> None:
    # The rest of each expansion is read after the argument, by the walk the macro is in: its tokens keep the depth
    # of the expansion that made them. pdflatex stops with "TeX capacity exceeded".
    with pytest.raises(RecursionError, match=r"^Maximum macro expansion depth \(100\) exceeded$"):
        convert(latex)


def test_macro_recursion_through_a_braced_superscript() -> None:
    # Each expansion opens two levels, the superscript and its group, so #663's limit of 200 levels open at once in a
    # formula with macros is reached before the depth limit.
    with pytest.raises(
        MaxMacroDepthExceededError, match=r"^Maximum nesting depth \(200\) exceeded in a formula with macros$"
    ):
        convert(r"\def\A{a^{\A}}\A")


def test_macro_used_more_times_than_the_depth_limit() -> None:
    assert convert(r"\def\a{x}" + r"\a" * 101) == convert("x" * 101)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("@@", id="in-place"),
        pytest.param("{@}{@}", id="in-groups"),
        pytest.param(r"\frac@@", id="as-arguments"),
    ],
)
def test_macro_doubling(body: str) -> None:
    # \b uses \a twice, \c uses \b twice, and so on: \k expands 2047 times
    names = [rf"\{letter}" for letter in "abcdefghijk"]
    definitions = "".join(rf"\def{name}{{{body.replace('@', inner)}}}" for inner, name in zip(names, names[1:]))
    with pytest.raises(RecursionError, match=r"^Maximum number of macro expansions \(1000\) exceeded$"):
        convert(r"\def\a{x}" + definitions + names[-1])


def test_macro_expansion_limit() -> None:
    assert convert(r"\def\a{x}" + r"\a" * 1000) == convert("x" * 1000)
    with pytest.raises(RecursionError, match=r"^Maximum number of macro expansions \(1000\) exceeded$"):
        convert(r"\def\a{x}" + r"\a" * 1001)


def test_macro_limits_hold_per_formula() -> None:
    converter = Converter()
    latex = r"\def\a{x}" + r"\a" * 600
    assert converter.convert(latex) == converter.convert(latex) == convert("x" * 600)


def test_sibling_groups_after_a_macro() -> None:
    # nesting counts the levels open at once, not every group
    assert convert(r"\def\a{x}\a" + "{x}" * 300) == convert("x" + "{x}" * 300)


@pytest.mark.parametrize(
    ("begin", "end"),
    [
        pytest.param(r"\begin{matrix}", r"\end{matrix}", id="matrix"),
        pytest.param(r"\begin{pmatrix}", r"\end{pmatrix}", id="pmatrix"),
        pytest.param(r"\begin{bmatrix}", r"\end{bmatrix}", id="bmatrix"),
        pytest.param(r"\begin{cases}", r"\end{cases}", id="cases"),
        pytest.param(r"\begin{array}{cc}", r"\end{array}", id="array"),
        pytest.param(r"\begin{matrix*}[r]", r"\end{matrix*}", id="matrix-star"),
        pytest.param(r"\begin{smallmatrix}", r"\end{smallmatrix}", id="smallmatrix"),
    ],
)
@pytest.mark.parametrize(
    ("empty", "filled"),
    [
        pytest.param(r"a &", r"a & {}", id="one-row"),
        pytest.param(r"a & b \\ c &", r"a & b \\ c & {}", id="last-of-two-rows"),
        pytest.param(r"a & &", r"a & {} & {}", id="two-empty-cells"),
        pytest.param(r"a & b \\ &", r"a & b \\ {} & {}", id="row-of-empty-cells"),
    ],
)
def test_empty_cell_is_a_cell(begin: str, end: str, empty: str, filled: str) -> None:
    # pdflatex sets a trailing empty cell as it sets an explicit {} cell
    assert convert(begin + empty + end) == convert(begin + filled + end).replace("><mrow /></mtd>", " />")


def test_align_vs_align_star() -> None:
    numbered = convert(r"\begin{align} x &= 1 \end{align}", display="block")
    unnumbered = convert(r"\begin{align*} x &= 1 \end{align*}", display="block")
    assert "(1)" in numbered
    assert "(1)" not in unnumbered


def test_equation_counter_persists() -> None:
    c = Converter(display="block")
    r1 = c.convert(r"\begin{align} a &= 1 \end{align}")
    r2 = c.convert(r"\begin{align} b &= 2 \end{align}")
    assert "(1)" in r1
    assert "(2)" in r2


def test_reusable_macro() -> None:
    c = Converter(display="block")
    c.convert(r"\newcommand{\R}{\mathbb{R}}")
    assert c.convert(r"\R") == convert(r"\mathbb{R}", display="block")


def test_convert_to_element(snapshot: str) -> None:
    from xml.etree.ElementTree import tostring

    element = convert_to_element("1")
    assert tostring(element, encoding="unicode") == snapshot


def test_convert_to_element_with_parent(snapshot: str) -> None:
    from xml.etree.ElementTree import Element, tostring

    parent = Element("div")
    convert_to_element("1", parent=parent)
    assert tostring(parent, encoding="unicode") == snapshot


@pytest.mark.parametrize(
    "argument",
    [
        pytest.param("{a {", id="open-group"),
        pytest.param(r"{a \}", id="escaped-closing-brace"),
        pytest.param("{a", id="flat"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        r"\clap",
        r"\class",
        r"\color",
        r"\emph",
        r"\fbox",
        r"\hbox",
        r"\href",
        r"\llap",
        r"\mbox",
        r"\rlap",
        r"\style",
        r"\tag",
        r"\tag*",
        r"\text",
        r"\textbf",
        r"\textcolor",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
        r"\underbar",
    ],
)
def test_unclosed_text_argument_raises(command: str, argument: str) -> None:
    with pytest.raises(NoAvailableTokensError) as error:
        convert(command + argument)
    assert type(error.value) is NoAvailableTokensError


def test_a_formula_that_defines_a_kernel_macro_leaves_it_to_the_next_formula() -> None:
    assert convert(r"\def\relax{r}\relax") == convert("r")
    assert convert(r"\relax x") == convert("x")


def test_reset_restores_the_kernel_macros() -> None:
    converter = Converter()
    converter.convert(r"\def\relax{r}")
    assert converter.convert(r"\relax x") == convert("rx")
    converter.reset()
    assert converter.convert(r"\relax x") == convert("x")
