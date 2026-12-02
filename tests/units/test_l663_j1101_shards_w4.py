from typing import Any, Union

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
    MissingEndError,
    MissingSuperScriptOrSubscriptError,
    NoAvailableTokensError,
    NumeratorNotFoundError,
)
from latex2mathml.walker import walk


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
        pytest.param(r"\skew{}\hat b", InvalidWidthError, id="invalid-width"),
        pytest.param(r"\skew{X}\hat b", InvalidWidthError, id="invalid-width-not-number"),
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
        pytest.param(r"\not\def\a{}", NoAvailableTokensError, id="issue-663-not-argument-is-a-definition"),
        pytest.param(r"\not\frac", NoAvailableTokensError, id="not-operand-without-arguments"),
        pytest.param(r"\not\text", NoAvailableTokensError, id="not-operand-without-text"),
        pytest.param(r"x^\frac", NoAvailableTokensError, id="superscript-without-arguments"),
        pytest.param(r"x_\text", NoAvailableTokensError, id="subscript-without-text"),
        pytest.param(r"\def\A{{\A}}\A", MaxMacroDepthExceededError, id="macro-recursion-through-a-group"),
        pytest.param(r"\def\A{\frac\A1}\A", MaxMacroDepthExceededError, id="macro-recursion-through-an-argument"),
        pytest.param(r"\def\A{\left(\A\right)}\A", MaxMacroDepthExceededError, id="macro-recursion-through-left-right"),
        pytest.param(r"\newcommand{\A}{\sqrt\A}\A", MaxMacroDepthExceededError, id="macro-recursion-through-sqrt"),
        pytest.param(
            r"\def\A{\begin{matrix}\A\end{matrix}}\A",
            MaxMacroDepthExceededError,
            id="macro-recursion-through-an-environment",
        ),
        pytest.param(
            r"\newenvironment{r}{\begin{r}}{\end{r}}\begin{r}x\end{r}",
            MaxMacroDepthExceededError,
            id="environment-recursion",
        ),
    ],
)
def test_error(latex: str, exception: Union[tuple[Any, ...], Any]) -> None:
    with pytest.raises(exception) as error:
        walk(latex)
    assert type(error.value) is exception
