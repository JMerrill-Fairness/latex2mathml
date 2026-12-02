import copy
import sys
from typing import Any
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from latex2mathml import commands
from latex2mathml.converter import OPERATORS, Converter, convert, main
from latex2mathml.tokenizer import _closing_brace, tokenize
from latex2mathml.walker import Node, walk

MATH_OPEN = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'

NULLV: dict[str, str | None] = {"mi": None, "mn": None, "mo": None, "mtext": None}
BOLD: dict[str, str | None] = {"mi": "bold", "mn": "bold", "mo": "bold", "mtext": "bold"}


def test_tokenize_yields_every_capture_of_a_multi_group_match() -> None:
    # CTRL-LOOP at tokenizer.py:61: a match with three captures yields all three, the middle one included.
    assert list(tokenize(r"\frac12")) == [r"\frac", "1", "2"]
    assert list(tokenize(r"x\frac12y")) == ["x", r"\frac", "1", "2", "y"]


@pytest.mark.parametrize(
    "latex, expected",
    [
        pytest.param(" ", [], id="space-only"),
        pytest.param(" a ", ["a"], id="leading-and-trailing-space"),
        pytest.param("a\n", ["a"], id="trailing-newline"),
        pytest.param("a\r\nb", ["a", "b"], id="crlf"),
        pytest.param("\0", ["\0"], id="nul-is-a-token"),
        pytest.param("é", ["é"], id="composed-accent"),
        pytest.param("é", ["e", "́"], id="decomposed-accent"),
    ],
)
def test_tokenize_string_edge_cases(latex: str, expected: list[str]) -> None:
    # SHAPE-STR on tokenize: whitespace, control and non-ASCII text, asserted exactly.
    assert list(tokenize(latex)) == expected


@pytest.mark.parametrize(
    "latex, omitted, explicit_false",
    [
        pytest.param("a%x\nb", ["a", "b"], ["a", "%x", "b"], id="comment-between-tokens"),
        pytest.param("%x", [], ["%x"], id="comment-alone"),
    ],
)
def test_tokenize_skip_comments_omitted_means_true(latex: str, omitted: list[str], explicit_false: list[str]) -> None:
    # SHAPE-DEFAULT on tokenize: the omitted argument is True, and the explicit False keeps the comment.
    assert list(tokenize(latex)) == omitted
    assert list(tokenize(latex, skip_comments=False)) == explicit_false


@pytest.mark.parametrize(
    "flag, expected",
    [
        pytest.param(1, ["a", "b"], id="one-is-true"),
        pytest.param(0, ["a", "%x", "b"], id="zero-is-false"),
    ],
)
def test_tokenize_bool_flag_takes_ints(flag: Any, expected: list[str]) -> None:
    # PY-INT-4 on skip_comments: bool, the ints 1 and 0 behave as True and False.
    assert list(tokenize("a%x\nb", skip_comments=flag)) == expected


@pytest.mark.parametrize(
    "latex, expected",
    [
        pytest.param(r"\alpha", [r"\alpha"], id="plain-command-not-a-font-command"),
        pytest.param(r"\mathbb{R}", ["&#x0211D;"], id="math-font-command-becomes-symbol"),
    ],
)
def test_tokenize_math_branch_only_for_font_commands(latex: str, expected: list[str]) -> None:
    # CTRL-MCDC on tokenizer.py:55: a plain command never takes the symbol branch, a math font does.
    assert list(tokenize(latex)) == expected


def test_closing_brace_calls_do_not_share_state() -> None:
    # SHAPE-STATE-1 on _closing_brace: same call twice, then a different string.
    assert _closing_brace("x}", 0) == 1
    assert _closing_brace("x}", 0) == 1
    assert _closing_brace("abc", 0) == 3
    assert _closing_brace("}", 0) == 0


@pytest.mark.parametrize(
    "latex, start, expected",
    [
        pytest.param("", 0, 0, id="empty-string-unclosed"),
        pytest.param("}", 0, 0, id="brace-first"),
        pytest.param(" } ", 0, 1, id="space-before-brace"),
        pytest.param("\0}", 0, 1, id="nul-before-brace"),
        pytest.param("a\\}b}", 0, 4, id="escaped-brace-does-not-close"),
        pytest.param("é}", 0, 1, id="non-ascii-before-brace"),
    ],
)
def test_closing_brace_string_edge_cases(latex: str, start: int, expected: int) -> None:
    # SHAPE-STR on _closing_brace: the index of the closing brace, asserted exactly.
    assert _closing_brace(latex, start) == expected


@pytest.mark.parametrize(
    "latex, start, expected",
    [
        pytest.param("{x}", 1, 2, id="start-after-open-brace"),
        pytest.param("}", 1, 1, id="start-at-end"),
        pytest.param("a}", 10, 2, id="start-past-end-returns-length"),
    ],
)
def test_closing_brace_start_positions(latex: str, start: int, expected: int) -> None:
    # SHAPE-NUM-1 on _closing_brace start: the start at zero, at the end and past the end.
    assert _closing_brace(latex, start) == expected


@pytest.mark.parametrize(
    "latex, start, expected",
    [
        pytest.param("{x{y}z}", 1, 6, id="nested-group-closes-at-outer"),
        pytest.param("x{y", 1, 3, id="never-closed-returns-length"),
    ],
)
def test_closing_brace_loop_counts_every_brace(latex: str, start: int, expected: int) -> None:
    # CTRL-LOOP on tokenizer.py:79: the inner brace is seen before the outer one closes the group.
    assert _closing_brace(latex, start) == expected


def test_convert_command_repeat_calls_do_not_bleed() -> None:
    # SHAPE-STATE on _convert_command: the same call twice gives the same tree, and a bold call leaves no font behind.
    first = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), first, None)
    assert tostring(first, encoding="unicode") == "<math><mtext>a</mtext></math>"
    bold = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), bold, BOLD)
    assert tostring(bold, encoding="unicode") == '<math><mtext mathvariant="bold">a</mtext></math>'
    again = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), again, None)
    assert tostring(again, encoding="unicode") == "<math><mtext>a</mtext></math>"


@pytest.mark.parametrize(
    "font, expected",
    [
        pytest.param(None, "<math><mtext>a</mtext></math>", id="omitted-or-none"),
        pytest.param({"mtext": None}, "<math><mtext>a</mtext></math>", id="present-and-null"),
        pytest.param({"mtext": ""}, '<math><mtext mathvariant="">a</mtext></math>', id="falsy-but-real"),
        pytest.param({"mtext": "bold"}, '<math><mtext mathvariant="bold">a</mtext></math>', id="real-value"),
    ],
)
def test_convert_command_font_three_states(font: dict[str, str | None] | None, expected: str) -> None:
    # PY-NONE-1 and SHAPE-NULL on _convert_command font: absent, null and falsy-but-real are told apart.
    root = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), root, font)
    assert tostring(root, encoding="unicode") == expected


def test_convert_command_default_font_is_none_and_not_kept() -> None:
    # SHAPE-DEFAULT on _convert_command: the default is None, and calls that omit font leave it so.
    assert Converter._convert_command.__defaults__ == (None,)
    first = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), first)
    second = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), second)
    assert (
        tostring(first, encoding="unicode") == tostring(second, encoding="unicode") == "<math><mtext>a</mtext></math>"
    )
    assert Converter._convert_command.__defaults__ == (None,)


@pytest.mark.parametrize(
    "font, expected",
    [
        pytest.param({"mtext": "bold"}, '<math><mtext mathvariant="bold">a</mtext></math>', id="one-key"),
        pytest.param(
            {"mtext": "bold", "mi": "x", "mn": "y"},
            '<math><mtext mathvariant="bold">a</mtext></math>',
            id="extra-keys-change-nothing",
        ),
    ],
)
def test_convert_command_font_collection_sizes(font: dict[str, str | None], expected: str) -> None:
    # SHAPE-COLL on _convert_command font: one key and more keys than the command reads give the same tree.
    root = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), root, font)
    assert tostring(root, encoding="unicode") == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param("", '<math><mtext mathvariant="">a</mtext></math>', id="empty-string"),
        pytest.param(" ", '<math><mtext mathvariant=" ">a</mtext></math>', id="space-only"),
        pytest.param(
            '"<b>&', '<math><mtext mathvariant="&quot;&lt;b&gt;&amp;">a</mtext></math>', id="markup-quote-amp"
        ),
    ],
)
def test_convert_command_font_string_values(value: str, expected: str) -> None:
    # SHAPE-STR on _convert_command font: each string value is set as written and escaped as an attribute.
    root = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), root, {"mtext": value})
    assert tostring(root, encoding="unicode") == expected


@pytest.mark.parametrize(
    "node_src, parent_kind, font_kind, expected",
    [
        pytest.param(
            r"\text{a}",
            "root",
            "none",
            "<math><mtext>a</mtext></math>",
            id="text-root-none",
        ),
        pytest.param(
            r"\text{a}",
            "child",
            "nullval",
            "<math><mrow><mtext>a</mtext></mrow></math>",
            id="text-child-nullval",
        ),
        pytest.param(
            r"\text{a}",
            "child",
            "bold",
            '<math><mrow><mtext mathvariant="bold">a</mtext></mrow></math>',
            id="text-child-bold",
        ),
        pytest.param(
            r"\skew{1}{a}{b}",
            "root",
            "nullval",
            '<math><mrow><mrow><mrow><mi>a</mi><mspace width="0.056em" /></mrow></mrow></mrow>'
            '<mspace width="-0.056em" /></math>',
            id="skew-root-nullval",
        ),
        pytest.param(
            r"\skew{1}{a}{b}",
            "root",
            "bold",
            '<math><mrow><mrow><mrow><mi mathvariant="bold">a</mi><mspace width="0.056em" /></mrow></mrow></mrow>'
            '<mspace width="-0.056em" /></math>',
            id="skew-root-bold",
        ),
        pytest.param(
            r"\skew{1}{a}{b}",
            "child",
            "none",
            '<math><mrow><mrow><mrow><mrow><mi>a</mi><mspace width="0.056em" /></mrow></mrow></mrow>'
            '<mspace width="-0.056em" /></mrow></math>',
            id="skew-child-none",
        ),
        pytest.param(
            r"\hbox{a}",
            "root",
            "nullval",
            '<math><mstyle displaystyle="false" scriptlevel="0"><mtext>a</mtext></mstyle></math>',
            id="hbox-root-nullval",
        ),
        pytest.param(
            r"\hbox{a}",
            "root",
            "bold",
            '<math><mstyle displaystyle="false" scriptlevel="0"><mtext mathvariant="bold">a</mtext></mstyle></math>',
            id="hbox-root-bold",
        ),
        pytest.param(
            r"\hbox{a}",
            "child",
            "none",
            '<math><mrow><mstyle displaystyle="false" scriptlevel="0"><mtext>a</mtext></mstyle></mrow></math>',
            id="hbox-child-none",
        ),
    ],
)
def test_convert_command_pairwise_node_parent_font(
    node_src: str, parent_kind: str, font_kind: str, expected: str
) -> None:
    # SHAPE-COMBI on _convert_command: the 9 rows that cover every pair of node, parent and font classes.
    font = {"none": None, "nullval": NULLV, "bold": BOLD}[font_kind]
    root = Element("math")
    parent = root if parent_kind == "root" else SubElement(root, "mrow")
    Converter()._convert_command(next(iter(walk(node_src))), parent, font)
    assert tostring(root, encoding="unicode") == expected


def test_convert_command_hbox_splits_text_and_math_segments() -> None:
    # CTRL-LOOP on converter.py:340: every text and math segment of the hbox is emitted, not only the first.
    assert convert(r"\hbox{a $x$ b}") == (
        MATH_OPEN + '<mrow><mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;</mtext>'
        "<mrow><mi>x</mi></mrow><mtext>&#x000A0;b</mtext></mstyle></mrow></math>"
    )


def test_convert_command_skew_and_hbox_attributes() -> None:
    # CTRL-MCDC on converter.py:290: a skew takes no node attributes, and a hbox without attributes takes none.
    assert convert(r"\skew{1}{a}{b}") == (
        MATH_OPEN + '<mrow><mrow><mrow><mrow><mi>a</mi><mspace width="0.056em" /></mrow></mrow></mrow>'
        '<mspace width="-0.056em" /><mrow><mi>b</mi></mrow></mrow></math>'
    )
    assert convert(r"\hbox{a}") == (
        MATH_OPEN + '<mrow><mstyle displaystyle="false" scriptlevel="0"><mtext>a</mtext></mstyle></mrow></math>'
    )
    assert convert(r"\hspace{1em}") == MATH_OPEN + '<mrow><mspace width="1em" /></mrow></math>'


def test_convert_command_macro_expands_inside_hbox() -> None:
    # CTRL-REC on converter.py:349: a macro used inside an hbox's math segment is expanded by the converter's macros.
    assert convert(r"\newcommand{\foo}{x}\hbox{a $\foo$}") == (
        MATH_OPEN + '<mrow><mstyle displaystyle="false" scriptlevel="0"><mtext>a&#x000A0;</mtext>'
        "<mrow><mi>x</mi></mrow></mstyle></mrow></math>"
    )


@pytest.mark.parametrize(
    "font",
    [
        pytest.param({"mi": "bold", "mn": "bold", "mo": "bold", "mtext": "bold"}, id="all-bold"),
        pytest.param({"mi": None, "mn": None, "mo": None, "mtext": "bold"}, id="text-only-bold"),
    ],
)
def test_convert_command_font_argument_is_not_altered(font: dict[str, str | None]) -> None:
    # PY-ALIAS-1 on _convert_command font: the dict handed in is the same after the call.
    snapshot = copy.deepcopy(font)
    root = Element("math")
    Converter()._convert_command(next(iter(walk(r"\text{a}"))), root, font)
    assert font == snapshot
    assert tostring(root, encoding="unicode") == '<math><mtext mathvariant="bold">a</mtext></math>'


def test_convert_text_command_strips_grouping_braces_only_for_text_commands() -> None:
    # LOCAL-SUBSTR on converter.py:360: the text command goes through _text, which drops grouping braces.
    assert convert(r"\text{a{b}c}") == MATH_OPEN + "<mrow><mtext>abc</mtext></mrow></math>"


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param("", "", id="empty"),
        pytest.param("a", "a", id="plain"),
        pytest.param("{a}", "a", id="grouping-braces-dropped"),
        pytest.param(r"\{a\}", r"\{a\}", id="escaped-braces-kept"),
        pytest.param(r"{\{}", r"\{", id="escaped-brace-inside-group"),
        pytest.param("é{́}", "é́", id="non-ascii-with-group"),
        pytest.param("\0{x}", "\0x", id="nul-before-group"),
    ],
)
def test_text_drops_grouping_braces(text: str, expected: str) -> None:
    # SHAPE-STR on Converter._text: grouping braces go, escaped braces stay, asserted exactly.
    assert Converter._text(text) == expected


def test_text_calls_do_not_share_state() -> None:
    # SHAPE-STATE on Converter._text: the same call twice, then a different input.
    assert Converter._text("{a}") == "a"
    assert Converter._text("{a}") == "a"
    assert Converter._text("b") == "b"


def test_main_prints_the_converted_text(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # LOCAL-WAIVE on converter.py main: the body of main runs and prints what convert produces, inline and block.
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-t", "x"])
    main()
    assert capsys.readouterr().out == MATH_OPEN + "<mrow><mi>x</mi></mrow></math>\n"
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-b", "-t", "x"])
    main()
    assert capsys.readouterr().out.startswith('<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">')


def test_main_help_shows_the_description(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # SEC-INPUT on <uses argparse in converter.py>: the parser's description and its exit are what the help shows.
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0
    assert "Pure Python library for LaTeX to MathML conversion" in capsys.readouterr().out


def test_convert_markup_and_entities_are_text_not_xml() -> None:
    # SEC-XML on <uses ElementTree in converter.py>: entity and markup text is read back as text, asserted exactly.
    assert convert(r"\text{&xxe;}") == MATH_OPEN + "<mrow><mtext>&xxe;</mtext></mrow></math>"
    assert convert(r"\text{<}") == MATH_OPEN + "<mrow><mtext><</mtext></mrow></math>"
    assert convert('&<"') == (MATH_OPEN + '<mrow><mi>&</mi><mo>&#x0003C;</mo><mi>"</mi></mrow></math>')


def test_module_tables_give_every_member_its_output() -> None:
    # LOCAL-ENUM and LOCAL-WAIVE on <module converter.py>: every member of the module's tables gives its entry.
    movable = {
        commands.ARGMAX: "arg&#x02009;max",
        commands.ARGMIN: "arg&#x02009;min",
        commands.DETERMINANT: "det",
        commands.GCD: "gcd",
        commands.INJLIM: "inj&#x02006;lim",
        commands.INTOP: "&#x0222B;",
        commands.LIMINF: "lim&#x02006;inf",
        commands.LIMSUP: "lim&#x02006;sup",
        commands.PLIM: "plim",
        commands.PR: "Pr",
        commands.PROJLIM: "proj&#x02006;lim",
        commands.VARINJLIM: "inj&#x02006;lim",
        commands.VARLIMINF: "lim&#x02006;inf",
        commands.VARLIMSUP: "lim&#x02006;sup",
        commands.VARPROJLIM: "proj&#x02006;lim",
    }
    for key, text in movable.items():
        root = Element("math")
        Converter()._convert_symbol(Node(token=key), root)
        assert root[0].text == text
    for operator in sorted(OPERATORS):
        root = Element("math")
        Converter()._convert_symbol(Node(token=operator), root)
        assert root[0].tag == "mo"
    assert convert(r"\begin{array}{rlc} a & b & c \end{array}") == (
        MATH_OPEN + "<mrow><mtable><mtr>"
        '<mtd columnalign="right"><mi>a</mi></mtd>'
        '<mtd columnalign="left"><mi>b</mi></mtd>'
        '<mtd columnalign="center"><mi>c</mi></mtd>'
        "</mtr></mtable></mrow></math>"
    )
    assert convert("12.5") == MATH_OPEN + "<mrow><mn>12.5</mn></mrow></math>"
