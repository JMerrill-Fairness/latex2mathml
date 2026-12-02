import copy
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from xml.etree.ElementTree import Element, tostring

import pytest

from latex2mathml import commands
from latex2mathml.converter import MOVABLE_LIMIT_TEXTS, Converter, Mode, convert, main
from latex2mathml.exceptions import InvalidUnicodeError
from latex2mathml.walker import Node

MATH_BLOCK = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
MATH_INLINE = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'

SYMBOL_A = Node(token="a")
SYMBOL_C = Node(token="c")
UNICODE_41 = Node(token=commands.UNICODE, children=(Node(token="{}", children=(Node(token="4"), Node(token="1"))),))
GROUP_B = Node(token="{}", children=(Node(token="b"),))


def test_reset() -> None:
    converter = Converter(display="block")
    converter.convert(r"\begin{align} a \end{align}")
    converter.convert(r"\newcommand{\R}{x}")
    assert converter.convert(r"\R") == MATH_BLOCK + "<mrow><mi>x</mi></mrow></math>"
    converter.reset()
    assert converter.convert(r"\begin{align} a \end{align}") == (
        MATH_BLOCK + '<mrow><mtable displaystyle="true" rowspacing="3pt" columnspacing="">'
        '<mtr><mtd columnalign="right"><mi>a</mi></mtd><mtd><mtext>(1)</mtext></mtd></mtr></mtable></mrow></math>'
    )
    assert converter.convert(r"\R") == MATH_BLOCK + r"<mrow><mi>\R</mi></mrow></math>"


def test_convert_group_unicode_without_hex_digits_raises_exact_type() -> None:
    with pytest.raises(InvalidUnicodeError) as excinfo:
        convert(r"\unicode{zz}")
    assert type(excinfo.value) is InvalidUnicodeError
    with pytest.raises(InvalidUnicodeError) as excinfo_empty:
        Converter()._convert_group(iter([Node(token=commands.UNICODE, children=())]), Element("mrow"))
    assert type(excinfo_empty.value) is InvalidUnicodeError


@pytest.mark.parametrize(
    ("latex", "expected_mi"),
    [
        pytest.param(r"\unicode{x263A}", "&#x263A;", id="one-x-stripped"),
        pytest.param(r"\unicode{xx41}", "&#x41;", id="two-xs-stripped"),
        pytest.param(r"\unicode{263A}", "&#x263A;", id="no-x"),
    ],
)
def test_convert_group_unicode_strips_only_leading_lowercase_x(latex: str, expected_mi: str) -> None:
    assert convert(latex) == MATH_INLINE + f"<mrow><mi>{expected_mi}</mi></mrow></math>"


@pytest.mark.parametrize(
    "latex", [r"\unicode{X41}", r"\unicode{4x1}", r"\unicode{x}"], ids=["upper-x", "inner-x", "x-alone"]
)
def test_convert_group_unicode_rejects_what_is_not_hex_after_leading_x(latex: str) -> None:
    with pytest.raises(InvalidUnicodeError) as excinfo:
        convert(latex)
    assert type(excinfo.value) is InvalidUnicodeError


def test_convert_group_leaves_no_state_between_calls() -> None:
    converter = Converter()
    first = converter.convert(r"\bf a")
    second = converter.convert("b")
    third = converter.convert(r"\bf a")
    assert first == MATH_INLINE + '<mrow><mi mathvariant="bold">a</mi></mrow></math>'
    assert second == MATH_INLINE + "<mrow><mi>b</mi></mrow></math>"
    assert third == MATH_INLINE + '<mrow><mi mathvariant="bold">a</mi></mrow></math>'
    assert converter.equation_counter == 0


@pytest.mark.parametrize("wrap", [iter, lambda nodes: (node for node in nodes)], ids=["iter", "generator"])
def test_convert_group_reads_a_real_iterator_once(wrap: Callable[[list[Node]], Iterator[Node]]) -> None:
    parent = Element("mrow")
    Converter()._convert_group(wrap([SYMBOL_A, SYMBOL_C]), parent)
    assert tostring(parent, encoding="unicode") == "<mrow><mi>a</mi><mi>c</mi></mrow>"


def test_convert_group_iterations_match_node_count() -> None:
    zero = Element("mrow")
    Converter()._convert_group(iter(()), zero)
    one = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), one)
    two = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A, SYMBOL_C]), two)
    assert tostring(zero, encoding="unicode") == "<mrow />"
    assert tostring(one, encoding="unicode") == "<mrow><mi>a</mi></mrow>"
    assert tostring(two, encoding="unicode") == "<mrow><mi>a</mi><mi>c</mi></mrow>"


def test_convert_group_omitted_font_means_no_font() -> None:
    omitted = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), omitted)
    explicit_none = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), explicit_none, None)
    null_entry = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), null_entry, defaultdict(lambda: None, {"mi": None}))
    assert tostring(omitted, encoding="unicode") == "<mrow><mi>a</mi></mrow>"
    assert tostring(explicit_none, encoding="unicode") == "<mrow><mi>a</mi></mrow>"
    assert tostring(null_entry, encoding="unicode") == "<mrow><mi>a</mi></mrow>"


def test_convert_group_omitted_font_is_not_kept_between_calls() -> None:
    assert Converter._convert_group.__defaults__ == (None,)
    first = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), first)
    bold = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), bold, defaultdict(lambda: None, {"mi": "bold"}))
    again = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), again)
    assert tostring(first, encoding="unicode") == "<mrow><mi>a</mi></mrow>"
    assert tostring(bold, encoding="unicode") == '<mrow><mi mathvariant="bold">a</mi></mrow>'
    assert tostring(again, encoding="unicode") == "<mrow><mi>a</mi></mrow>"


def test_convert_group_font_maps_each_tag_it_names() -> None:
    parent = Element("mrow")
    Converter()._convert_group(
        iter([SYMBOL_A, Node(token="1"), Node(token="=")]),
        parent,
        defaultdict(lambda: None, {"mi": "bold", "mn": "italic"}),
    )
    assert tostring(parent, encoding="unicode") == (
        '<mrow><mi mathvariant="bold">a</mi><mn mathvariant="italic">1</mn><mo>&amp;#x0003D;</mo></mrow>'
    )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param(" ", id="space"),
        pytest.param("\n", id="newline"),
        pytest.param("<b>", id="markup"),
        pytest.param("⁠", id="word-joiner"),
        pytest.param("x" * 256, id="256-characters"),
    ],
)
def test_convert_group_font_value_is_kept_verbatim(value: str) -> None:
    parent = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A]), parent, defaultdict(lambda: None, {"mi": value}))
    assert parent[0].attrib == {"mathvariant": value}
    assert parent[0].text == "a"


@pytest.mark.parametrize(
    ("nodes", "font", "expected"),
    [
        pytest.param((), None, "<mrow />", id="empty-absent-symbol"),
        pytest.param(
            (), defaultdict[str, str | None](lambda: None, {"mi": "bold"}), "<mrow />", id="empty-mapped-unicode"
        ),
        pytest.param((), defaultdict[str, str | None](lambda: None, {"mi": None}), "<mrow />", id="empty-null-group"),
        pytest.param((UNICODE_41,), None, "<mrow><mi>&amp;#x41;</mi></mrow>", id="one-absent-unicode"),
        pytest.param(
            (SYMBOL_A,),
            defaultdict[str, str | None](lambda: None, {"mi": "bold"}),
            '<mrow><mi mathvariant="bold">a</mi></mrow>',
            id="one-mapped-symbol",
        ),
        pytest.param(
            (GROUP_B,),
            defaultdict[str, str | None](lambda: None, {"mi": "bold"}),
            '<mrow><mrow><mi mathvariant="bold">b</mi></mrow></mrow>',
            id="one-mapped-group",
        ),
        pytest.param(
            (SYMBOL_A,),
            defaultdict[str, str | None](lambda: None, {"mi": None}),
            "<mrow><mi>a</mi></mrow>",
            id="one-null-symbol",
        ),
        pytest.param(
            (GROUP_B, SYMBOL_C), None, "<mrow><mrow><mi>b</mi></mrow><mi>c</mi></mrow>", id="many-absent-group"
        ),
        pytest.param(
            (SYMBOL_A, SYMBOL_C),
            defaultdict[str, str | None](lambda: None, {"mi": "bold"}),
            '<mrow><mi mathvariant="bold">a</mi><mi mathvariant="bold">c</mi></mrow>',
            id="many-mapped-symbol",
        ),
        pytest.param(
            (UNICODE_41, SYMBOL_C),
            defaultdict[str, str | None](lambda: None, {"mi": None}),
            "<mrow><mi>&amp;#x41;</mi><mi>c</mi></mrow>",
            id="many-null-unicode",
        ),
    ],
)
def test_convert_group_combines_node_count_font_and_kind(
    nodes: tuple, font: dict[str, str | None] | None, expected: str
) -> None:
    parent = Element("mrow")
    Converter()._convert_group(iter(nodes), parent, font)
    assert tostring(parent, encoding="unicode") == expected


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param("{{a}}", "<mrow><mrow><mrow><mi>a</mi></mrow></mrow></mrow>", id="one-level"),
        pytest.param("{{{a}}}", "<mrow><mrow><mrow><mrow><mi>a</mi></mrow></mrow></mrow></mrow>", id="two-levels"),
        pytest.param(
            r"\mathbf{ab}",
            '<mrow><mrow><mi mathvariant="bold">a</mi><mi mathvariant="bold">b</mi></mrow></mrow>',
            id="local-font-group",
        ),
    ],
)
def test_convert_group_recurses_into_each_group(latex: str, expected: str) -> None:
    assert convert(latex) == MATH_INLINE + expected + "</math>"


def test_convert_group_unicode_condition_needs_both_halves() -> None:
    assert convert(r"\unicode{263A}") == MATH_INLINE + "<mrow><mi>&#x263A;</mi></mrow></math>"
    with pytest.raises(InvalidUnicodeError) as excinfo_no_children:
        convert(r"\unicode\def\a{}")
    assert type(excinfo_no_children.value) is InvalidUnicodeError
    with pytest.raises(InvalidUnicodeError) as excinfo_no_argument:
        Converter()._convert_group(iter([Node(token=commands.UNICODE, children=())]), Element("mrow"))
    assert type(excinfo_no_argument.value) is InvalidUnicodeError


@pytest.mark.parametrize("copies", [1, 2, 3])
def test_convert_group_output_scales_with_repeated_input(copies: int) -> None:
    piece = "<mi>&#x41;</mi>"
    assert convert(r"\unicode{41}" * copies) == MATH_INLINE + f"<mrow>{piece * copies}</mrow></math>"


def test_convert_group_does_not_change_the_font_it_is_given() -> None:
    font: defaultdict[str, str | None] = defaultdict(lambda: None, {"mi": "bold"})
    snapshot = copy.deepcopy(font)
    parent = Element("mrow")
    Converter()._convert_group(iter([SYMBOL_A, Node(token="1")]), parent, font)
    assert {key: font[key] for key in snapshot} == snapshot
    assert font.default_factory is snapshot.default_factory
    assert tostring(parent, encoding="unicode") == '<mrow><mi mathvariant="bold">a</mi><mn>1</mn></mrow>'


@pytest.mark.parametrize(
    ("latex", "variant"),
    [
        pytest.param(r"\rm a", "normal", id="rm"),
        pytest.param(r"\bf a", "bold", id="bf"),
        pytest.param(r"\it a", "italic", id="it"),
        pytest.param(r"\sf a", "sans-serif", id="sf"),
        pytest.param(r"\tt a", "monospace", id="tt"),
        pytest.param(r"\cal a", "script", id="cal"),
        pytest.param(r"\frak a", "fraktur", id="frak"),
    ],
)
def test_convert_group_every_global_font_sets_its_variant(latex: str, variant: str) -> None:
    assert convert(latex) == MATH_INLINE + f'<mrow><mi mathvariant="{variant}">a</mi></mrow></math>'


def test_convert_group_global_font_applies_only_after_it() -> None:
    assert convert(r"a \bf b") == MATH_INLINE + '<mrow><mi>a</mi><mi mathvariant="bold">b</mi></mrow></math>'


def test_main_help_prints_the_description(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0
    assert "Pure Python library for LaTeX to MathML conversion" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "display"),
    [
        pytest.param(["latex2mathml", "-t", "x^2"], "inline", id="inline"),
        pytest.param(["latex2mathml", "-b", "-t", "x^2"], "block", id="block"),
    ],
)
def test_main_text_argument_prints_the_conversion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str], display: str
) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert capsys.readouterr().out == (
        f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="{display}">'
        "<mrow><msup><mi>x</mi><mn>2</mn></msup></mrow></math>\n"
    )


def test_entity_text_in_the_table_is_serialized_as_an_entity() -> None:
    assert convert(r"\argmax") == MATH_INLINE + '<mrow><mo movablelimits="true">arg&#x02009;max</mo></mrow></math>'
    assert convert(r"\unicode{263A}") == MATH_INLINE + "<mrow><mi>&#x263A;</mi></mrow></math>"


def test_separate_by_mode_splits_on_unescaped_dollars() -> None:
    assert list(Converter._separate_by_mode(r"a$b\$c$d")) == [
        ("a", Mode.TEXT),
        ("b\\$c", Mode.MATH),
        ("d", Mode.TEXT),
    ]


def test_number_pattern_takes_a_decimal_and_no_trailing_dot() -> None:
    assert convert("3.14") == MATH_INLINE + "<mrow><mn>3.14</mn></mrow></math>"
    assert convert("3.") == MATH_INLINE + "<mrow><mn>3</mn><mo>&#x0002E;</mo></mrow></math>"


MOVABLE_LIMITS = [
    (commands.ARGMAX, "arg&#x02009;max"),
    (commands.ARGMIN, "arg&#x02009;min"),
    (commands.DETERMINANT, "det"),
    (commands.GCD, "gcd"),
    (commands.INJLIM, "inj&#x02006;lim"),
    (commands.INTOP, "&#x0222B;"),
    (commands.LIMINF, "lim&#x02006;inf"),
    (commands.LIMSUP, "lim&#x02006;sup"),
    (commands.PLIM, "plim"),
    (commands.PR, "Pr"),
    (commands.PROJLIM, "proj&#x02006;lim"),
    (commands.VARINJLIM, "inj&#x02006;lim"),
    (commands.VARLIMINF, "lim&#x02006;inf"),
    (commands.VARLIMSUP, "lim&#x02006;sup"),
    (commands.VARPROJLIM, "proj&#x02006;lim"),
]


def test_every_movable_limit_command_has_its_text() -> None:
    assert MOVABLE_LIMIT_TEXTS == dict(MOVABLE_LIMITS)
    for command, text in MOVABLE_LIMITS:
        assert convert(command) == MATH_INLINE + f'<mrow><mo movablelimits="true">{text}</mo></mrow></math>', command
