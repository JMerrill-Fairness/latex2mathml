import sys
from collections import defaultdict
from pathlib import Path
from xml.etree.ElementTree import Element, tostring

import pytest

from latex2mathml import commands
from latex2mathml.converter import MOVABLE_LIMIT_TEXTS, Converter, convert, convert_to_element, main
from latex2mathml.walker import walk

MATH_OPEN = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">'
MATH_CLOSE = "</math>"
BOLD_TEXT_AB = '<mrow><mtext mathvariant="bold">ab</mtext></mrow>'


@pytest.mark.parametrize(
    ("command", "attribute"),
    [
        (r"\text", ""),
        (r"\textbf", ' mathvariant="bold"'),
        (r"\textit", ' mathvariant="italic"'),
        (r"\textmd", ""),
        (r"\textnormal", ""),
        (r"\textrm", ""),
        (r"\textsf", ' mathvariant="sans-serif"'),
        (r"\texttt", ' mathvariant="monospace"'),
        (r"\textup", ""),
    ],
)
def test_math_in_text(command: str, attribute: str) -> None:
    expected = (
        MATH_OPEN
        + "<mrow>"
        + f"<mtext{attribute}>a&#x000A0;</mtext><mrow><mi>x</mi></mrow><mtext{attribute}>&#x000A0;b</mtext>"
        + "</mrow>"
        + MATH_CLOSE
    )
    assert convert(command + "{a $x$ b}") == expected
    assert convert(command + "{a }{x}" + command + "{ b}") == expected


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(r"\textbf{ab}", MATH_OPEN + BOLD_TEXT_AB + MATH_CLOSE, id="member-whole-phrase"),
        pytest.param(
            r"\textbf{ab,}",
            MATH_OPEN + '<mrow><mtext mathvariant="bold">ab,</mtext></mrow>' + MATH_CLOSE,
            id="member-attached-punctuation",
        ),
        pytest.param(
            r"\textbf{a $x$ b}",
            MATH_OPEN
            + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><mi>x</mi></mrow>'
            + '<mtext mathvariant="bold">&#x000A0;b</mtext></mrow>'
            + MATH_CLOSE,
            id="member-with-math-segment",
        ),
        pytest.param(
            r"\mathrm{ab}",
            MATH_OPEN
            + '<mrow><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">b</mi></mrow></mrow>'
            + MATH_CLOSE,
            id="non-member-whole-phrase",
        ),
    ],
)
def test_text_command_membership_is_exact(latex: str, expected: str) -> None:
    assert convert(latex) == expected


def test_convert_command_repeated_calls_do_not_bleed() -> None:
    converter = Converter()
    assert converter.convert(r"\textbf{ab}") == MATH_OPEN + BOLD_TEXT_AB + MATH_CLOSE
    assert converter.convert("x") == MATH_OPEN + "<mrow><mi>x</mi></mrow>" + MATH_CLOSE
    assert converter.convert(r"\textbf{ab}") == MATH_OPEN + BOLD_TEXT_AB + MATH_CLOSE


def test_font_omitted_none_and_null_value_are_one_outcome_and_a_value_is_another() -> None:
    node = walk(r"\textbf{ab}")[0]
    omitted = Element("mrow")
    Converter()._convert_command(node, omitted)
    none_argument = Element("mrow")
    Converter()._convert_command(node, none_argument, None)
    null_value = Element("mrow")
    Converter()._convert_command(node, null_value, {"mtext": None})
    overridden = Element("mrow")
    Converter()._convert_command(node, overridden, {"mtext": "italic"})
    assert tostring(omitted, encoding="unicode") == BOLD_TEXT_AB
    assert tostring(none_argument, encoding="unicode") == BOLD_TEXT_AB
    assert tostring(null_value, encoding="unicode") == BOLD_TEXT_AB
    assert tostring(overridden, encoding="unicode") == '<mrow><mtext mathvariant="italic">ab</mtext></mrow>'


def test_font_default_is_none_and_each_call_builds_its_own_element() -> None:
    node = walk(r"\textbf{ab}")[0]
    assert Converter._convert_command.__defaults__ == (None,)
    first = Element("mrow")
    Converter()._convert_command(node, first)
    second = Element("mrow")
    Converter()._convert_command(node, second)
    assert tostring(first, encoding="unicode") == BOLD_TEXT_AB
    assert tostring(second, encoding="unicode") == BOLD_TEXT_AB


@pytest.mark.parametrize(
    ("latex", "font", "expected"),
    [
        pytest.param(r"\textbf{ab}", {"mtext": None}, BOLD_TEXT_AB, id="text-null-value"),
        pytest.param(
            r"\textbf{ab}",
            {"mtext": "italic"},
            '<mrow><mtext mathvariant="italic">ab</mtext></mrow>',
            id="text-italic",
        ),
        pytest.param(
            r"\color{red}{x}",
            defaultdict(lambda: "italic"),
            '<mrow><mstyle mathcolor="red"><mrow><mi mathvariant="italic">x</mi></mrow></mstyle></mrow>',
            id="color-every-key-italic",
        ),
    ],
)
def test_font_mapping_applies_only_where_a_value_is_given(latex: str, font: dict, expected: str) -> None:
    parent = Element("mrow")
    Converter()._convert_command(walk(latex)[0], parent, font)
    assert tostring(parent, encoding="unicode") == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("", '<mrow><mtext mathvariant="">ab</mtext></mrow>', id="empty-string"),
        pytest.param(" ", '<mrow><mtext mathvariant=" ">ab</mtext></mrow>', id="space"),
        pytest.param("italic", '<mrow><mtext mathvariant="italic">ab</mtext></mrow>', id="word"),
    ],
)
def test_font_string_values_are_written_as_given(value: str, expected: str) -> None:
    parent = Element("mrow")
    Converter()._convert_command(walk(r"\textbf{ab}")[0], parent, {"mtext": value})
    assert tostring(parent, encoding="unicode") == expected


def test_font_argument_is_not_changed_by_the_call() -> None:
    font: dict[str, str | None] = {
        "mi": "italic",
        "mo": "italic",
        "mn": "italic",
        "mtext": "italic",
        "fence": "italic",
    }
    before = dict(font)
    parent = Element("mrow")
    Converter()._convert_command(walk(r"\color{red}{x}")[0], parent, font)
    assert font == before
    assert tostring(parent, encoding="unicode") == (
        '<mrow><mstyle mathcolor="red"><mrow><mi mathvariant="italic">x</mi></mrow></mstyle></mrow>'
    )


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(
            r"\textbf{}", MATH_OPEN + '<mrow><mtext mathvariant="bold" /></mrow>' + MATH_CLOSE, id="zero-segments"
        ),
        pytest.param(r"\textbf{ab}", MATH_OPEN + BOLD_TEXT_AB + MATH_CLOSE, id="one-segment"),
        pytest.param(
            r"\textbf{a $x$}",
            MATH_OPEN + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><mi>x</mi></mrow></mrow>' + MATH_CLOSE,
            id="two-segments",
        ),
        pytest.param(
            r"\textbf{a $x$ b $y$}",
            MATH_OPEN
            + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><mi>x</mi></mrow>'
            + '<mtext mathvariant="bold">&#x000A0;b&#x000A0;</mtext><mrow><mi>y</mi></mrow></mrow>'
            + MATH_CLOSE,
            id="four-segments",
        ),
    ],
)
def test_text_segments_loop_over_every_segment(latex: str, expected: str) -> None:
    assert convert(latex) == expected


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(
            r"\color{red}{x}",
            MATH_OPEN + '<mrow><mstyle mathcolor="red"><mrow><mi>x</mi></mrow></mstyle></mrow>' + MATH_CLOSE,
            id="attributes-not-skew",
        ),
        pytest.param(
            r"\hspace{1em}x",
            MATH_OPEN + '<mrow><mspace width="1em" /><mi>x</mi></mrow>' + MATH_CLOSE,
            id="attributes-not-skew-hspace",
        ),
        pytest.param(
            r"\skew{1}{a}{b}",
            MATH_OPEN
            + '<mrow><mrow><mrow><mrow><mi>a</mi><mspace width="0.056em" /></mrow></mrow></mrow>'
            + '<mspace width="-0.056em" /><mrow><mi>b</mi></mrow></mrow>'
            + MATH_CLOSE,
            id="skew-keeps-its-own-attributes",
        ),
    ],
)
def test_node_attributes_apply_except_for_skew(latex: str, expected: str) -> None:
    assert convert(latex) == expected


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        pytest.param(
            r"\textbf{a $x$}",
            MATH_OPEN + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><mi>x</mi></mrow></mrow>' + MATH_CLOSE,
            id="one-level",
        ),
        pytest.param(
            r"\textbf{a $x^2$ b}",
            MATH_OPEN
            + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><msup><mi>x</mi><mn>2</mn></msup></mrow>'
            + '<mtext mathvariant="bold">&#x000A0;b</mtext></mrow>'
            + MATH_CLOSE,
            id="math-segment-with-a-superscript",
        ),
    ],
)
def test_math_segment_inside_text_converts_through_the_group(latex: str, expected: str) -> None:
    assert convert(latex) == expected


def test_reset_returns_converter_to_a_fresh_state() -> None:
    converter = Converter()
    converter.convert(r"\def\foo{x}")
    assert converter.macros == {"\\foo": (["x"], 0)}
    converter.reset()
    assert "\\foo" not in converter.macros
    assert converter.equation_counter == 0
    assert (
        converter.convert(r"\foo")
        == Converter().convert(r"\foo")
        == MATH_OPEN + "<mrow><mi>\\foo</mi></mrow>" + MATH_CLOSE
    )


@pytest.mark.parametrize(
    ("command", "font", "parent_tag", "expected"),
    [
        pytest.param(r"\textbf{ab}", "omitted", "mrow", BOLD_TEXT_AB, id="text-omitted-mrow"),
        pytest.param(
            r"\textbf{ab}",
            "none",
            "mstyle",
            '<mstyle><mtext mathvariant="bold">ab</mtext></mstyle>',
            id="text-none-mstyle",
        ),
        pytest.param(
            r"\textbf{ab}",
            "italic",
            "mrow",
            '<mrow><mtext mathvariant="italic">ab</mtext></mrow>',
            id="text-italic-mrow",
        ),
        pytest.param(
            r"\color{red}{x}",
            "omitted",
            "mstyle",
            '<mstyle><mstyle mathcolor="red"><mrow><mi>x</mi></mrow></mstyle></mstyle>',
            id="attributes-omitted-mstyle",
        ),
        pytest.param(
            r"\color{red}{x}",
            "none",
            "mrow",
            '<mrow><mstyle mathcolor="red"><mrow><mi>x</mi></mrow></mstyle></mrow>',
            id="attributes-none-mrow",
        ),
        pytest.param(
            r"\color{red}{x}",
            "italic",
            "mstyle",
            '<mstyle><mstyle mathcolor="red"><mrow><mi mathvariant="italic">x</mi></mrow></mstyle></mstyle>',
            id="attributes-italic-mstyle",
        ),
        pytest.param(
            r"\sqrt{x}",
            "omitted",
            "mrow",
            "<mrow><msqrt><mrow><mi>x</mi></mrow></msqrt></mrow>",
            id="plain-omitted-mrow",
        ),
        pytest.param(
            r"\sqrt{x}",
            "none",
            "mstyle",
            "<mstyle><msqrt><mrow><mi>x</mi></mrow></msqrt></mstyle>",
            id="plain-none-mstyle",
        ),
        pytest.param(
            r"\sqrt{x}",
            "italic",
            "mrow",
            '<mrow><msqrt><mrow><mi mathvariant="italic">x</mi></mrow></msqrt></mrow>',
            id="plain-italic-mrow",
        ),
    ],
)
def test_node_font_and_parent_cover_every_pair(command: str, font: str, parent_tag: str, expected: str) -> None:
    parent = Element(parent_tag)
    node = walk(command)[0]
    if font == "omitted":
        Converter()._convert_command(node, parent)
    elif font == "none":
        Converter()._convert_command(node, parent, None)
    else:
        Converter()._convert_command(node, parent, defaultdict(lambda: "italic"))
    assert tostring(parent, encoding="unicode") == expected


def test_main_prints_mathml_of_text_argument(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-t", "x"])
    main()
    assert capsys.readouterr().out == MATH_OPEN + "<mrow><mi>x</mi></mrow>" + MATH_CLOSE + "\n"


def test_main_block_flag_sets_block_display(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-b", "-t", "x"])
    main()
    assert capsys.readouterr().out == (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>x</mi></mrow></math>\n'
    )


def test_main_reads_file_argument(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    source = tmp_path / "input.tex"
    source.write_text("x", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-f", str(source)])
    main()
    assert capsys.readouterr().out == MATH_OPEN + "<mrow><mi>x</mi></mrow>" + MATH_CLOSE + "\n"


def test_main_rejects_two_input_sources(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["latex2mathml", "-t", "x", "-s"])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_convert_to_element_builds_math_with_given_attributes() -> None:
    element = convert_to_element("x", xmlns="urn:x", display="block")
    assert element.tag == "math"
    assert element.attrib == {"xmlns": "urn:x", "display": "block"}
    assert Converter(xmlns="urn:x", display="block").convert("x") == (
        '<math xmlns="urn:x" display="block"><mrow><mi>x</mi></mrow></math>'
    )


def test_number_and_escaped_dollar_patterns_split_text_exactly() -> None:
    assert convert("12.34") == MATH_OPEN + "<mrow><mn>12.34</mn></mrow>" + MATH_CLOSE
    assert convert(r"\text{a \$ b}") == (MATH_OPEN + "<mrow><mtext>a&#x000A0;\\$&#x000A0;b</mtext></mrow>" + MATH_CLOSE)


def test_every_conversion_map_entry_is_a_tag_and_attributes() -> None:
    tags = [entry[0] for entry in commands.CONVERSION_MAP.values()]
    attributes = [entry[1] for entry in commands.CONVERSION_MAP.values()]
    assert {type(tag) for tag in tags} == {str}
    assert "" not in tags
    assert {type(found) for found in attributes} == {dict}


def test_movable_limit_texts_hold_one_text_per_member() -> None:
    assert MOVABLE_LIMIT_TEXTS == {
        r"\argmax": "arg&#x02009;max",
        r"\argmin": "arg&#x02009;min",
        r"\det": "det",
        r"\gcd": "gcd",
        r"\injlim": "inj&#x02006;lim",
        r"\intop": "&#x0222B;",
        r"\liminf": "lim&#x02006;inf",
        r"\limsup": "lim&#x02006;sup",
        r"\plim": "plim",
        r"\Pr": "Pr",
        r"\projlim": "proj&#x02006;lim",
        r"\varinjlim": "inj&#x02006;lim",
        r"\varliminf": "lim&#x02006;inf",
        r"\varlimsup": "lim&#x02006;sup",
        r"\varprojlim": "proj&#x02006;lim",
    }
    assert convert(r"\argmax_{x}") == (
        MATH_OPEN
        + '<mrow><msub><mo movablelimits="true">arg&#x02009;max</mo><mrow><mi>x</mi></mrow></msub></mrow>'
        + MATH_CLOSE
    )


def test_math_segment_inside_text_expands_the_converter_macros() -> None:
    converter = Converter()
    converter.convert(r"\def\foo{x}")
    assert converter.convert(r"\textbf{a $\foo$ b}") == (
        MATH_OPEN
        + '<mrow><mtext mathvariant="bold">a&#x000A0;</mtext><mrow><mi>x</mi></mrow>'
        + '<mtext mathvariant="bold">&#x000A0;b</mtext></mrow>'
        + MATH_CLOSE
    )
