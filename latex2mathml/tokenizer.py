import re
from typing import Iterator

from latex2mathml import commands
from latex2mathml.exceptions import NoAvailableTokensError
from latex2mathml.symbols_parser import convert_symbol

UNITS = ("in", "mm", "cm", "pt", "em", "ex", "pc", "bp", "dd", "cc", "sp", "mu")

PATTERN = re.compile(
    rf"""
    (?P<comment>%[^\n]+) |
    (?P<letter>[a-zA-Z]) |
    (?P<subsup_operator>[_^])(?P<subsup_digit>\d) |
    (?P<dimension>-?\d+(?:\.\d+)?\s*(?:{"|".join(UNITS)})) |
    (?P<number>\d+(?:\.\d+)?) |
    (?P<dot_decimal>\.\d*) |
    (?P<escaped>\\[\\\[\]{{}}\s!,:>;|_%#$&]) |
    (?P<begin_end>\\(?:begin|end)(?:\s|%[^\n]*\n)*{{[a-zA-Z]+\*?}}) |
    (?P<operatorname>\\operatorname(?:withlimits|\*)?(?:\s|%[^\n]*\n)*{{[a-zA-Z\s*]+\*?\s*}}) |
    (?P<text_cmd>\\(?:cla(?:p|ss)|color(?!box)|emph|fbox|hbox|href|llap|mbox|rlap|style
        |tag\*?|text(?:bf|color|it|md|normal|rm|sf|tt|up)?|underbar))\s*{{ |
    (?P<frac_cmd>\\[cdt]?frac)\s*(?P<frac_arg1>[.\d])\s*(?P<frac_arg2>[.\d])? |
    (?P<unicode_cmd>\\unicode)\s*(?P<unicode_arg>[-.\d]) |  # MathJax reads one character after an unbraced \unicode
    (?P<math_font>\\math(?!ring|bin|close|inner|op|open|ord|punct|rel|strut)
        [a-z]+)(?:\s|%[^\n]*\n)*(?P<math_open>{{)(?P<math_arg>[a-zA-Z])(?P<math_close>}}) |
    (?P<verb>\\verb(?P<verb_delim>.)(?P<verb_content>.*?)(?P=verb_delim)) |
    (?P<command>\\[a-zA-Z]+) |
    (?P<char>\S)
    """,
    re.VERBOSE,
)
BRACE_PATTERN = re.compile(r"\\.|[{}]")
# TeX drops a comment before it reads an argument, so a brace in a comment does not count. The comment runs to the
# end of its line, which a carriage return ends as well as a line feed.
COMMENTED_BRACE_PATTERN = re.compile(r"\\.|%[^\r\n]*|[{}]")
# A comment in a text argument runs to the end of its line, and the next line's leading spaces go with it. A line
# ends at LF, CR or CRLF, as TeX reads it. An escaped character such as \% or \\ is matched first and kept.
TEXT_COMMENT_PATTERN = re.compile(r"(\\.)|%[^\r\n]*(?:(?:\r\n?|\n)[ \t]*)?")
# Commands of the text_cmd pattern whose argument is a URL or CSS, where % is a character: hyperref reads
# \href's URL so, and MathJax reads \class and \style raw. In \color and \textcolor, % is a comment.
VALUE_COMMANDS = (commands.CLASS, commands.HREF, commands.STYLE)
SPACE_OR_COMMENT = re.compile(r"\s|%[^\n]*")


def tokenize(latex_string: str, skip_comments: bool = True) -> Iterator[str]:
    """
    Converts Latex string into tokens.

    :param latex_string: Latex string.
    :param skip_comments: Flag to skip comments (default=True).
    """
    position = 0
    while (match := PATTERN.search(latex_string, position)) is not None:
        position = match.end()
        if match.group("text_cmd") is not None:
            closing = _closing_brace(latex_string, position, match.group("text_cmd") not in VALUE_COMMANDS)
            argument = latex_string[position:closing]
            if skip_comments and match.group("text_cmd") not in VALUE_COMMANDS:
                argument = TEXT_COMMENT_PATTERN.sub(lambda m: m.group(1) or "", argument)
            yield match.group("text_cmd")
            yield argument
            position = closing + 1
            continue
        if match.group("verb") is not None:
            yield commands.VERB
            yield match.group("verb_content")
            continue
        tokens = tuple(filter(lambda x: x is not None, match.groups()))
        if tokens[0] == commands.VERB:
            raise NoAvailableTokensError  # \verb without its closing delimiter
        if tokens[0].startswith(commands.MATH) and tokens[0] not in commands.MATH_NON_FONT_COMMANDS:
            full_math = "".join(tokens)
            symbol = convert_symbol(full_math)
            if symbol:
                letter = match.group("math_arg")
                if letter is not None and chr(int(symbol, 16)) == letter:
                    # \mathrm{d} names the plain letter, which has no upright code point of its own: read \mathrm d.
                    yield tokens[0]
                    yield letter
                else:
                    yield f"&#x{symbol};"
                continue
        for captured in tokens:
            if skip_comments and captured.startswith("%"):
                break
            if captured.endswith(UNITS) and captured[0:1].isdigit():
                yield captured.replace(" ", "")
                continue
            if captured.startswith((commands.BEGIN, commands.END, commands.OPERATORNAME)):
                yield SPACE_OR_COMMENT.sub("", captured)  # \begin%c<newline>{cases} is \begin{cases}
                continue
            yield captured


def _closing_brace(latex_string: str, start: int, comments: bool) -> int:
    r"""
    Finds the brace that closes the group opened just before start, counting the braces inside it, as LaTeX does.
    An escaped brace (\{ or \}) does not count, nor, when comments is true, a brace in a comment. Raises
    NoAvailableTokensError if the group is never closed, as LaTeX stops at an argument the formula ends before.
    """
    depth = 1
    for match in (COMMENTED_BRACE_PATTERN if comments else BRACE_PATTERN).finditer(latex_string, start):
        if match.group() == "{":
            depth += 1
        elif match.group() == "}":
            depth -= 1
            if depth == 0:
                return match.start()
    raise NoAvailableTokensError
