from itertools import accumulate, groupby, islice
from typing import Any, Iterable, Iterator, NamedTuple, Optional, Union

from latex2mathml import commands
from latex2mathml.exceptions import (
    ArgumentHasExtraCloseBraceError,
    DenominatorNotFoundError,
    DoubleSubscriptsError,
    DoubleSuperscriptsError,
    ExtraLeftOrMissingRightError,
    InvalidAlignmentError,
    InvalidDelimiterError,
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
    UseDoesNotMatchDefinitionError,
)
from latex2mathml.symbols_parser import convert_symbol
from latex2mathml.tokenizer import tokenize

MULTIPRIMES = "multiprimes"
MAX_MACRO_DEPTH = 100
# What ends a cell or a row of a table. A script after one has an empty base; in a table's body, \over and \color
# also stop at one.
CELL_BOUNDARIES = ("&", commands.DOUBLEBACKSLASH, commands.CARRIAGERETURN, commands.HLINE, commands.HDASHLINE)
MAX_MACRO_EXPANSIONS = 1000
# Tokens that end a cell or a row of a table, which no argument can be.
CELL_ENDS = ("&", commands.DOUBLEBACKSLASH, commands.CARRIAGERETURN)
MAX_MACRO_TOKENS = 100_000
MAX_NESTING = 200


class Node(NamedTuple):
    token: str
    children: Optional[tuple[Any, ...]] = None
    delimiter: Optional[Union[str, tuple[str, str]]] = None  # a fraction's two delimiters are a pair
    alignment: Optional[str] = None
    text: Optional[str] = None
    attributes: Optional[dict[str, str]] = None
    modifier: Optional[str] = None


class Macro(NamedTuple):
    """A command a formula defines, as TeX keeps one: its replacement text, its number of parameters and, for a
    \\def, its parameter text, such as ("(", "#1", ";", "#2", ")") for \\def\\pair(#1;#2){(#1;#2)}. A command with
    no parameter text takes each of its parameters undelimited, as one \\newcommand defines does."""

    body: list[str]
    nargs: int
    parameters: tuple[str, ...] = ()
    # The default of the optional first argument \newcommand{\f}[n][default] gives a command, which the text in
    # brackets after a use of the command replaces.
    default: Optional[list[str]] = None


Macros = dict[str, Macro]

# Commands LaTeX's kernel defines that set nothing of their own in a formula, as the macros they are, which a formula
# may define anew: \relax and \protect do nothing in math, and \ensuremath sets its argument as it stands.
KERNEL_MACROS: Macros = {
    commands.RELAX: Macro([], 0),
    commands.PROTECT: Macro([], 0),
    commands.ENSUREMATH: Macro(["#", "1"], 1),
}


def kernel_macros() -> Macros:
    """A formula's macros before it defines any: KERNEL_MACROS, in a table of its own."""
    return dict(KERNEL_MACROS)


class Expansions:
    """What the macros of one formula have used so far: the number of expansions, the tokens they produced and how
    deeply the walk and the conversion are nested. Every walk of the formula shares it, those of its environments'
    expansions and of its \\hbox{$...$} included.
    """

    def __init__(self) -> None:
        self.count = 0
        self.tokens = 0
        self.nesting = 0

    def enter(self) -> None:
        """Go one group, argument, environment or box deeper.

        A macro can open as many levels as it likes before it expands again, so once a macro has expanded, nesting
        past MAX_NESTING raises MaxMacroDepthExceededError before Python's own recursion limit is reached. An error ends
        the conversion of the formula, so nothing calls leave after one.
        """
        self.nesting += 1
        if self.count and self.nesting > MAX_NESTING:
            raise MaxMacroDepthExceededError(f"Maximum nesting depth ({MAX_NESTING}) exceeded in a formula with macros")

    def leave(self) -> None:
        self.nesting -= 1


class _Tokens(Iterator[str]):
    """The tokens left to read. A macro's expansion is read before the tokens after the macro.

    Each token keeps the number of expansions that produced it, so a macro that keeps expanding into itself is
    stopped and one used many times is not.
    """

    def __init__(self, tokens: Iterable[str], depth: int = 0, expansions: Optional[Expansions] = None) -> None:
        self._tokens = iter(tokens)
        self._pushed: list[tuple[str, int]] = []
        self._depth = depth
        self.expansions = Expansions() if expansions is None else expansions
        self.depth = depth

    def __next__(self) -> str:
        if self._pushed:
            token, self.depth = self._pushed.pop()
            return token
        token = next(self._tokens)
        self.depth = self._depth
        return token

    def unread(self, token: str) -> None:
        self._pushed.append((token, self.depth))

    def peek(self) -> Optional[str]:
        token = next(self, None)
        if token is not None:
            self.unread(token)
        return token

    def expand(self) -> int:
        """Count an expansion of the token last read and return the depth of the tokens it expands to."""
        if self.depth >= MAX_MACRO_DEPTH:
            raise MaxMacroDepthExceededError(f"Maximum macro expansion depth ({MAX_MACRO_DEPTH}) exceeded")
        self.expansions.count += 1
        if self.expansions.count > MAX_MACRO_EXPANSIONS:
            raise MaxMacroExpansionsExceededError(
                f"Maximum number of macro expansions ({MAX_MACRO_EXPANSIONS}) exceeded"
            )
        return self.depth + 1

    def expansion(self, tokens: Iterable[str]) -> list[str]:
        """Take the tokens of an expansion, which count toward the formula's MAX_MACRO_TOKENS.

        Counting expansions does not bound the tokens they make: a macro that doubles an argument makes 2**n tokens
        from n expansions. Only as many tokens as are left under the limit, and one more, are taken from tokens.
        """
        room = MAX_MACRO_TOKENS - self.expansions.tokens
        expansion = list(islice(tokens, room + 1))
        if len(expansion) > room:
            raise MaxMacroExpansionsExceededError(f"Macro expansions produced more than {MAX_MACRO_TOKENS} tokens")
        self.expansions.tokens += len(expansion)
        return expansion

    def push(self, tokens: Iterable[str], depth: int) -> None:
        self._pushed.extend((token, depth) for token in reversed(self.expansion(tokens)))

    def put_back(self, tokens: Iterable[tuple[str, int]]) -> None:
        """Put tokens back to be read next, in order, each with its own depth. They were counted when read, so they do
        not count toward MAX_MACRO_TOKENS again."""
        self._pushed.extend(reversed(list(tokens)))


def walk(
    data: str,
    display: str = "inline",
    macros: Optional[Macros] = None,
    expansions: Optional[Expansions] = None,
) -> list[Node]:
    tokens = _Tokens(tokenize(data), expansions=expansions)
    block = display == "block"
    return _walk(tokens, block=block, macros=kernel_macros() if macros is None else macros)


def _walk(
    tokens: _Tokens,
    terminator: Optional[str] = None,
    limit: int = 0,
    block: bool = False,
    macros: Optional[Macros] = None,
    stops: tuple[str, ...] = (),
    expand: bool = False,
    font_argument: bool = False,
    egroup: bool = False,
    text: bool = False,
    cells: bool = False,
) -> list[Node]:
    """
    cells: the walk reads a table's body or the rest of one of its cells. A cell boundary then ends what \\over takes
    as its numerator, and the walks that read the rest of a cell (the argument of \\color and the denominator of
    \\over) stop at one. Outside a table these read on across a line break, as pdflatex does.
    expand: read a macro in an argument as TeX's ^, _ and \\sqrt do, which expand it and take the first token of its
    expansion (x^\\A with \\A as ab is x^ab). Otherwise the macro is the whole argument, as for \\frac and \\mathbf.
    text: the macro is the whole argument, as its expansion's text, as the tokenizer reads \\underbar{ab}.
    font_argument: the walk reads the argument of a math alphabet (see commands.MATH_ALPHABETS).
    egroup: the walk ends at the } of a math alphabet's braced argument, which TeX reads as \\egroup.
    """
    _macros = {} if macros is None else macros
    cell_stops = CELL_BOUNDARIES if cells else ()
    group: list[Node] = []
    token: str
    has_available_tokens = False
    tokens.expansions.enter()
    for token in tokens:
        has_available_tokens = True
        if token == terminator:
            delimiter = None
            if terminator == commands.RIGHT:
                delimiter = _next_token(tokens)
            group.append(Node(token=token, delimiter=delimiter))
            break
        elif token in stops:
            group.append(Node(token=token))
            break
        elif limit and token in CELL_ENDS:
            raise NoAvailableTokensError  # an argument is missing where the cell or the row ends
        elif token in _macros and not token.startswith(commands.BEGIN + "{"):
            # A command the formula defines means what its definition says, as in TeX, whatever latex2mathml would
            # otherwise make of the name. An environment it defines is read with the environment's \begin.
            depth = tokens.expand()
            expanded = _expand_macro(token, tokens, _macros)
            if limit and text and not expand:
                node = Node(token="".join(tokens.expansion(expanded)))
            elif limit and not expand:
                # The macro is the whole argument, as \frac and \mathbf read it; one that expands to nothing is
                # still the argument, as {} is: \frac\A bc is \frac{}bc.
                whole = tokens.expansion(expanded)
                children = (
                    tuple(_walk(_Tokens(whole, depth, tokens.expansions), block=block, macros=_macros)) if whole else ()
                )
                node = children[0] if len(children) == 1 else Node(token=commands.BRACES, children=children)
            else:
                # Read in its place: an argument read with expand takes what it needs and leaves the rest after it.
                tokens.push(expanded, depth)
                continue
        elif (token == commands.RIGHT != terminator) or (token == commands.MIDDLE and terminator != commands.RIGHT):
            raise ExtraLeftOrMissingRightError
        elif token == commands.LEFT:
            delimiter = _next_token(tokens)
            children = tuple(
                _walk(tokens, terminator=commands.RIGHT, macros=_macros)
            )  # make \right as a child of \left
            if len(children) == 0 or children[-1].token != commands.RIGHT:
                raise ExtraLeftOrMissingRightError
            node = Node(token=token, children=children, delimiter=delimiter)
        elif token in commands.BIG or token in commands.BIG_OPEN_CLOSE:
            delimiter = _next_token(tokens)
            if delimiter in (terminator, commands.CLOSING_BRACE):
                raise NoAvailableTokensError  # the group or the walk ends where the delimiter should be
            # pdflatex gives the argument, a token or a group, to \left: a macro at its start is expanded, its own
            # arguments taken from the rest of the argument, the first token is the delimiter, "." if there is none,
            # and the rest is set after it in the same box.
            braced = delimiter == commands.OPENING_BRACE
            big_argument = _read_until_close_brace(tokens) if braced else [delimiter]
            reading = _Tokens(big_argument, tokens.depth, tokens.expansions)
            delimiter = next(reading, ".")
            big_expanded = False
            while delimiter in _macros:
                depth = reading.expand()
                reading.push(_expand_macro(delimiter, reading, _macros), depth)
                delimiter = next(reading, ".")
                big_expanded = True
            delimiter_depth = reading.depth
            big_rest = [(rest, reading.depth) for rest in reading]  # each with the depth it was read at
            if delimiter.startswith(".") and delimiter[1:].isdigit():  # the tokenizer reads .5 as one number
                delimiter, big_rest = ".", [(delimiter[1:], delimiter_depth), *big_rest]
            node = Node(token=token, text=delimiter)
            if big_rest and not braced and not big_expanded and (not limit or len(group) + 1 < limit):
                # pdflatex reads \big.5 as \big. 5: the digits follow the delimiter, outside its box.
                group.append(node)
                node = Node(token=big_rest[0][0])
            elif big_rest:
                rest_tokens = _Tokens((), tokens.depth, tokens.expansions)
                rest_tokens.put_back(big_rest)
                node = Node(token=commands.BRACES, children=(node, *_walk(rest_tokens, macros=_macros)))
        elif token == commands.OPENING_BRACE:
            children = tuple(_walk(tokens, terminator=commands.CLOSING_BRACE, macros=_macros, egroup=font_argument))
            if len(children) and children[-1].token == commands.CLOSING_BRACE:
                children = children[:-1]
            node = Node(token=commands.BRACES, children=children)
        elif token in (commands.SUBSCRIPT, commands.SUPERSCRIPT):
            # the left operand is empty at the start of a group, a cell or a row
            previous = Node(token="") if _at_cell_start(group) else group.pop()

            if token == previous.token == commands.SUBSCRIPT:
                raise DoubleSubscriptsError
            if (token == previous.token == commands.SUPERSCRIPT) and (
                previous.children is not None
                and len(previous.children) >= 2
                and previous.children[1].token != commands.PRIME
            ):
                raise DoubleSuperscriptsError

            modifier = None
            if previous.token in (commands.LIMITS, commands.NOLIMITS):
                modifier = previous.token
                if _at_cell_start(group):
                    raise LimitsMustFollowMathOperatorError
                previous = group.pop()
                # TODO: Complete list of operators
                if not previous.token.startswith("\\") or previous.token in commands.MATH_ALPHABETS:
                    raise LimitsMustFollowMathOperatorError
            elif block and previous.token in (commands.SUMMATION, commands.PRODUCT):
                # block summation and product should result in limited sub/sup
                modifier = commands.LIMITS

            if token == commands.SUBSCRIPT and previous.token == commands.SUPERSCRIPT and previous.children is not None:
                children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=True))
                node = Node(
                    token=commands.SUBSUP,
                    children=(previous.children[0], *children, previous.children[1]),
                    modifier=previous.modifier,
                )
            elif (
                token == commands.SUPERSCRIPT and previous.token == commands.SUBSCRIPT and previous.children is not None
            ):
                children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=True))
                node = Node(token=commands.SUBSUP, children=(*previous.children, *children), modifier=previous.modifier)
            elif (
                token == commands.SUPERSCRIPT
                and previous.token == commands.SUPERSCRIPT
                and previous.children is not None
                and previous.children[1].token == commands.PRIME
            ):
                # LaTeX's ' takes the ^ after it and the macro after that whole: x'^\A is x'^{ab}.
                children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))

                node = Node(
                    token=commands.SUPERSCRIPT,
                    children=(
                        previous.children[0],
                        Node(token=commands.BRACES, children=(previous.children[1], *children)),
                    ),
                    modifier=previous.modifier,
                )
            else:
                following = next(tokens, None)
                if following is None or following in CELL_ENDS:
                    raise MissingSuperScriptOrSubscriptError  # the formula, the cell or the row ends before it
                tokens.unread(following)
                # the ' of x_1'^\A takes the macro whole too
                after_prime = (
                    previous.token == commands.SUBSUP
                    and previous.children is not None
                    and previous.children[-1].token == commands.PRIME
                )
                children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=not after_prime))
                if previous.token in (commands.OVERBRACE, commands.UNDERBRACE):
                    modifier = previous.token
                node = Node(token=token, children=(previous, *children), modifier=modifier)
        elif token == commands.APOSTROPHE:
            # the left operand is empty at the start of a group, a cell or a row
            previous = Node(token="") if _at_cell_start(group) else group.pop()

            prev_is_super_with_children = (
                previous.token == commands.SUPERSCRIPT and previous.children is not None and len(previous.children) >= 2
            )
            prev_prime = previous.children[1] if prev_is_super_with_children and previous.children else None
            prev_is_prime_token = prev_prime is not None and (
                prev_prime.token in commands.PRIME_UPGRADE
                or prev_prime.token == commands.QPRIME
                or prev_prime.token == MULTIPRIMES
            )

            if prev_is_super_with_children and not prev_is_prime_token:
                raise DoubleSuperscriptsError

            if prev_is_prime_token and previous.children is not None and prev_prime is not None:
                if prev_prime.token in commands.PRIME_UPGRADE:
                    new_prime = Node(token=commands.PRIME_UPGRADE[prev_prime.token])
                elif prev_prime.token == commands.QPRIME:
                    new_prime = Node(token=MULTIPRIMES, text="5")
                else:
                    new_prime = Node(token=MULTIPRIMES, text=str(int(prev_prime.text or "0") + 1))
                node = Node(token=commands.SUPERSCRIPT, children=(previous.children[0], new_prime))
            elif previous.token == commands.SUBSCRIPT and previous.children is not None:
                node = Node(
                    token=commands.SUBSUP,
                    children=(*previous.children, Node(token=commands.PRIME)),
                    modifier=previous.modifier,
                )
            else:
                node = Node(token=commands.SUPERSCRIPT, children=(previous, Node(token=commands.PRIME)))
        elif token in commands.COMMANDS_WITH_TWO_PARAMETERS:
            children = _arguments(tokens, 2, terminator, _macros)
            if token in (commands.OVERSET, commands.STACKREL, commands.UNDERSET):
                children = children[::-1]
            node = Node(token=token, children=children)
        elif _takes_one_argument(token):
            # pdflatex reads the argument of the math class primitives, \widehat and \widetilde as ^ reads its
            # script, and of the others as \frac does.
            expand_argument = token in (
                commands.MATHBIN,
                commands.MATHCLOSE,
                commands.MATHINNER,
                commands.MATHOP,
                commands.MATHOPEN,
                commands.MATHORD,
                commands.MATHPUNCT,
                commands.MATHREL,
                commands.WIDEHAT,
                commands.WIDETILDE,
            )
            alphabet = token in commands.MATH_ALPHABETS
            if font_argument and alphabet:
                # \mathit\mathrm{d}: \mathrm is all of \mathit's argument and takes the \egroup after it.
                children = (Node(token=commands.BRACES, children=()),)
            else:
                children = tuple(
                    _walk(
                        tokens,
                        terminator=terminator,
                        limit=1,
                        macros=_macros,
                        expand=expand_argument,
                        font_argument=alphabet,
                        text=token == commands.UNDERBAR,
                    )
                )
            if token in commands.LOCAL_FONTS and children and children[-1].token == terminator:
                # The font command's argument ran into the } (or the \end) that closes its group.
                if not (egroup and alphabet and len(children) == 1):
                    raise NoAvailableTokensError
                # \mathbf{\mathrm}: that } is \mathbf's \egroup, which \mathrm takes as an empty argument.
                group.extend((Node(token=token, children=(Node(token=commands.BRACES, children=()),)), *children))
                break
            node = Node(token=token, children=children)
        elif token == commands.NOT and not limit:
            # Read as an argument, \not is one math character and negates nothing (the else branch below).
            following = next(tokens, None)
            if following is not None:
                tokens.unread(following)
                # \not is a symbol in LaTeX, so a macro after it expands in place: \not\A with \A as \in b is \not\in b
                operand = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=True))
            if following is None or not operand:
                node = Node(token=token)  # \not at the end of the formula, or of a macro's expansion that ends it
            else:
                next_node = operand[0]
                if next_node.token == terminator:
                    group.extend((Node(token=token), next_node))
                    break
                if next_node.token.startswith("\\"):
                    negated_symbol = r"\n" + next_node.token[1:]
                    symbol = convert_symbol(negated_symbol)
                    if symbol:
                        node = Node(token=negated_symbol)
                        group.append(node)
                        continue
                node = Node(token=token)
                group.extend((node, next_node))
                continue
        elif token in commands.EXTENSIBLE_ARROWS:
            # LaTeX looks for [ before it expands a macro: \xrightarrow\A with \A as [ is \xrightarrow{[}
            bracket = tokens.peek() == commands.OPENING_BRACKET
            children = _arguments(tokens, 1, terminator, _macros)
            if bracket:
                children = (
                    Node(
                        token=commands.BRACES,
                        children=tuple(_walk(tokens, terminator=commands.CLOSING_BRACKET, macros=_macros))[:-1],
                    ),
                    *tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros)),
                )
            node = Node(token=token, children=children)
        elif token in (commands.HSKIP, commands.HSPACE, commands.KERN, commands.MKERN, commands.MSKIP, commands.MSPACE):
            # \hskip, \kern, \mkern and \mskip are primitives, which expand a macro and read on: \def\A{1em x}\kern\A
            # is \kern1em x. \hspace and \mspace are macros, which take it whole.
            primitive = token in (commands.HSKIP, commands.KERN, commands.MKERN, commands.MSKIP)
            children = _arguments(tokens, 1, terminator, _macros, expand=primitive)
            node = Node(token=token, attributes={"width": _unwrap_token(children[0])})
        elif token in (commands.RAISE, commands.LOWER, commands.MOVELEFT, commands.MOVERIGHT):
            # primitives: the dimension and the box are read in place, as for \kern
            dim_children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=True))
            dim = _unwrap_token(dim_children[0]) if dim_children else "0"
            children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros, expand=True))
            if token == commands.RAISE:
                attributes = {"voffset": dim, "height": f"+{dim}", "depth": f"-{dim}"}
            elif token == commands.LOWER:
                attributes = {"voffset": f"-{dim}", "height": f"-{dim}", "depth": f"+{dim}"}
            elif token == commands.MOVELEFT:
                attributes = {"lspace": f"-{dim}"}
            else:
                attributes = {"lspace": dim}
            node = Node(token=token, children=children, attributes=attributes)
        elif token == commands.RULE:
            dims = []
            for _ in range(2):
                arg = _arguments(tokens, 1, terminator, _macros)[0]
                dims.append(_unwrap_token(arg))
            node = Node(token=token, attributes={"width": dims[0], "height": dims[1]})
        elif token == commands.SMASH:
            bracket = tokens.peek() == commands.OPENING_BRACKET
            children = _arguments(tokens, 1, terminator, _macros)
            attributes = {"height": "0px", "depth": "0px"}
            if bracket:
                opt = tuple(_walk(tokens, terminator=commands.CLOSING_BRACKET, macros=_macros))[:-1]
                if opt and opt[0].token == "b":
                    attributes = {"depth": "0px"}
                elif opt and opt[0].token == "t":
                    attributes = {"height": "0px"}
                children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            node = Node(token=token, children=children, attributes=attributes)
        elif token == commands.TEXTCOLOR:
            color = _next_token(tokens)
            children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            node = Node(token=commands.COLOR, children=children, attributes={"mathcolor": color})
        elif token in (commands.COLORBOX, commands.FCOLORBOX):
            arg_count = 3 if token == commands.FCOLORBOX else 2
            args = []
            for _ in range(arg_count):
                arg_node = _arguments(tokens, 1, terminator, _macros)[0]
                args.append("".join(c.token for c in arg_node.children) if arg_node.children else "")
            if token == commands.FCOLORBOX:
                attributes = {"mathbackground": args[1], "border-color": args[0]}
            else:
                attributes = {"mathbackground": args[0]}
            node = Node(token=token, text=args[-1], attributes=attributes)
        elif token == commands.COLOR:
            attributes = {"mathcolor": _next_token(tokens)}
            children = tuple(
                _walk(tokens, terminator=terminator, macros=_macros, stops=cell_stops, egroup=egroup, cells=cells)
            )
            sibling = None
            if len(children) and children[-1].token in (terminator, *cell_stops):
                children, sibling = children[:-1], children[-1]
            group.append(Node(token=token, children=children, attributes=attributes))
            if sibling is None or sibling.token == terminator or sibling.token in stops:
                group.extend(() if sibling is None else (sibling,))
                break
            node = sibling  # a boundary of the table whose body this walk reads: its next cell follows
        elif token in (commands.LEFTROOT, commands.UPROOT):
            # Consume the numeric argument but discard — MathML has no root index positioning
            tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            continue
        elif token == commands.MATHCHOICE:
            # a primitive: \def\A{}\mathchoice\A{a}{b}{c}{d} is \mathchoice{a}{b}{c}{d}
            choices = _arguments(tokens, 4, terminator, _macros, expand=True)
            # In block (display) mode use arg 0, in inline (text) mode use arg 1
            choice = choices[0] if block else choices[1]
            if choice.children:
                for child in choice.children:
                    group.append(child)
            else:
                group.append(choice)
            continue
        elif token in (commands.CLASS, commands.STYLE):
            attr_name = "class" if token == commands.CLASS else "style"
            attributes = {attr_name: _next_token(tokens)}
            next_node = _arguments(tokens, 1, terminator, _macros)[0]
            node = next_node._replace(attributes=attributes)
        elif token in (
            commands.CLAP,
            commands.EMPH,
            commands.FBOX,
            commands.HBOX,
            commands.LLAP,
            commands.MBOX,
            commands.MIDDLE,
            commands.RLAP,
            commands.TAG,
            commands.TAGSTAR,
            commands.TEXT,
            commands.TEXTBF,
            commands.TEXTIT,
            commands.TEXTMD,
            commands.TEXTNORMAL,
            commands.TEXTRM,
            commands.TEXTSF,
            commands.TEXTTT,
            commands.TEXTUP,
            commands.VERB,
        ):
            # amsmath sets the math in \text and the \text.. commands in the style around them, so a block formula's
            # display style is noted on the node for the converter.
            modifier = commands.DISPLAYSTYLE if block and token.startswith(commands.TEXT) else None
            node = Node(token=token, text=_next_token(tokens), modifier=modifier)
        elif token == commands.HREF:
            attributes = {"href": _next_token(tokens)}
            children = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            node = Node(token=token, children=children, attributes=attributes)
        elif token in (commands.OPERATORNAME, commands.OPERATORNAMEWITHLIMITS) and not limit:
            # The tokenizer folds \operatorname{name} into one token when the name is plain letters. Any other argument,
            # starred or not, is read here, unless \operatorname is itself another command's unbraced argument. There it
            # keeps its old reading: in {\tt \operatorname{2}} the walker reads \tt as a command with an argument, where
            # pdflatex reads a switch, and \tt would otherwise set the whole operator in monospace.
            argument = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            if token == commands.OPERATORNAME and argument == (Node(token="*"),):
                argument = tuple(_walk(tokens, terminator=terminator, limit=1, macros=_macros))
            if argument[-1].token == terminator:
                raise NoAvailableTokensError
            children = _in_operator_font(argument)
            node = children[0] if len(children) == 1 else Node(token=commands.BRACES, children=children)
        elif token in (
            commands.ABOVE,
            commands.ATOP,
            commands.ABOVEWITHDELIMS,
            commands.ATOPWITHDELIMS,
            commands.BRACE,
            commands.BRACK,
            commands.CHOOSE,
            commands.OVER,
        ):
            attributes = None
            delimiters = None

            if token == commands.ABOVEWITHDELIMS:
                delimiters = (_fraction_delimiter(tokens, _macros), _fraction_delimiter(tokens, _macros))
            elif token == commands.ATOPWITHDELIMS:
                attributes = {"linethickness": "0"}
                delimiters = (_fraction_delimiter(tokens, _macros), _fraction_delimiter(tokens, _macros))
            elif token == commands.BRACE:
                delimiters = ("{", "}")
            elif token == commands.BRACK:
                delimiters = ("[", "]")
            elif token == commands.CHOOSE:
                delimiters = ("(", ")")

            if token in (commands.ABOVE, commands.ABOVEWITHDELIMS):
                # a primitive, as \kern: \def\A{1pt x}a\above\A b is a\above1pt xb
                dimension_node = _arguments(tokens, 1, terminator, _macros, expand=True)[0]
                dimension = _unwrap_token(dimension_node)
                attributes = {"linethickness": dimension}
            elif token in (commands.ATOP, commands.BRACE, commands.BRACK, commands.CHOOSE):
                attributes = {"linethickness": "0"}

            denominator = tuple(
                _walk(tokens, terminator=terminator, macros=_macros, stops=cell_stops, egroup=egroup, cells=cells)
            )

            sibling = None
            if len(denominator) and denominator[-1].token in (terminator, *cell_stops):
                denominator, sibling = denominator[:-1], denominator[-1]
            start = _cell_start(group) if cells else 0
            numerator = group[start:]

            # an operand is empty when nothing comes before or after the command in its cell, as LaTeX reads it
            if len(denominator) == 0:
                if token in (commands.BRACE, commands.BRACK) or cells:
                    denominator = (Node(token=commands.BRACES, children=()),)
                else:
                    raise DenominatorNotFoundError
            if len(numerator) == 0:
                if token in (commands.BRACE, commands.BRACK) or cells:
                    numerator = [Node(token=commands.BRACES, children=())]
                else:
                    raise NumeratorNotFoundError
            if len(denominator) > 1:
                denominator = (Node(token=commands.BRACES, children=denominator),)

            if len(numerator) == 1:
                children = (*numerator, *denominator)
            else:
                children = (Node(token=commands.BRACES, children=tuple(numerator)), *denominator)
            frac = Node(token=commands.FRAC, children=children, attributes=attributes, delimiter=delimiters)
            group = [*group[:start], frac]
            if sibling is None or sibling.token == terminator or sibling.token in stops:
                group.extend(() if sibling is None else (sibling,))
                break
            node = sibling  # a boundary of the table whose body this walk reads: its next cell follows
        elif token == commands.SQRT:
            root_nodes = None
            # \sqrt\A with \A as [3] is \sqrt{[}3]: LaTeX looks for the [ of an index before it expands a macro
            bracket = tokens.peek() == commands.OPENING_BRACKET
            next_node = _arguments(tokens, 1, None, _macros, expand=True)[0]
            if bracket:
                root_nodes = tuple(_walk(tokens, terminator=commands.CLOSING_BRACKET, macros=_macros))[:-1]
                # after the index LaTeX's \sqrt is \root, which takes the macro whole: \sqrt[3]\A is \sqrt[3]{ab}
                next_node = _arguments(tokens, 1, None, _macros)[0]
                if len(root_nodes) > 1:
                    root_nodes = (Node(token=commands.BRACES, children=root_nodes),)

            if root_nodes:
                node = Node(token=commands.ROOT, children=(next_node, *root_nodes))
            else:
                node = Node(token=token, children=(next_node,))
        elif token == commands.ROOT:
            root_nodes = tuple(_walk(tokens, terminator=r"\of", macros=_macros))[:-1]
            next_node = _arguments(tokens, 1, None, _macros)[0]
            if len(root_nodes) > 1:
                root_nodes = (Node(token=commands.BRACES, children=root_nodes),)
            if root_nodes:
                node = Node(token=token, children=(next_node, *root_nodes))
            else:
                node = Node(token=token, children=(next_node, Node(token=commands.BRACES, children=())))
        elif token in commands.MATRICES:
            following = _next_token(tokens)
            if following == commands.OPENING_BRACE:
                # the braced argument is the table's body, as for \begin{matrix}; an empty one stays an empty group
                children = tuple(_walk(tokens, terminator=commands.CLOSING_BRACE, macros=_macros, cells=True))
                if len(children) and children[-1].token == commands.CLOSING_BRACE:
                    children = children[:-1]
                node = Node(token=token, children=children or (Node(token=commands.BRACES, children=()),), alignment="")
            else:
                tokens.unread(following)
                children = tuple(_walk(tokens, terminator=terminator, macros=_macros, egroup=egroup, cells=True))
                sibling = None
                if len(children) and children[-1].token == terminator:
                    children, sibling = children[:-1], children[-1]
                if len(children) == 1 and children[0].token == commands.BRACES and children[0].children:
                    children = children[0].children
                if sibling is not None:
                    group.extend([Node(token=token, children=children, alignment=""), sibling])
                    break
                node = Node(token=token, children=children, alignment="")
        elif token == commands.GENFRAC:
            # An empty argument means no delimiter, the default rule thickness or the current style.
            delimiters = (
                _genfrac_delimiter(tokens, terminator, _macros),
                _genfrac_delimiter(tokens, terminator, _macros),
            )
            attributes = _genfrac_thickness(tokens, terminator, _macros)
            (style_node,) = _genfrac_arguments(tokens, terminator, _macros, count=1)
            style = None if _is_empty_group(style_node) else _get_style(style_node)
            children = _genfrac_arguments(tokens, terminator, _macros)
            node = Node(token=token, children=children, delimiter=delimiters, attributes=attributes, modifier=style)
        elif token == commands.SIDESET:
            left, right, operator = _arguments(tokens, 3, terminator, _macros)
            left_token, left_children = _make_subsup(left)
            right_token, right_children = _make_subsup(right)
            attributes = {"movablelimits": "false"}
            node = Node(
                token=token,
                children=(
                    Node(
                        token=left_token,
                        children=(
                            Node(
                                token=commands.VPHANTOM,
                                children=(
                                    Node(token=operator.token, children=operator.children, attributes=attributes),
                                ),
                            ),
                            *left_children,
                        ),
                    ),
                    Node(
                        token=right_token,
                        children=(
                            Node(token=operator.token, children=operator.children, attributes=attributes),
                            *right_children,
                        ),
                    ),
                ),
            )
        elif token == commands.SKEW:
            # LaTeX's \skew{amount}{accent}{base} sets {\mkern h accent{\mkern-h{base}\mkern h}\mkern-h}, h being half
            # the amount: whatever in the accent waits for an argument, a macro's parameter too, takes the base group.
            skew_depth = tokens.depth
            width_node = _arguments(tokens, 1, terminator, _macros)[0]
            width = width_node.token
            if width == commands.BRACES:
                if width_node.children is None or len(width_node.children) == 0:
                    raise InvalidWidthError
                width = width_node.children[0].token
            if not width.isdigit():
                raise InvalidWidthError
            half = f"{0.0555 * int(width) / 2:.3f}em"
            kern = Node(token=commands.MKERN, attributes={"width": half})
            unkern = Node(token=commands.MKERN, attributes={"width": f"-{half}"})
            accent_tokens = _skew_argument(tokens, terminator)
            base_tokens = _skew_argument(tokens, terminator)
            # Each token of the arguments keeps the macro depth it was read at, so a macro that expands to a \skew
            # holding itself stops at the depth limit; what \skew adds is at the depth of \skew.
            opening = (commands.OPENING_BRACE, commands.MKERN, f"-{half}", commands.OPENING_BRACE)
            # the base's group, then the skew's
            closing = (commands.CLOSING_BRACE, commands.MKERN, half, commands.CLOSING_BRACE, commands.CLOSING_BRACE)
            skewed = [
                *((added, skew_depth) for added in (commands.MKERN, half)),
                *accent_tokens,
                *((added, skew_depth) for added in opening),
                *base_tokens,
                *((added, skew_depth) for added in closing),
            ]
            skew_tokens = _Tokens((), skew_depth, tokens.expansions)
            skew_tokens.put_back(skewed)
            # A macro in the accent with more parameters than the base group fills raises NoAvailableTokensError.
            nodes = _walk(skew_tokens, terminator=commands.CLOSING_BRACE, block=block, macros=_macros)
            ended = nodes[-1:] == [Node(token=commands.CLOSING_BRACE)] and next(skew_tokens, None) is None
            if not ended or not _holds(nodes, unkern):
                # Something in the accent wanted an argument after the base group, read the group as text, a color,
                # a delimiter or a dimension, or dropped it. TeX stops on each, as the group starts with \mkern.
                raise NoAvailableTokensError
            nodes = nodes[:-1]
            accent = _skewed_accent(nodes, kern, unkern)
            if accent is not None and (
                _takes_one_argument(accent.token)
                or accent.token in (commands.SMASH, commands.SQRT, *commands.EXTENSIBLE_ARROWS)
            ):
                node = Node(token=token, children=(accent,), attributes={"width": f"{0.0555 * int(width):.3f}em"})
            else:
                node = Node(token=commands.BRACES, children=(*nodes, unkern))
        elif token.startswith(commands.BEGIN + "{"):
            node = _get_environment_node(token, tokens, macros=_macros, block=block)
        elif token in (commands.NEWCOMMAND, commands.RENEWCOMMAND):
            _parse_newcommand(tokens, _macros)
            continue
        elif token in (commands.DEF, commands.GDEF):
            _parse_def(tokens, _macros)
            continue
        elif token == commands.DECLAREMATHOPERATOR:
            _parse_declare_math_operator(tokens, _macros)
            continue
        elif token == commands.NEWENVIRONMENT:
            _parse_newenvironment(tokens, _macros)
            continue
        else:
            node = Node(token=token)

        group.append(node)

        if limit and len(group) >= limit:
            break
    if not has_available_tokens:
        raise NoAvailableTokensError
    tokens.expansions.leave()
    return group


def _at_cell_start(group: list[Node]) -> bool:
    """Whether the group is empty or ends in a cell boundary, so that its current cell or row has nothing yet.

    Outside a table this holds too: pdflatex sets a script after a line break on an empty base.
    """
    return not group or group[-1].token in CELL_BOUNDARIES


def _cell_start(group: list[Node]) -> int:
    """The index in the group where its current cell or row begins: after the last cell boundary."""
    for index in range(len(group) - 1, -1, -1):
        if group[index].token in CELL_BOUNDARIES:
            return index + 1
    return 0


def _next_token(tokens: Iterator[str]) -> str:
    token = next(tokens, None)
    if token is None:
        raise NoAvailableTokensError
    return token


def _arguments(
    tokens: _Tokens,
    count: int,
    terminator: Optional[str],
    macros: Macros,
    expand: bool = False,
) -> tuple[Node, ...]:
    arguments = tuple(_walk(tokens, terminator=terminator, limit=count, macros=macros, expand=expand))
    if len(arguments) < count:
        raise NoAvailableTokensError
    return arguments


def _takes_one_argument(token: str) -> bool:
    return token in commands.COMMANDS_WITH_ONE_PARAMETER or (
        token.startswith(commands.MATH) and token not in commands.MATH_NON_FONT_COMMANDS
    )


def _skew_argument(tokens: _Tokens, terminator: Optional[str]) -> list[tuple[str, int]]:
    r"""An argument of \skew as TeX reads it: one token, or what a group holds without its braces, each token with
    its macro depth."""
    token = next(tokens, None)
    if token is None or token in (terminator, commands.CLOSING_BRACE, "&"):
        raise NoAvailableTokensError  # TeX stops at the end of the group, cell or formula
    if token != commands.OPENING_BRACE:
        return [(token, tokens.depth)]
    argument: list[tuple[str, int]] = []
    level = 1
    for token in tokens:
        if token == commands.OPENING_BRACE:
            level += 1
        elif token == commands.CLOSING_BRACE:
            level -= 1
            if level == 0:
                break
        argument.append((token, tokens.depth))
    return argument


def _holds(nodes: Iterable[Node], wanted: Node) -> bool:
    return any(node == wanted or _holds(node.children or (), wanted) for node in nodes)


def _skewed_accent(nodes: list[Node], kern: Node, unkern: Node) -> Optional[Node]:
    r"""The accent with the base as its children, when \skew's accent is one command that took the base group alone."""
    if len(nodes) == 2 and nodes[1].children is not None and len(nodes[1].children) == 1:
        group = nodes[1].children[0]
        if group.children is not None and len(group.children) == 3 and group.children[::2] == (unkern, kern):
            base = group.children[1]
            if base.token == commands.BRACES:
                return Node(token=nodes[1].token, children=base.children)
    return None


def _make_subsup(node: Node) -> tuple[str, tuple[Node, ...]]:
    if node.token != commands.BRACES:
        raise MissingSuperScriptOrSubscriptError
    if (
        node.children is not None
        and len(node.children) > 0
        and node.children[0].children is not None
        and 2 <= len(node.children[0].children) <= 3
        and node.children[0].token
        in (
            commands.SUBSUP,
            commands.SUBSCRIPT,
            commands.SUPERSCRIPT,
        )
    ):
        token = node.children[0].token
        children = node.children[0].children[1:]
        return token, children
    return "", ()


def _unwrap_token(node: Node) -> str:
    dimension = node.token
    if node.token == commands.BRACES and node.children is not None:
        if not node.children:
            raise InvalidWidthError
        dimension = node.children[0].token
    return dimension


def _genfrac_delimiter(tokens: _Tokens, terminator: Optional[str], macros: Macros) -> str:
    # pdflatex stops when the input ends, or the enclosing group or cell closes, before one of \genfrac's six arguments,
    # and at an argument that is not a delimiter. A braced argument holds one delimiter, or none, which is ".".
    delimiter = _delimiter(tokens, macros)
    if delimiter in (terminator, commands.CLOSING_BRACE, *CELL_ENDS):
        raise NoAvailableTokensError
    if delimiter == commands.OPENING_BRACE:
        braced = _read_until_close_brace(tokens)
        if not braced:
            return "."
        group = _Tokens(braced, tokens.depth, tokens.expansions)
        delimiter = _delimiter(group, macros)
        if next(group, None) is not None:
            raise InvalidDelimiterError
    if delimiter not in commands.TEX_DELIMITERS:
        raise InvalidDelimiterError
    return delimiter


def _genfrac_thickness(tokens: _Tokens, terminator: Optional[str], macros: Macros) -> Optional[dict[str, str]]:
    # \genfrac's third argument. amsmath tests it for emptiness before expanding it, so an empty one is the default
    # rule thickness, and any other is a dimension that pdflatex reads from its expansion: a macro that expands to
    # nothing, as in \def\A{}\genfrac()\A{1}ab, stops it with "Missing number".
    token = _next_token(tokens)
    if token in (terminator, commands.CLOSING_BRACE, *CELL_ENDS):
        raise NoAvailableTokensError
    argument = _read_until_close_brace(tokens) if token == commands.OPENING_BRACE else [token]
    if not argument:
        return None
    dimension = _walk(_Tokens(argument, tokens.depth, tokens.expansions), macros=macros)
    if not dimension:
        raise InvalidWidthError
    return {"linethickness": _unwrap_token(dimension[0])}


def _genfrac_arguments(tokens: _Tokens, terminator: Optional[str], macros: Macros, count: int = 2) -> tuple[Node, ...]:
    # Reads count of \genfrac's arguments, and stops where _genfrac_delimiter does.
    arguments = _arguments(tokens, count, terminator, macros)
    if any(argument.token in (terminator, commands.CLOSING_BRACE) for argument in arguments):
        raise NoAvailableTokensError
    return arguments


def _is_empty_group(node: Node) -> bool:
    return node.token == commands.BRACES and not node.children


def _get_style(node: Node) -> str:
    style = node.token
    if node.token == commands.BRACES and node.children:
        style = node.children[0].token
    if style == "0":
        return commands.DISPLAYSTYLE
    if style == "1":
        return commands.TEXTSTYLE
    if style == "2":
        return commands.SCRIPTSTYLE
    if style == "3":
        return commands.SCRIPTSCRIPTSTYLE
    raise InvalidStyleForGenfracError


_OPERATOR_FONT_GROUPS = (commands.BRACES, commands.SUBSCRIPT, commands.SUPERSCRIPT, commands.SUBSUP)


def _is_operator_letter(token: str) -> bool:
    if len(token) == 1 and token.isascii() and token.isalpha():
        return True
    symbol = convert_symbol(token)
    return symbol is not None and 0x391 <= int(symbol, 16) <= 0x3A9


def _in_operator_font(nodes: tuple[Node, ...]) -> tuple[Node, ...]:
    r"""
    Sets the letters of an \operatorname argument in the operator font, upright roman, as pdflatex does.

    The font reaches the Latin and the capital Greek letters, which MathML would set in italic, and not the small Greek
    ones, which keep the math italic: pdflatex sets \operatorname{x\Delta\alpha} as cmr x, cmr Delta and cmm alpha. A
    font command or a switch sets its own font (\mit included, which pdflatex reads as a switch), and the letters inside
    other commands are left as they are.
    """
    result: list[Node] = []
    for index, node in enumerate(nodes):
        if node.token in commands.GLOBAL_FONTS or node.token == commands.MIT:
            return (*result, *nodes[index:])
        if node.children is None and _is_operator_letter(node.token):
            node = Node(token=commands.MATHRM, children=(node,))
        elif node.children is not None and node.token in _OPERATOR_FONT_GROUPS:
            node = node._replace(children=_in_operator_font(node.children))
        result.append(node)
    return tuple(result)


def _get_environment_node(
    token: str,
    tokens: _Tokens,
    macros: Optional[Macros] = None,
    block: bool = False,
) -> Node:
    _macros = {} if macros is None else macros
    start_index = token.index("{") + 1
    environment = token[start_index:-1]
    env_key = f"\\begin{{{environment}}}"
    if env_key in _macros:
        depth = tokens.expand()
        begin_body, nargs = _macros[env_key].body, _macros[env_key].nargs
        end_body = _macros[f"\\end{{{environment}}}"].body
        args: list[list[str]] = []
        for _ in range(nargs):
            args.append(_consume_brace_arg(tokens))
        terminator = rf"{commands.END}{{{environment}}}"
        raw_tokens: list[str] = []
        found_end = False
        for t in tokens:
            if t == terminator:
                found_end = True
                break
            raw_tokens.append(t)
        if not found_end:
            raise MissingEndError
        begin_expanded = tokens.expansion(_substitute_params(begin_body, args))
        end_expanded = tokens.expansion(_substitute_params(end_body, args))
        expanded = [*begin_expanded, *raw_tokens, *end_expanded]
        result = _walk(_Tokens(expanded, depth, tokens.expansions), macros=_macros, block=block)
        if len(result) == 1:
            return result[0]
        return Node(token=commands.BRACES, children=tuple(result))
    terminator = rf"{commands.END}{{{environment}}}"
    # The options are read before the body, so that the first cell does not take them in as an operand. They are
    # looked for before any macro expands, as for \sqrt: a macro that expands to [r] is not the option.
    alignment = ""
    following = next(tokens, None)
    if environment == "array" and following == commands.OPENING_BRACKET:
        _read_option(tokens, _macros)  # the array's vertical position ([t], [b] or [c]) is read and left out
        following = next(tokens, None)
    if following == commands.OPENING_BRACKET:
        option = _read_option(tokens, _macros)
        if any(node.token not in "lcr|" for node in option):
            raise InvalidAlignmentError
        alignment, following = "".join(node.token for node in option), next(tokens, None)
    elif following == commands.OPENING_BRACE and environment in ("array", "subarray"):
        # the group is the column specification, whatever it holds; its l, c, r and | give the alignment
        specification = _walk(tokens, terminator=commands.CLOSING_BRACE, macros=_macros)
        alignment = "".join(node.token for node in specification if node.token in ("l", "c", "r", "|"))
        following = next(tokens, None)
    if following is None:
        raise MissingEndError
    tokens.unread(following)
    table = rf"\{environment}" in commands.MATRICES  # the environments written as a table, with a cell per &
    children = tuple(_walk(tokens, terminator=terminator, macros=_macros, block=block, cells=table))
    if len(children) and children[-1].token != terminator:
        raise MissingEndError
    return Node(token=rf"\{environment}", children=children[:-1], alignment=alignment)


def _read_option(tokens: _Tokens, macros: Macros) -> tuple[Node, ...]:
    """Walk an optional argument after its [, up to its ]."""
    option = tuple(_walk(tokens, terminator=commands.CLOSING_BRACKET, macros=macros))
    if not option or option[-1].token != commands.CLOSING_BRACKET:
        raise InvalidAlignmentError  # the option is never closed
    return option[:-1]


def _consume_brace_arg(tokens: Iterator[str]) -> list[str]:
    token = _next_token(tokens)
    if token == "{":
        return _read_until_close_brace(tokens)
    return [token]


def _parse_optional_int(tokens: Iterator[str]) -> tuple[int, str]:
    peek = _next_token(tokens)
    if peek != "[":
        return 0, peek
    nargs_str = ""
    for t in tokens:
        if t == "]":
            break
        nargs_str += t
    try:
        nargs = int(nargs_str)
    except ValueError as error:
        raise InvalidNumberOfArgumentsError from error
    return nargs, _next_token(tokens)


def _parse_newcommand(tokens: Iterator[str], macros: Macros) -> None:
    name_tokens = _consume_brace_arg(tokens)
    if name_tokens == ["*"]:  # \newcommand* and \renewcommand*: the star bars \par from the arguments
        name_tokens = _consume_brace_arg(tokens)
    name = "".join(name_tokens)
    nargs, peek = _parse_optional_int(tokens)
    default = None
    if peek == "[":
        default = _delimited(_Arguments(tokens), ["]"], commands.NEWCOMMAND)
        peek = _next_token(tokens)
    if peek == "{":
        body = _read_until_close_brace(tokens)
    else:
        body = [peek]
    macros[name] = Macro(body, nargs, default=default)


def _read_until_close_brace(tokens: Iterator[str]) -> list[str]:
    depth = 1
    content: list[str] = []
    for t in tokens:
        if t == "{":
            depth += 1
            content.append(t)
        elif t == "}":
            depth -= 1
            if depth == 0:
                return content
            content.append(t)
        else:
            content.append(t)
    return content


def _parse_newenvironment(tokens: Iterator[str], macros: Macros) -> None:
    name_tokens = _consume_brace_arg(tokens)
    name = "".join(name_tokens)
    nargs, peek = _parse_optional_int(tokens)
    if peek == "{":
        begin_body = _read_until_close_brace(tokens)
    else:
        begin_body = [peek]
    end_body = _consume_brace_arg(tokens)
    macros[f"\\begin{{{name}}}"] = Macro(begin_body, nargs)
    macros[f"\\end{{{name}}}"] = Macro(end_body, 0)


def _parse_def(tokens: Iterator[str], macros: Macros) -> None:
    """A \\def or \\gdef: the command's name, its parameter text up to the {, and its replacement text. A # just before
    the { delimits the last parameter by the {, which TeX puts back at the end of the replacement text."""
    name = _next_token(tokens)
    parameters: list[str] = []
    for token in tokens:
        if token == "{":
            break
        if token != "#":
            parameters.append(token)
            continue
        number = next(tokens, "")
        if number == "{":
            parameters.append("{")
            body = [*_read_until_close_brace(tokens), "{"]
            macros[name] = Macro(body, sum(map(_is_parameter, parameters)), tuple(parameters))
            return
        # A parameter is # and one digit: in \\def\\f#12{...} the 2 delimits #1.
        parameters.append("#" + number[:1])
        parameters.extend(tokenize(number[1:]))
    body = _read_until_close_brace(tokens)
    macros[name] = Macro(body, sum(map(_is_parameter, parameters)), tuple(parameters))


def _is_parameter(token: str) -> bool:
    return len(token) == 2 and token[0] == "#" and token[1] in "123456789"


def _parse_declare_math_operator(tokens: Iterator[str], macros: Macros) -> None:
    name_tokens = _consume_brace_arg(tokens)
    name = "".join(name_tokens)
    text_tokens = _consume_brace_arg(tokens)
    text = "".join(text_tokens)
    macros[name] = Macro([rf"\operatorname{{{text}}}"], 0)


def _substitute_params(body: list[str], args: list[list[str]]) -> Iterator[str]:
    """Yield the body with each #n replaced by argument n, one token at a time, so that _Tokens.expansion can stop
    a substitution that makes too many tokens before it is complete."""
    body_iter = iter(body)
    for tok in body_iter:
        if tok == "#" and args:
            param_num = next(body_iter, "")
            if param_num.isdigit() and 1 <= int(param_num) <= len(args):
                yield from args[int(param_num) - 1]
            else:
                yield tok
                if param_num:
                    yield param_num
        else:
            yield tok


def _expand_macro(token: str, tokens: _Tokens, macros: Macros) -> Iterator[str]:
    """The command's replacement text, its arguments read from the tokens after it as TeX reads them. What is left
    of a token an argument ended inside is put back, to be read after the replacement text."""
    macro = macros[token]
    reader = _Arguments(tokens)
    if macro.default is not None:
        # The first argument is the text in brackets after the command, as LaTeX reads it, or else the default.
        optional = _delimited(reader, ["]"], token) if reader.bracket() else macro.default
        args = [optional, *(_undelimited(reader) for _ in range(macro.nargs - 1))]
    else:
        prefix, delimiters = _parameter_text(macro.parameters or tuple(f"#{n}" for n in range(1, macro.nargs + 1)))
        for expected in prefix:
            if reader.next()[0] != expected:
                raise UseDoesNotMatchDefinitionError(f"Use of {token} doesn't match its definition")
        args = [_delimited(reader, delimiter, token) if delimiter else _undelimited(reader) for delimiter in delimiters]
    tokens.put_back((left, tokens.depth) for left in reader.rest())
    return _substitute_params(macro.body, args)


def _delimiter(tokens: _Tokens, macros: Macros) -> str:
    """A fraction's delimiter, read as TeX reads one: a macro is expanded in place, under the stream's limits on
    depth and expansions, and the first token of its expansion is the delimiter; the rest is read after it."""
    token = _next_token(tokens)
    while token in macros:
        depth = tokens.expand()
        tokens.push(_expand_macro(token, tokens, macros), depth)
        token = _next_token(tokens)
    if token.startswith(".") and token[1:].isdigit():  # the tokenizer reads ".5" as one number
        tokens.unread(token[1:])
        token = "."
    return token


def _fraction_delimiter(tokens: _Tokens, macros: Macros) -> str:
    # pdflatex stops at a token that is not a delimiter with "Missing delimiter (. inserted)".
    delimiter = _delimiter(tokens, macros)
    if delimiter not in commands.TEX_DELIMITERS:
        raise InvalidDelimiterError
    return delimiter


def _parameter_text(parameters: tuple[str, ...]) -> tuple[list[str], list[list[str]]]:
    """The tokens before a command's first parameter, which its use must repeat, and the delimiter of each of its
    parameters, empty for one that is undelimited."""
    prefix: list[str] = []
    delimiters: list[list[str]] = []
    for token in parameters:
        if _is_parameter(token):
            delimiters.append([])
        elif delimiters:
            delimiters[-1].append(token)
        else:
            prefix.append(token)
    return prefix, delimiters


class _Arguments:
    """The tokens after a command, read for its arguments as TeX reads them: a number or a dimension one character at
    a time, so that an argument can end inside one, as \\f 12 gives \\f the 1 and leaves the 2 after it.

    Each piece read comes with the token it was split from, numbered from 1 (0 for a token read whole), so that the
    pieces of one token that stay together in an argument are joined again."""

    def __init__(self, tokens: Iterator[str]) -> None:
        self._tokens = tokens
        self._left = ""
        self._split = 0
        self._back: Optional[tuple[str, int]] = None

    def next(self) -> tuple[str, int]:
        if self._back is not None:
            piece, self._back = self._back, None
            return piece
        if self._left:
            character, self._left = self._left[0], self._left[1:]
            return character, self._split
        token = next(self._tokens, None)
        if token is None:
            raise NoAvailableTokensError
        if token.lstrip("-")[:1] in tuple("0123456789."):
            self._split += 1
            self._left = token[1:]
            return token[0], self._split
        return token, 0

    def bracket(self) -> bool:
        """Whether an opening bracket comes next, as LaTeX looks for an optional argument; it is read, and any other
        piece is left to be read next. The end of the formula is no bracket."""
        try:
            piece = self.next()
        except NoAvailableTokensError:
            return False
        if piece[0] == "[":
            return True
        self._back = piece
        return False

    def rest(self) -> list[str]:
        """What is left of the token last split, after a piece left to be read, as tokens."""
        if self._back is None:
            return list(tokenize(self._left))
        return _joined([self._back, *((character, self._split) for character in self._left)])


def _joined(pieces: list[tuple[str, int]]) -> list[str]:
    """The tokens of an argument read in pieces, the pieces of one token joined again."""
    tokens: list[str] = []
    for split, run in groupby(pieces, key=lambda piece: piece[1]):
        texts = [text for text, _ in run]
        tokens.extend(tokenize("".join(texts)) if split else texts)
    return tokens


def _undelimited(reader: _Arguments) -> list[str]:
    """An undelimited argument: the next token, or the group it opens without its braces."""
    piece = reader.next()
    if piece[0] != "{":
        return _joined([piece])
    pieces: list[tuple[str, int]] = []
    depth = 1
    while True:
        piece = reader.next()
        depth += (piece[0] == "{") - (piece[0] == "}")
        if depth == 0:
            return _joined(pieces)
        pieces.append(piece)


def _delimited(reader: _Arguments, delimiter: list[str], name: str) -> list[str]:
    """A delimited argument: the fewest tokens, balanced in braces, that the delimiter follows. An argument that is
    one group loses its braces."""
    pieces: list[tuple[str, int]] = []
    depth = 0
    while True:
        piece = reader.next()
        pieces.append(piece)
        if depth == 0 and [text for text, _ in pieces[-len(delimiter) :]] == delimiter:
            argument = pieces[: -len(delimiter)]
            if argument and argument[0][0] == "{":
                depths = accumulate((text == "{") - (text == "}") for text, _ in argument)
                if next(index for index, at in enumerate(depths) if at == 0) == len(argument) - 1:
                    argument = argument[1:-1]
            return _joined(argument)
        depth += (piece[0] == "{") - (piece[0] == "}")
        if depth < 0:
            raise ArgumentHasExtraCloseBraceError(f"Argument of {name} has an extra }}")
