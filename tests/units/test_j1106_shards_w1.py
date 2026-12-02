from latex2mathml.walker import CELL_BOUNDARIES, Node, _Tokens, _walk


def test_stops_matches_whole_token_only() -> None:
    # the stop as the entire token ends the walk
    assert _walk(_Tokens(["&", "x"]), stops=("&",)) == [Node(token="&")]
    # the stop with attached punctuation is an ordinary token and does not end it
    assert _walk(_Tokens(["&,", "x"]), stops=("&",)) == [Node(token="&,"), Node(token="x")]
    # a longer token that merely contains the stop does not end the walk
    assert _walk(_Tokens(["&&", "x"]), stops=("&",)) == [Node(token="&&"), Node(token="x")]
    # an ordinary token before a cell boundary is kept, and the boundary ends the walk
    assert _walk(_Tokens(["x", "&", "y"]), stops=CELL_BOUNDARIES) == [Node(token="x"), Node(token="&")]
