from latex2mathml.tokenizer import tokenize


def test_tokenize_search_loop_iteration_counts() -> None:
    assert list(tokenize("")) == []
    assert list(tokenize("x")) == ["x"], "reason: fails if tokenize yields nothing for a single letter"
    assert list(tokenize("xy")) == ["x", "y"]
    assert list(tokenize("x y z")) == ["x", "y", "z"]
    assert list(tokenize("\\text{a}b")) == ["\\text", "a", "b"]
    assert list(tokenize("% only a comment")) == []
    assert list(tokenize("% only a comment", skip_comments=False)) == ["% only a comment"], (
        "reason: fails if skip_comments no longer decides whether the comment is yielded"
    )
