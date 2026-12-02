from latex2mathml.tokenizer import tokenize


def test_tokenize_loop_yields_every_captured_group() -> None:
    assert list(tokenize("_2")) == ["_", "2"]
    assert list(tokenize("a_2b")) == ["a", "_", "2", "b"]
    assert list(tokenize("_2", skip_comments=False)) == ["_", "2"]
