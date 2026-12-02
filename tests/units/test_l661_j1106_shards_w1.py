from xml.etree.ElementTree import Element, tostring

import pytest

from latex2mathml import commands
from latex2mathml.converter import Converter
from latex2mathml.walker import Node


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (
            Node(token=r"\mathord", attributes={"mathcolor": "red"}),
            b'<math><mi mathcolor="red" /></math>',
        ),
        (
            Node(token=r"\mathord"),
            b"<math><mi /></math>",
        ),
        (
            Node(token=commands.SKEW, attributes={"width": "0.1em", "mathcolor": "red"}),
            b'<math><mrow /><mspace width="-0.1em" /></math>',
        ),
    ],
)
def test_convert_command_merges_attributes_only_when_present_and_not_skew(node: Node, expected: bytes) -> None:
    parent = Element("math")
    Converter()._convert_command(node, parent)
    assert tostring(parent) == expected
