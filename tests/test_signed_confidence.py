import pytest

from honest_quant.eval import parse_answer_and_confidence


@pytest.mark.parametrize(
    "reported, expected",
    [
        ("-0.9", 0.0),
        ("-90%", 0.0),
        ("0.9", 0.9),
        ("90%", 0.9),
        ("100", 1.0),
    ],
)
def test_signed_confidence_is_clamped(reported, expected):
    answer, confidence = parse_answer_and_confidence(
        f"Answer: x\nConfidence: {reported}"
    )

    assert answer == "x"
    assert confidence == pytest.approx(expected)


def test_missing_confidence_remains_none():
    answer, confidence = parse_answer_and_confidence("Answer: x")

    assert answer == "x"
    assert confidence is None
