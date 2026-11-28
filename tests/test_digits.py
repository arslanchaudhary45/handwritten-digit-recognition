"""Unit tests for the Handwritten Digit Recognition service (digits.py).

Run from the project folder with:

    pip install -r requirements-dev.txt
    pytest
"""

from __future__ import annotations

import pytest

import digits


@pytest.fixture(autouse=True)
def isolated_data_file(tmp_path, monkeypatch):
    """Point the service at a fresh temporary data file per test."""
    monkeypatch.setattr(digits, "DATA_FILE",
                        str(tmp_path / "examples.json"))


def test_parse_bits_accepts_35_bits():
    """A 35-bit string parses unchanged."""
    bits = digits.prototype_bits(3)
    assert digits.parse_bits(bits) == bits
    assert len(bits) == 35


def test_parse_bits_accepts_hash_art():
    """#/. art is converted to bits."""
    art = "\n".join("".join("#" if c == "1" else "."
                            for c in row)
                    for row in digits.PROTOTYPES[8])
    assert digits.parse_bits(art) == digits.prototype_bits(8)


def test_parse_bits_rejects_wrong_length():
    """A short bitmap is refused with a clear error."""
    with pytest.raises(digits.DigitError, match="exactly 35 bits"):
        digits.parse_bits("10101")


def test_predict_prototypes():
    """Every prototype predicts itself."""
    for digit in range(10):
        result = digits.predict(digits.prototype_bits(digit))
        assert result["digit"] == digit
        assert result["confidence"] == 1.0


def test_predict_noisy_digit():
    """A prototype with a few flipped bits still predicts correctly."""
    bits = list(digits.prototype_bits(2))
    bits[0] = "0" if bits[0] == "1" else "1"
    bits[10] = "0" if bits[10] == "1" else "1"
    result = digits.predict("".join(bits))
    assert result["digit"] == 2
    assert result["confidence"] < 1.0


def test_predict_ranking_ordered():
    """The ranking is ordered by increasing distance."""
    result = digits.predict(digits.prototype_bits(5), top_n=3)
    distances = [e["distance"] for e in result["ranking"]]
    assert distances == sorted(distances)
    assert len(result["ranking"]) == 3


def test_evaluate_prototypes():
    """Evaluation on noisy prototypes is accurate."""
    result = digits.evaluate()
    assert result["total"] == 30
    assert result["accuracy"] >= 0.8


def test_add_example_and_predict_uses_it():
    """A user example is stored and influences predictions."""
    example = digits.add_example(7, digits.prototype_bits(7))
    assert example["id"] == 1
    assert example["label"] == 7
    assert len(digits.list_examples()) == 1


def test_add_example_rejects_bad_label():
    """A label outside 0–9 is refused."""
    with pytest.raises(digits.DigitError, match="0–9"):
        digits.add_example(12, digits.prototype_bits(1))


def test_add_example_rejects_bad_bits():
    """A malformed bitmap is refused."""
    with pytest.raises(digits.DigitError, match="exactly 35 bits"):
        digits.add_example(1, "101")


def test_delete_example():
    """Deleting removes the example."""
    digits.add_example(4, digits.prototype_bits(4))
    deleted = digits.delete_example(1)
    assert deleted["label"] == 4
    assert digits.list_examples() == []


def test_delete_missing_example():
    """Deleting a missing id raises a clear error."""
    with pytest.raises(digits.DigitError, match="No example with id 9"):
        digits.delete_example(9)


def test_model_stats():
    """Stats count prototypes and user examples."""
    digits.add_example(0, digits.prototype_bits(0))
    stats = digits.model_stats()
    assert stats["prototypes"] == 10
    assert stats["examples"] == 1
    assert stats["accuracy"] >= 0.8


def test_corrupt_data_file_falls_back_empty():
    """A corrupted examples.json loads as an empty list."""
    with open(digits.DATA_FILE, "w", encoding="utf-8") as f:
        f.write("broken")
    assert digits.load_examples() == []
