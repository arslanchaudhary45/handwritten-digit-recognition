#!/usr/bin/env python3
"""Handwritten Digit Recognition — train a model to recognize
handwritten numerical digits.

Architecture
------------
This module is the **service layer**: pure functions that own the
data and the rules (a nearest-prototype classifier over 7x5 pixel
grids). Each digit has a built-in prototype bitmap; the model
predicts the digit whose bitmap is closest by Hamming distance, and
users can add their own labelled examples, which are stored and
used alongside the prototypes. They raise :class:`DigitError` on
bad input instead of printing or exiting, so the command-line app
and the Flask web app (``app.py``) can both use them.

The ``cmd_*`` functions at the bottom are thin command-line wrappers.
``app.py`` does the same for HTTP requests.

User examples are stored in ``examples.json`` next to this file.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "examples.json")

ROWS, COLS = 7, 5
CELLS = ROWS * COLS

# Built-in prototype bitmaps, 7 rows of 5 bits each.
PROTOTYPES: dict[int, tuple[str, ...]] = {
    0: ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    1: ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    2: ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    3: ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    4: ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    5: ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    6: ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    7: ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    8: ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    9: ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


class DigitError(ValueError):
    """Raised when a digit operation is invalid (bad input, missing id)."""


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def load_examples() -> list[dict]:
    """Load user examples; empty list when missing or corrupted."""
    if not os.path.exists(DATA_FILE):
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"Warning: {DATA_FILE} is corrupted; starting with an "
              "empty list.", file=sys.stderr)
        return []
    return data if isinstance(data, list) else []


def save_examples(items: list[dict]) -> None:
    """Persist ``items`` to :data:`DATA_FILE` as indented JSON."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def next_id(items: list[dict]) -> int:
    """Return the next free example id."""
    return max((e["id"] for e in items), default=0) + 1


# ---------------------------------------------------------------------------
# Pure model (no I/O)
# ---------------------------------------------------------------------------

def parse_bits(value: str) -> str:
    """Normalize a bitmap string to 35 ``0``/``1`` characters.

    Accepts 35 characters of ``0``/``1`` (whitespace and newlines
    ignored), or ``#``/``.`` art. Raises :class:`DigitError` on
    anything else.
    """
    cleaned = "".join((value or "").split())
    if set(cleaned) <= {"#", "."}:
        cleaned = cleaned.replace("#", "1").replace(".", "0")
    if len(cleaned) != CELLS or set(cleaned) - {"0", "1"}:
        raise DigitError(
            f"Bitmap must be exactly {CELLS} bits (0/1) — got "
            f"{len(cleaned)} characters. Use 7 rows of 5, e.g. "
            f"'{''.join(PROTOTYPES[0])}'.")
    return cleaned


def bits_to_rows(bits: str) -> list[str]:
    """Split a 35-bit string into 7 rows of 5."""
    return [bits[i * COLS:(i + 1) * COLS] for i in range(ROWS)]


def render_bits(bits: str) -> str:
    """Render a bitmap as ``#``/``.`` art for the command line."""
    return "\n".join(row.replace("0", ".").replace("1", "#")
                     for row in bits_to_rows(bits))


def hamming(a: str, b: str) -> int:
    """Return the number of differing bits between two bitmaps."""
    return sum(1 for x, y in zip(a, b) if x != y)


def prototype_bits(digit: int) -> str:
    """Return the built-in prototype bitmap for ``digit``."""
    return "".join(PROTOTYPES[digit])


def all_training_data(examples: list[dict] | None = None) -> list[tuple[int, str]]:
    """Return ``[(label, bits)]``: prototypes plus user examples."""
    data = [(d, prototype_bits(d)) for d in sorted(PROTOTYPES)]
    for ex in examples or []:
        data.append((ex["label"], ex["bits"]))
    return data


def predict(bits: str, examples: list[dict] | None = None,
            top_n: int = 3) -> dict:
    """Predict the digit for ``bits`` by nearest bitmap.

    Returns ``{"digit", "confidence", "ranking": [{"digit",
    "distance", "confidence"}]}``. Confidence is ``1 - distance/35``.
    Raises :class:`DigitError` on a malformed bitmap.
    """
    bits = parse_bits(bits)
    if top_n < 1:
        raise DigitError("Number of ranked guesses must be at least 1.")
    scored = []
    for label, ref in all_training_data(examples):
        dist = hamming(bits, ref)
        scored.append({"digit": label, "distance": dist,
                       "confidence": round(1 - dist / CELLS, 3)})
    scored.sort(key=lambda s: (s["distance"], s["digit"]))
    # Keep the best entry per digit (a user example may beat the
    # prototype for the same digit).
    best: dict[int, dict] = {}
    for entry in scored:
        best.setdefault(entry["digit"], entry)
    ranking = sorted(best.values(), key=lambda s: s["distance"])[:top_n]
    top = ranking[0]
    return {"digit": top["digit"], "confidence": top["confidence"],
            "distance": top["distance"], "ranking": ranking}


def evaluate(examples: list[dict] | None = None) -> dict:
    """Evaluate the model on noisy copies of the prototypes.

    Each prototype is tested with 1, 2 and 3 bits flipped (30 test
    cases), predicting against the full prototype set plus user
    examples. This measures robustness to imperfect handwriting
    rather than trivial self-matching. Returns ``{"correct",
    "total", "accuracy", "mistakes": [...]}``.
    """
    examples = examples or []
    correct = 0
    total = 0
    mistakes: list[dict] = []
    for digit in sorted(PROTOTYPES):
        bits = prototype_bits(digit)
        for flips in ((3,), (0, 10), (1, 7, 20)):
            noisy = list(bits)
            for pos in flips:
                noisy[pos] = "0" if noisy[pos] == "1" else "1"
            total += 1
            predicted = predict("".join(noisy), examples)["digit"]
            if predicted == digit:
                correct += 1
            else:
                mistakes.append({"expected": digit,
                                 "predicted": predicted,
                                 "flips": len(flips)})
    return {"correct": correct, "total": total,
            "accuracy": round(correct / total, 3) if total else 0.0,
            "mistakes": mistakes}


# ---------------------------------------------------------------------------
# Service operations (user examples)
# ---------------------------------------------------------------------------

def add_example(label: int, bits: str) -> dict:
    """Store a labelled user example; return it."""
    if label not in PROTOTYPES:
        raise DigitError(f"Label must be a digit 0–9, got {label!r}.")
    bits = parse_bits(bits)
    items = load_examples()
    example = {"id": next_id(items), "label": label, "bits": bits,
               "created": date.today().isoformat()}
    items.append(example)
    save_examples(items)
    return example


def list_examples() -> list[dict]:
    """Return all user examples, newest first."""
    return sorted(load_examples(), key=lambda e: e["id"], reverse=True)


def delete_example(example_id: int) -> dict:
    """Delete a user example and return it; raises when missing."""
    items = load_examples()
    for item in items:
        if item["id"] == example_id:
            items.remove(item)
            save_examples(items)
            return item
    raise DigitError(f"No example with id {example_id}.")


def model_stats() -> dict[str, int | float]:
    """Return ``{"prototypes", "examples", "accuracy"}``."""
    examples = load_examples()
    result = evaluate(examples)
    return {"prototypes": len(PROTOTYPES), "examples": len(examples),
            "accuracy": result["accuracy"]}


# ---------------------------------------------------------------------------
# Command-line wrappers
# ---------------------------------------------------------------------------

def cmd_predict(args: argparse.Namespace) -> int:
    """Predict a digit from the CLI."""
    try:
        bits = args.bits
        if args.file:
            bits = args.file.read()
        result = predict(bits, load_examples(), args.top)
    except DigitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(render_bits(parse_bits(bits)))
    print(f"Predicted digit: {result['digit']} "
          f"(confidence {result['confidence']}, "
          f"distance {result['distance']}/{CELLS})")
    for entry in result["ranking"]:
        print(f"  {entry['digit']}: distance {entry['distance']}, "
              f"confidence {entry['confidence']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Add a labelled training example from the CLI."""
    try:
        example = add_example(args.label, args.bits)
    except DigitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved training example [{example['id']}] labelled "
          f"{example['label']}.")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate the model from the CLI."""
    result = evaluate(load_examples())
    print(f"Accuracy on prototypes: {result['correct']}/"
          f"{result['total']} ({result['accuracy']:.0%})")
    for m in result["mistakes"]:
        print(f"  Mistake: expected {m['expected']}, "
              f"predicted {m['predicted']}")
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    """List user examples from the CLI."""
    items = list_examples()
    if not items:
        print("No user examples yet — the model uses the 10 built-in "
              "prototypes only.")
        return 0
    for ex in items:
        print(f"[{ex['id']}] label {ex['label']} ({ex['created']})")
        print(render_bits(ex["bits"]))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a user example from the CLI."""
    try:
        item = delete_example(args.id)
    except DigitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Deleted example [{item['id']}] labelled {item['label']}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="digits.py",
        description="Handwritten Digit Recognition — nearest-prototype "
                    "classifier over 7x5 pixel grids.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Predict the digit in a bitmap.")
    group = p_pred.add_mutually_exclusive_group(required=True)
    group.add_argument("--bits", help="35-bit bitmap (0/1).")
    group.add_argument("--file", type=argparse.FileType("r"),
                       help="Read the bitmap from a file.")
    p_pred.add_argument("--top", type=int, default=3,
                        help="Ranked guesses to show (default: 3).")
    p_pred.set_defaults(func=cmd_predict)

    p_train = sub.add_parser("train", help="Add a labelled example.")
    p_train.add_argument("label", type=int, help="Digit 0–9.")
    p_train.add_argument("--bits", required=True,
                         help="35-bit bitmap (0/1).")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate on prototypes.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_ex = sub.add_parser("examples", help="List user examples.")
    p_ex.set_defaults(func=cmd_examples)

    p_del = sub.add_parser("delete", help="Delete a user example.")
    p_del.add_argument("id", type=int, help="Example id.")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the command-line app."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
