#!/usr/bin/env python3
"""Handwritten Digit Recognition — web UI (Flask).

Thin routes only: each handler parses and validates its HTTP input,
calls one service function from :mod:`digits`, then renders a page or
redirects. All rules (bitmaps, nearest-prototype prediction,
training) live in ``digits.py``; nothing about digits is decided
here.

Run it with:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
The command-line app still works: python3 digits.py --help
"""

from __future__ import annotations

import os
import sys

from flask import Flask, flash, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import digits

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-key")

APP_NAME = "Handwritten Digit Recognition"
APP_TAGLINE = "Train a model to recognize handwritten numerical digits"


@app.context_processor
def inject_globals() -> dict:
    """Make the app name and tagline available to every template."""
    return {"app_name": APP_NAME, "app_tagline": APP_TAGLINE}


def _grid_bits() -> str:
    """Read the 7x5 checkbox grid from the form into a bit string."""
    bits = []
    for i in range(digits.CELLS):
        bits.append("1" if request.form.get(f"cell-{i}") == "1" else "0")
    return "".join(bits)


@app.route("/")
def index() -> str:
    """Dashboard: stats, drawing grid, prototypes, user examples."""
    stats = digits.model_stats()
    evaluation = digits.evaluate(digits.load_examples())
    examples = digits.list_examples()
    return render_template("index.html", stats=stats,
                           evaluation=evaluation, examples=examples,
                           prototypes=digits.PROTOTYPES,
                           result=None, bits="0" * digits.CELLS,
                           rows=digits.ROWS, cols=digits.COLS)


@app.route("/predict", methods=["POST"])
def predict() -> str:
    """Predict the digit in the submitted grid and show the ranking."""
    bits = _grid_bits()
    try:
        result = digits.predict(bits, digits.load_examples())
    except digits.DigitError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    stats = digits.model_stats()
    evaluation = digits.evaluate(digits.load_examples())
    examples = digits.list_examples()
    return render_template("index.html", stats=stats,
                           evaluation=evaluation, examples=examples,
                           prototypes=digits.PROTOTYPES,
                           result=result, bits=bits,
                           rows=digits.ROWS, cols=digits.COLS)


@app.route("/train", methods=["POST"])
def train() -> str:
    """Add the submitted grid as a labelled training example."""
    try:
        label = int(request.form.get("label", ""))
        example = digits.add_example(label, _grid_bits())
    except (digits.DigitError, ValueError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Saved training example [{example['id']}] labelled "
          f"{example['label']}.", "success")
    return redirect(url_for("index"))


@app.route("/delete/<int:example_id>", methods=["POST"])
def delete(example_id: int) -> str:
    """Delete a user example, then go back."""
    try:
        item = digits.delete_example(example_id)
    except digits.DigitError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Deleted example [{item['id']}] labelled {item['label']}.",
          "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port)
