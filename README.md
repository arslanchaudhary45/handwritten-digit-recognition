# Handwritten Digit Recognition

Train a model to recognize handwritten numerical digits. Draw a
digit on a 7&times;5 pixel grid (or load a prototype) and the model
predicts it with a nearest-prototype classifier: the digit whose
built-in bitmap is closest by Hamming distance wins, with a ranked
list of guesses and confidence scores. Add your own labelled
drawings as training examples and the model learns from them.
Standard library only — no dataset downloads needed.

## Web app

```bash
cd handwritten-digit-recognition
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. The web app covers
everything the CLI does: draw and predict digits, add training
examples, view model accuracy and delete examples. Set the `PORT`
environment variable to run on a different port.

## Setup

```bash
cd handwritten-digit-recognition
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Requirements

- Python 3.12+
- Flask (for the web app only; see `requirements.txt`)

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests in `tests/` cover the service layer in `digits.py`:
bitmap parsing (bits and `#`/`.` art), prototype prediction, noisy
digits, ranking order, evaluation accuracy, training examples,
validation errors and corrupted data files.

## Architecture

- `digits.py` — the service layer: 10 built-in 7&times;5 prototype
  bitmaps, Hamming-distance prediction, evaluation on noisy
  prototype copies and user-example storage (typed functions, `DigitError` on bad
  input). The `cmd_*` functions at the bottom are thin command-line
  wrappers around it.
- `app.py` — the Flask web UI: thin routes that validate HTTP input
  and call the service. No model rules live in the routes.
- `templates/` + `static/` — the web pages and the shared design
  system (same layout, colors and components as the other projects).
- `examples.json` — the data file (created on first use).

## Command line

```bash
cd handwritten-digit-recognition
python3 digits.py --help
```

## Commands

### Predict a digit

```bash
python3 digits.py predict --bits 01110100011001110101110011000101110
python3 digits.py predict --file digit.txt --top 5
```

A bitmap is 35 bits: 7 rows of 5. `#`/`.` art works too.

### Train the model

```bash
python3 digits.py train 7 --bits 11111000010001000100010001000100010
```

### Evaluate and list examples

```bash
python3 digits.py evaluate
python3 digits.py examples
python3 digits.py delete 1
```

## Data

User training examples are saved in `examples.json` in this folder,
each with its label, 35-bit bitmap and creation date. The 10
built-in prototypes live in `digits.py` itself.
