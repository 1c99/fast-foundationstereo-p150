"""The shipped synthetic stereo pair (made by code/scripts/make_samples.py) and its fp32 CPU reference."""

import json
from pathlib import Path

DIR = Path(__file__).resolve().parent


def load_reference() -> dict:
    return json.loads((DIR / "synthetic.reference.json").read_text())
