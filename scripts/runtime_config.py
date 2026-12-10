"""Configuration of the Google GenAI experiment."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_settings():
    return json.loads((ROOT / "reports/current_experiment.json").read_text(encoding="utf-8"))
