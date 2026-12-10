"""Read Google credentials as literal data, without executing a settings file."""

import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def load_key(credentials_file=None):
    for name in KEY_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    path = Path(credentials_file) if credentials_file else ROOT / ".env"
    if not path.is_file():
        raise ValueError("Задайте GEMINI_API_KEY/GOOGLE_API_KEY или --credentials-file.")
    values = {}
    if path.suffix == ".py":
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in KEY_NAMES:
                        values[target.id] = ast.literal_eval(node.value)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, literal = line.removeprefix("export ").split("=", 1)
            literal = literal.strip()
            if len(literal) >= 2 and literal[0] == literal[-1] and literal[0] in ('"', "'"):
                literal = literal[1:-1]
            values[name.strip()] = literal
    for name in KEY_NAMES:
        value = values.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("В файле нет непустого GEMINI_API_KEY/GOOGLE_API_KEY.")
