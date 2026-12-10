"""Verify saved experiments against their actual source version and input files."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CODE = ROOT / "outputs/experiment_code"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_code(expected):
    """A refactor must not relabel old predictions as results of the new code."""
    required = {
        "run.py",
        "src/agent.py",
        "src/baseline.py",
        "src/retrieval.py",
        "src/verification.py",
        "src/paper_loader.py",
        "src/validation.py",
        "src/llm.py",
    }
    if not isinstance(expected, dict) or not required <= set(expected):
        raise ValueError("Incomplete experiment source manifest")
    current = all(
        (ROOT / name).is_file() and file_hash(ROOT / name) == sha for name, sha in expected.items()
    )
    if current:
        return "current"
    for name, sha in expected.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid code path: {name}")
        path = EXPERIMENT_CODE / relative
        if not path.is_file() or file_hash(path) != sha:
            raise ValueError(f"Experiment source mismatch: {name}")
    return "outputs/experiment_code"


def verify_run(output, inputs):
    output = Path(output)
    manifest = json.loads(output.with_suffix(".run.json").read_text(encoding="utf-8"))
    if file_hash(inputs) != manifest["input_sha256"]:
        raise ValueError(f"{output}: input hash differs from saved run")
    from src.paper_loader import read_inputs

    if set(manifest["articles"]) != {row["article_path"] for row in read_inputs(inputs)}:
        raise ValueError(f"{output}: incomplete article manifest")
    for name, sha in manifest["articles"].items():
        if file_hash(ROOT / name) != sha:
            raise ValueError(f"{output}: article hash differs: {name}")
    verify_code(manifest["code"])
    return manifest


def completed_run(output, inputs, settings):
    """Recognize a complete saved run without requesting credentials or spending tokens."""
    from scripts.score import load_records
    from src.paper_loader import load_paper, read_inputs
    from src.validation import validate_prediction

    output = Path(output)
    if not output.exists():
        return False
    rows = {row["instance_id"]: row for row in read_inputs(inputs)}
    predictions = load_records(output)
    if set(predictions) != set(rows):
        return False
    manifest = verify_run(output, inputs)
    for key in ("method", "model", "base_url", "top_k", "max_chars"):
        if manifest[key] != settings[key]:
            raise ValueError(f"{output}: settings differ: {key}; select a new output")
    for iid, prediction in predictions.items():
        validate_prediction(prediction, iid, [b["bid"] for b in load_paper(rows[iid])["blocks"]])
    return True
