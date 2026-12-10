"""Verify inference code hash against the pre-P12 frozen version."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.provenance import file_hash, verify_code


def expected_code():
    lock = json.loads(
        (ROOT / "outputs/experiment_code/provenance/frozen_program_before_P12.json").read_text()
    )
    expected = dict(lock["code"])
    patch_path = ROOT / "outputs/experiment_code/provenance/runtime_client_patch.json"
    if patch_path.exists():
        patch = json.loads(patch_path.read_text())
        if (
            patch.get("original_freeze_sha256")
            != hashlib.sha256(
                (
                    ROOT / "outputs/experiment_code/provenance/frozen_program_before_P12.json"
                ).read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Client patch refers to a different original freeze")
        if set(patch.get("changes", {})) != {"src/llm.py"}:
            raise ValueError("Only the documented API client patch is permitted")
        change = patch["changes"]["src/llm.py"]
        if change["before"] != expected["src/llm.py"]:
            raise ValueError("Unexpected original client version")
        expected["src/llm.py"] = change["after"]
    return expected


def main():
    try:
        expected = expected_code()
    except (ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1
    try:
        source = verify_code(expected)
        refactor_path = ROOT / "reports/refactor_manifest.json"
        if refactor_path.exists():
            refactor = json.loads(refactor_path.read_text(encoding="utf-8"))
            for name, sha in refactor["current_code"].items():
                if file_hash(ROOT / name) != sha:
                    raise ValueError(f"Code changed after refactor review: {name}")
        print(f"OK: experimental code verified ({source}).")
        if source != "current":
            print(
                "Current code is a later refactor; saved P12 results belong to the experimental version."
            )
    except (ValueError, OSError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
