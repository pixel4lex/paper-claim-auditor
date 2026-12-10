"""Run the saved experimental code in isolation, writing only to a new output path."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.provenance import EXPERIMENT_CODE, verify_run
from src.credentials import load_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/submission/agent_raw.jsonl"))
    parser.add_argument("--input", type=Path, default=Path("data/submission/inputs.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, default=Path("outputs/reproduction_logs"))
    args = parser.parse_args()
    os.chdir(ROOT)
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".run.json").exists():
        parser.error("Выберите новый путь вывода; сохранённые результаты не перезаписываются.")
    settings = verify_run(args.run, args.input)
    env = dict(os.environ, GEMINI_API_KEY=load_key())
    with tempfile.TemporaryDirectory(prefix="claim-experiment-") as folder:
        work = Path(folder)
        shutil.copy2(EXPERIMENT_CODE / "run.py", work / "run.py")
        shutil.copytree(
            EXPERIMENT_CODE / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__")
        )
        (work / "data").symlink_to(ROOT / "data", target_is_directory=True)
        command = [
            sys.executable,
            "run.py",
            "--method",
            settings["method"],
            "--input",
            str(args.input.resolve()),
            "--output",
            str(output),
            "--logs",
            str(args.logs.resolve()),
        ]
        for key in ("model", "base_url", "top_k", "max_chars"):
            command.extend(["--" + key.replace("_", "-"), str(settings[key])])
        return subprocess.run(command, cwd=work, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
