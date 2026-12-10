"""Run Google experiments with a private key and resumable outputs.

Credentials stay in the environment or an ignored private file, never in outputs. Offline preparation never creates
synthetic predictions or human annotations in the submission directory.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.provenance import completed_run
from scripts.runtime_config import load_settings
from src.credentials import load_key
from src.llm import GOOGLE_BASE_URL, create_google_client, google_error


def preflight(base_url, key, model=None):
    """Check the selected model without generating a response."""
    if base_url.rstrip("/") != GOOGLE_BASE_URL:
        return {"ok": False, "kind": "unsupported_endpoint"}
    try:
        client = create_google_client(key, 20)
        try:
            client.models.get(model=model)
        except Exception as error:
            raise google_error(error) from None
        finally:
            client.close()
        return {
            "ok": True,
            "authentication": "accepted",
            "provider": "Google AI Studio",
            "model": model,
        }
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").replace(key, "[redacted]")
        return {
            "ok": False,
            "kind": "http_error",
            "http_status": error.code,
            "reason": detail[:1000],
        }
    except (URLError, OSError, ValueError, AttributeError, RuntimeError) as error:
        return {
            "ok": False,
            "kind": "preflight_failed",
            "reason": str(error).replace(key, "[redacted]"),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Check connectivity/authentication without LLM calls",
    )
    parser.add_argument("--only", choices=["all", "final", "robustness"], default="all")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    lock = load_settings()
    settings = {
        "model": lock["model"],
        "base_url": lock["base_url"],
        "provider": lock.get("provider"),
    }
    for command in [["scripts/check_frozen.py"], ["scripts/validate.py"]]:
        if subprocess.run([sys.executable, *command], check=False).returncode:
            return 1
    jobs = []
    if args.only in ("all", "final"):
        jobs.extend(
            [
                (
                    "baseline",
                    "data/submission/inputs.jsonl",
                    "data/submission/llm_raw.jsonl",
                ),
                (
                    "agent",
                    "data/submission/inputs.jsonl",
                    "data/submission/agent_raw.jsonl",
                ),
            ]
        )
    if args.only in ("all", "robustness"):
        jobs.extend(
            [
                (
                    "agent",
                    "data/robustness/originals.jsonl",
                    "data/robustness/original_predictions.jsonl",
                ),
                (
                    "agent",
                    "data/robustness/inputs.jsonl",
                    "data/robustness/predictions.jsonl",
                ),
            ]
        )
    if not args.preflight:
        jobs = [
            (method, inputs, output)
            for method, inputs, output in jobs
            if not completed_run(output, inputs, dict(lock, method=method))
        ]
        if not jobs:
            print("Все выбранные серии уже завершены и проверены. API не вызывается.")
            return 0
    status = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
        "credentials_available": False,
        "llm_requests_started": False,
        "status": "preflight",
    }
    status_path = ROOT / "reports/runtime_status.json"

    def save():
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")

    try:
        key = load_key(args.credentials_file)
    except (OSError, ValueError, SyntaxError) as error:
        status.update(status="credentials_missing", reason=str(error))
        save()
        print("Credentials unavailable; see reports/runtime_status.json.", file=sys.stderr)
        return 2
    status["credentials_available"] = True
    status["api"] = preflight(settings["base_url"], key, settings["model"])
    if not status["api"]["ok"]:
        status["status"] = "api_unavailable"
        save()
        print(
            "API preflight failed; see reports/runtime_status.json. No LLM calls started.",
            file=sys.stderr,
        )
        return 2
    status["status"] = "api_available"
    save()
    if args.preflight:
        print("API authentication accepted. No LLM calls made.")
        return 0

    if args.only in ("all", "robustness"):
        from scripts.score import load_records

        gold = load_records("data/submission/final_annotations.jsonl")
        manifest = [
            json.loads(line)
            for line in Path("data/robustness/manifest.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if len(manifest) < 16 or not all(
            m.get("semantic_equivalence_checked") is True
            and m.get("checked_by")
            and gold.get(m["source_instance_id"], {}).get("review_status") in ("agreed", "resolved")
            for m in manifest
        ):
            raise ValueError(
                "Robustness requires agreed gold labels and actual human equivalence confirmations."
            )
    env = dict(
        os.environ,
        GEMINI_API_KEY=key,
        LLM_MODEL=settings["model"],
        LLM_BASE_URL=settings["base_url"],
    )
    status["llm_requests_started"] = True
    status["status"] = "running"
    save()
    for method, inputs, output in jobs:
        command = [
            sys.executable,
            "run.py",
            "--method",
            method,
            "--input",
            inputs,
            "--output",
            output,
            "--resume",
            "--top-k",
            str(lock["top_k"]),
            "--max-chars",
            str(lock["max_chars"]),
        ]
        result = subprocess.run(command, env=env, check=False)
        if result.returncode:
            status.update(
                status="interrupted",
                interrupted_output=output,
                exit_code=result.returncode,
            )
            save()
            return result.returncode
    if args.only in ("all", "robustness"):
        from scripts.metrics_extra import robustness_metrics

        metrics = robustness_metrics(Path("data/robustness"), gold)
        Path("reports/robustness_results.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
        )
    status["status"] = "raw_experiments_complete_human_checks_pending"
    save()
    print(
        "Raw runs completed. Human corrections/time are still required; run scripts/build_report.py for current status."
    )
    return 0


if __name__ == "__main__":
    # Make the entry point work both as a script and as an imported module.
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
