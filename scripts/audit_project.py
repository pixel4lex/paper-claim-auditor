"""Read-only evidence audit; optionally compare PDF extraction and the downloaded template."""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_submission import check
from scripts.provenance import file_hash, verify_run
from scripts.score import load_records, summarize_logs
from scripts.team_config import load_team
from src.paper_loader import load_paper, read_inputs


def audit(template=None, pdf=False):
    inputs = {r["instance_id"]: r for r in read_inputs("data/submission/inputs.jsonl")}
    reference = load_records("data/submission/final_annotations.jsonl")
    mapping = [
        json.loads(line)
        for line in Path("data/robustness/manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    variant_reference = {
        m["variant_instance_id"]: reference[m["source_instance_id"]] for m in mapping
    }
    members = load_team()
    manual = load_records("data/submission/manual.jsonl")
    team_records = []
    for member in members:
        owned = [iid for iid, row in inputs.items() if row["paper_id"] == member["paper_id"]]
        team_records.append(
            dict(
                member,
                claims=len(owned),
                original_manual_authors=sorted({manual[i]["annotator_id"] for i in owned}),
            )
        )
    result = {
        "team": team_records,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission": check(),
        "papers": {},
        "runs": {},
    }
    for pid in sorted({r["paper_id"] for r in inputs.values()}):
        paper = load_paper(next(r for r in inputs.values() if r["paper_id"] == pid))
        item = {
            "pages": paper["page_count"],
            "blocks": len(paper["blocks"]),
            "claims": sum(r["paper_id"] == pid for r in inputs.values()),
            "pdf_hash_matches": file_hash(paper["source_pdf"]) == paper["source_sha256"],
            "normalized_tables": dict(
                Counter(
                    b.get("label")
                    for b in paper["blocks"]
                    if b["kind"] == "table" and b.get("label")
                )
            ),
        }
        if pdf:
            import pymupdf

            saved = {(b["page"], b["text"]) for b in paper["blocks"]}
            expected = set()
            with pymupdf.open(paper["source_pdf"]) as doc:
                for number, page in enumerate(doc, 1):
                    expected.update(
                        (number, b[4].strip()) for b in page.get_text("blocks") if b[4].strip()
                    )
            item["missing_pdf_text_blocks"] = len(expected - saved)
            item["pdf_text_blocks"] = len(expected)
        result["papers"][pid] = item
    manifests = []
    jobs = [
        ("baseline", "data/submission/llm_raw.jsonl", "data/submission/inputs.jsonl", reference),
        ("agent", "data/submission/agent_raw.jsonl", "data/submission/inputs.jsonl", reference),
        (
            "agent",
            "data/robustness/original_predictions.jsonl",
            "data/robustness/originals.jsonl",
            reference,
        ),
        (
            "agent",
            "data/robustness/predictions.jsonl",
            "data/robustness/inputs.jsonl",
            variant_reference,
        ),
    ]
    for method, output, input_path, gold in jobs:
        manifest = verify_run(output, input_path)
        manifests.append(manifest)
        predictions = load_records(output)
        logs = summarize_logs(Path("logs") / Path(output).stem, predictions, gold, method)
        rows = {r["instance_id"]: r for r in read_inputs(input_path)}
        for iid, filename in logs["successful_logs"].items():
            trace = json.loads(Path(filename).read_text())
            if trace["paper"] != load_paper(rows[iid]):
                raise ValueError(f"{filename}: logged article differs from input")
            for key in ("method", "model", "base_url", "top_k", "max_chars"):
                if trace[key] != manifest[key]:
                    raise ValueError(f"{filename}: log/manifest mismatch: {key}")
        result["runs"][Path(output).stem] = {
            "answers": len(predictions),
            "successful_logs": len(logs["successful_logs"]),
            "recorded_attempts": logs["http_attempts"],
            "usage": logs["reported_usage"],
            "hashes_and_shown_evidence_verified": True,
            "source_version": "outputs/experiment_code",
        }
    result["all_runs_same_model_and_code"] = all(
        all(m[k] == manifests[0][k] for k in ("model", "base_url", "top_k", "max_chars", "code"))
        for m in manifests
    )
    result["robustness_originals_match_submission"] = all(
        row == inputs[row["instance_id"]] for row in read_inputs("data/robustness/originals.jsonl")
    )
    if template:
        template = Path(template)
        if not (template / "README.md").is_file():
            raise ValueError(f"Template not found: {template}")
        paths = sorted(
            str(p.relative_to(template))
            for p in template.rglob("*")
            if p.is_file() and p.name != ".gitkeep"
        )
        result["template"] = {
            "path": str(template),
            "expected_files": paths,
            "missing_files": [p for p in paths if not (ROOT / p).is_file()],
            "empty_python_files": [
                p for p in paths if p.endswith(".py") and not (template / p).read_text().strip()
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--pdf", action="store_true", help="Requires requirements-prep.txt")
    parser.add_argument("--output", type=Path, default=Path("reports/run_audit.json"))
    args = parser.parse_args()
    os.chdir(ROOT)
    result = audit(args.template, args.pdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Audit saved: {args.output}; submission ready: {result['submission']['ok']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
