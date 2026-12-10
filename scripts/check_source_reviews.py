"""Validate team-confirmed source checks and their submitted annotation copies."""

import json
import math
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.provenance import file_hash
from scripts.score import load_records
from scripts.team_config import load_team
from src.paper_loader import load_paper, read_inputs


def check_source_reviews():
    inputs = {r["instance_id"]: r for r in read_inputs(ROOT / "data/submission/inputs.jsonl")}
    members = {m["paper_id"]: m for m in load_team()}
    schema = Draft202012Validator(
        json.loads((ROOT / "schemas/student_annotation.schema.json").read_text(encoding="utf-8"))
    )
    result = {
        "reviewer_kind": "participant",
        "time_status": "participant_reported_actual",
        "methods": {},
    }
    for name in ("llm", "agent"):
        method = f"{name}_corrected"
        rawpath = ROOT / f"data/submission/{name}_raw.jsonl"
        raw = load_records(rawpath)
        reviewed = load_records(ROOT / f"data/source_reviews/{method}.jsonl")
        submitted = load_records(ROOT / f"data/submission/{method}.jsonl")
        if any(set(records) != set(inputs) for records in (raw, reviewed, submitted)):
            raise ValueError(f"{name}: incomplete source checks or submission")
        verdict_changes = evidence_changes = 0
        total_minutes = 0
        for iid, row in reviewed.items():
            schema.validate(row)
            member = members[inputs[iid]["paper_id"]]
            if (
                row["reviewer_id"] != member["participant_id"]
                or row["annotator_id"] != member["participant_id"]
                or row["reviewer_name"] != member["full_name"]
                or row["reviewer_kind"] != "participant"
            ):
                raise ValueError(f"{iid}: wrong participant identity")
            if row["method"] != method or row.get("target_method", method) != method:
                raise ValueError(f"{iid}: invalid review method")
            minutes = row["human_minutes"]
            if (
                type(minutes) not in (int, float)
                or not math.isfinite(minutes)
                or minutes < 0
                or row.get("time_status") not in ("participant_reported_actual", "measured")
                or "estimated_human_minutes" in row
            ):
                raise ValueError(f"{iid}: actual human time required; estimates are not accepted")
            if row["review_status"] not in ("agreed", "resolved"):
                raise ValueError(f"{iid}: review is not confirmed")
            if row["raw_sha256"] != file_hash(rawpath):
                raise ValueError(f"{iid}: raw answers changed")
            if row["paper_sha256"] != file_hash(ROOT / inputs[iid]["article_path"]):
                raise ValueError(f"{iid}: source paper changed")
            by_id = {b["bid"]: b for b in load_paper(inputs[iid])["blocks"]}
            ids = row["supporting_eids"]
            if not set(ids) <= set(by_id):
                raise ValueError(f"{iid}: invalid evidence IDs")
            expected = [
                {"bid": bid, "page": by_id[bid]["page"], "text": by_id[bid]["text"]} for bid in ids
            ]
            if row["evidence"] != expected:
                raise ValueError(f"{iid}: source quotes differ from paper")
            # The source view and submitted copy must not silently diverge after review.
            if row != submitted[iid]:
                raise ValueError(f"{iid}: source/submission records differ")
            verdict_changed = row["verdict"] != raw[iid]["verdict"]
            evidence_changed = set(ids) != set(raw[iid]["predicted_eids"])
            rationale_changed = row["rationale"] != raw[iid]["rationale_short"]
            if (
                any((verdict_changed, evidence_changed, rationale_changed))
                and not row["changes_from_raw"]
            ):
                raise ValueError(f"{iid}: unrecorded correction")
            verdict_changes += verdict_changed
            evidence_changes += evidence_changed
            total_minutes += minutes
        result["methods"][name] = {
            "checked": len(reviewed),
            "verdict_changes": verdict_changes,
            "evidence_changes": evidence_changes,
            "total_human_minutes": total_minutes,
            "mean_human_minutes": total_minutes / len(reviewed),
        }
    return result


def main():
    result = check_source_reviews()
    output = ROOT / "reports/source_review_metrics.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
