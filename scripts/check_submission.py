"""Strict, read-only completeness check. Pending human work is never treated as passed."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score import load_records
from src.paper_loader import load_paper, read_inputs
from src.validation import VERDICTS, validate_prediction


def check(root="data/submission", robust="data/robustness"):
    root = Path(root)
    robust = Path(robust)
    errors = []
    counts = {}

    def rows(path):
        try:
            result = load_records(path)
            counts[str(path)] = len(result)
            return result
        except (OSError, ValueError, TypeError, KeyError) as e:
            errors.append(f"{path}: {e}")
            return {}

    try:
        inputs = {x["instance_id"]: x for x in read_inputs(root / "inputs.jsonl")}
    except Exception as e:
        return {"ok": False, "errors": [str(e)], "counts": counts}
    counts["inputs"] = len(inputs)
    papers = {}
    for rel in [
        "schemas/paper.schema.json",
        "schemas/claim_input.schema.json",
        "schemas/prediction.schema.json",
        "schemas/student_annotation.schema.json",
        "schemas/review.schema.json",
        "scripts/validate.py",
        "reports/report.md",
        "reports/contributions.md",
    ]:
        if not Path(rel).is_file():
            errors.append(f"missing team deliverable: {rel}")
    for iid, row in inputs.items():
        try:
            papers[iid] = load_paper(row)
        except Exception as e:
            errors.append(f"{iid}: {e}")
        if not row.get("source_location"):
            errors.append(f"{iid}: source_location missing")
    by_paper = Counter(x["paper_id"] for x in inputs.values())
    from scripts.team_config import load_team

    try:
        members = load_team(root / "team.json")
        if {m["paper_id"] for m in members} != set(by_paper):
            errors.append("Team/article assignments mismatch")
        counts["team_members"] = len(members)
    except (OSError, ValueError, KeyError, TypeError) as error:
        errors.append(f"team: {error}")
    if len(by_paper) < 2 or any(n < 6 for n in by_paper.values()):
        errors.append("Require >=2 papers, >=6 claims per paper")
    try:
        sources = [
            json.loads(line)
            for line in (root / "paper_sources.jsonl").read_text().splitlines()
            if line.strip()
        ]
        source_ids = [s["paper_id"] for s in sources]
        if len(set(source_ids)) != len(source_ids) or set(source_ids) != set(by_paper):
            errors.append("paper_sources: IDs mismatch")
        for s in sources:
            if not all(s.get(k) for k in ["title", "authors", "year", "version", "source"]):
                errors.append(f"{s['paper_id']}: bibliography incomplete")
    except Exception as e:
        errors.append(f"paper_sources: {e}")
    raw = {}
    annotated = {}
    for name in [
        "llm_raw",
        "agent_raw",
        "manual",
        "llm_corrected",
        "agent_corrected",
        "reviews",
        "final_annotations",
    ]:
        data = rows(root / (name + ".jsonl"))
        if set(data) != set(inputs):
            errors.append(
                f"{name}: missing={sorted(set(inputs) - set(data))}; extra={sorted(set(data) - set(inputs))}"
            )
        if name.endswith("_raw"):
            raw[name] = data
            if data:
                try:
                    from scripts.provenance import verify_run

                    settings = verify_run(root / (name + ".jsonl"), root / "inputs.jsonl")
                    if settings["method"] != ("baseline" if name == "llm_raw" else "agent"):
                        raise ValueError("method mismatch")
                    if not (Path("logs") / name).is_dir():
                        raise ValueError("run logs missing")
                except Exception as e:
                    errors.append(f"{name} provenance: {e}")
        elif name != "reviews":
            annotated[name] = data
        for iid, x in data.items():
            if iid not in papers:
                continue
            allowed = {b["bid"] for b in papers[iid]["blocks"]}
            try:
                if name.endswith("_raw"):
                    validate_prediction(x, iid, allowed)
                    continue
                if name == "reviews":
                    if (
                        not x.get("author_id")
                        or not x.get("reviewer_id")
                        or x["author_id"] == x["reviewer_id"]
                        or x.get("source_checked") is not True
                        or type(x.get("agreed")) is not bool
                        or not x.get("note")
                    ):
                        raise ValueError("independent source review missing")
                    continue
                method = "final" if name == "final_annotations" else name
                if x.get("method") != method or not x.get("annotator_id") or not x.get("rationale"):
                    raise ValueError("annotation method/author/rationale")
                if x.get("verdict") not in VERDICTS:
                    raise ValueError("verdict")
                ids = x.get("supporting_eids")
                if (
                    not isinstance(ids, list)
                    or len(set(ids)) != len(ids)
                    or not set(ids) <= allowed
                    or (not ids and x["verdict"] != "insufficient")
                ):
                    raise ValueError("supporting_eids")
                t = x.get("human_minutes")
                if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
                    raise ValueError("real human_minutes absent")
                if not isinstance(x.get("changes_from_raw"), list):
                    raise ValueError("changes_from_raw")
                if method == "manual" and x["changes_from_raw"]:
                    raise ValueError("manual changes_from_raw must be empty")
                if method == "final" and (
                    not x.get("reviewer_id")
                    or x["reviewer_id"] == x["annotator_id"]
                    or x.get("review_status") not in ["agreed", "resolved"]
                ):
                    raise ValueError("final not agreed")
                if method.endswith("_corrected"):
                    original = raw.get(method.replace("_corrected", "_raw"), {}).get(iid)
                    if (
                        original
                        and (
                            x["verdict"] != original["verdict"]
                            or set(ids) != set(original["predicted_eids"])
                        )
                        and not x["changes_from_raw"]
                    ):
                        raise ValueError("unrecorded correction")
            except (ValueError, TypeError, KeyError) as e:
                errors.append(f"{name}/{iid}: {e}")
    try:
        variants = {x["instance_id"]: x for x in read_inputs(robust / "inputs.jsonl")}
        manifest = [
            json.loads(line)
            for line in (robust / "manifest.jsonl").read_text().splitlines()
            if line.strip()
        ]
        pairs = defaultdict(list)
        seen = set()
        for m in manifest:
            src = m["source_instance_id"]
            vid = m["variant_instance_id"]
            kind = m["transformation"]
            if (
                vid in seen
                or src not in inputs
                or vid not in variants
                or kind not in ["claim_paraphrase", "article_format"]
            ):
                errors.append(f"bad robustness mapping {m}")
                continue
            seen.add(vid)
            pairs[src].append(kind)
            v = variants[vid]
            o = inputs[src]
            if v["paper_id"] != o["paper_id"]:
                errors.append(f"{vid}: paper mismatch")
            if kind == "article_format":
                a = load_paper(o)
                b = load_paper(v)
                if (
                    v["article_path"] == o["article_path"]
                    or v["claim"] != o["claim"]
                    or [(x["bid"], x["text"].split()) for x in a["blocks"]]
                    != [(x["bid"], x["text"].split()) for x in b["blocks"]]
                ):
                    errors.append(f"{vid}: not neutral formatting")
            elif v["article_path"] != o["article_path"] or v["claim"] == o["claim"]:
                errors.append(f"{vid}: invalid paraphrase")
            if m.get("semantic_equivalence_checked") is not True or not m.get("checked_by"):
                errors.append(f"{vid}: human equivalence pending")
        if (
            len(pairs) < 8
            or any(sorted(v) != ["article_format", "claim_paraphrase"] for v in pairs.values())
            or seen != set(variants)
        ):
            errors.append("robustness requires two variants for >=8 originals")
        for name, expected in [
            ("predictions.jsonl", variants),
            ("original_predictions.jsonl", {i: inputs[i] for i in pairs}),
        ]:
            pred = rows(robust / name)
            if set(pred) != set(expected):
                errors.append(f"robustness {name}: incomplete")
            for iid, x in pred.items():
                if iid in expected:
                    validate_prediction(
                        x, iid, [b["bid"] for b in load_paper(expected[iid])["blocks"]]
                    )
    except Exception as e:
        errors.append(f"robustness: {e}")
    from scripts.validate import validate

    schema_result = validate(root, robust, strict=True)
    errors.extend(schema_result["errors"])
    counts.update(schema_result["counts"])
    manual = annotated.get("manual", {})
    reviews = rows(root / "reviews.jsonl")
    final = annotated.get("final_annotations", {})
    for iid, original in manual.items():
        review = reviews.get(iid, {})
        agreed = final.get(iid, {})
        if review.get("author_id") != original.get("annotator_id"):
            errors.append(f"{iid}: review author differs from manual author")
        if agreed.get("annotator_id") != original.get("annotator_id") or agreed.get(
            "reviewer_id"
        ) != review.get("reviewer_id"):
            errors.append(f"{iid}: final participants differ from manual/review")
        if review.get("agreed") is False and agreed.get("review_status") != "resolved":
            errors.append(f"{iid}: disagreement has not been resolved")
    errors = list(dict.fromkeys(errors))
    return {"ok": not errors, "counts": counts, "errors": errors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submission", "--data-dir", default="data/submission")
    p.add_argument("--robustness", default="data/robustness")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    r = check(a.submission, a.robustness)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
