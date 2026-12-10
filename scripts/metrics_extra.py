"""Metrics for actual human checks and matched robustness runs."""

import json
import math
from collections import defaultdict


def ratio(n, d):
    return n / d if d else None


def correction_metrics(raw, corrected):
    if set(raw) != set(corrected):
        raise ValueError("raw/corrected IDs mismatch")
    mins = []
    vc = ec = 0
    details = []
    for iid, r in raw.items():
        c = corrected[iid]
        t = c.get("human_minutes")
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError(f"{iid}: actual human time missing")
        if c.get("method") not in ("llm_corrected", "agent_corrected"):
            raise ValueError("not human-corrected records")
        v = r["verdict"] != c["verdict"]
        e = set(r["predicted_eids"]) != set(c["supporting_eids"])
        vc += v
        ec += e
        mins.append(t)
        details.append(
            dict(instance_id=iid, verdict_changed=v, evidence_changed=e, human_minutes=t)
        )
    return dict(
        count=len(raw),
        verdict_changed=vc,
        evidence_changed=ec,
        total_human_minutes=sum(mins),
        mean_human_minutes=ratio(sum(mins), len(mins)),
        details=details,
    )


def manual_metrics(manual, reference):
    if set(manual) != set(reference):
        raise ValueError("manual/reference mismatch")
    mins = []
    for row in manual.values():
        t = row.get("human_minutes")
        if (
            row.get("method") != "manual"
            or type(t) not in (int, float)
            or not math.isfinite(t)
            or t < 0
        ):
            raise ValueError("manual human time missing")
        mins.append(t)
    correct = sum(manual[i]["verdict"] == reference[i]["verdict"] for i in manual)
    return dict(
        count=len(manual),
        correct=correct,
        accuracy=ratio(correct, len(manual)),
        mean_human_minutes=ratio(sum(mins), len(mins)),
    )


def robustness_metrics(folder, reference):
    from scripts.score import load_records
    from src.paper_loader import load_paper, read_inputs
    from src.validation import validate_prediction

    orig = load_records(folder / "original_predictions.jsonl")
    var = load_records(folder / "predictions.jsonl")
    manifest = [
        json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines() if x.strip()
    ]
    originals = {x["instance_id"]: x for x in read_inputs(folder / "originals.jsonl")}
    variants = {x["instance_id"]: x for x in read_inputs(folder / "inputs.jsonl")}
    if set(orig) != set(originals) or set(var) != set(variants):
        raise ValueError("incomplete robustness predictions")
    # Both runs must use the same code, model and settings; inputs/articles necessarily differ.
    from scripts.provenance import verify_run

    a = verify_run(folder / "original_predictions.jsonl", folder / "originals.jsonl")
    b = verify_run(folder / "predictions.jsonl", folder / "inputs.jsonl")
    for k in ("method", "model", "base_url", "top_k", "max_chars", "code"):
        if a[k] != b[k]:
            raise ValueError(f"robustness run mismatch: {k}")
    if a["method"] != "agent":
        raise ValueError("robustness must use agent")
    groups = defaultdict(list)
    seen = set()
    for m in manifest:
        i, j = m["source_instance_id"], m["variant_instance_id"]
        if j in seen or not m.get("semantic_equivalence_checked") or not m.get("checked_by"):
            raise ValueError("manifest duplicate or equivalence unconfirmed")
        seen.add(j)
        x = validate_prediction(orig[i], i, [z["bid"] for z in load_paper(originals[i])["blocks"]])
        y = validate_prediction(var[j], j, [z["bid"] for z in load_paper(variants[j])["blocks"]])
        xe, ye = set(x["predicted_eids"]), set(y["predicted_eids"])
        groups[m["transformation"]].append(
            dict(
                source=i,
                variant=j,
                verdict_same=x["verdict"] == y["verdict"],
                evidence_same=xe == ye,
                evidence_jaccard=len(xe & ye) / len(xe | ye) if xe | ye else 1.0,
                original_correct=x["verdict"] == reference[i]["verdict"],
                variant_correct=y["verdict"] == reference[i]["verdict"],
                original_rationale=x["rationale_short"],
                variant_rationale=y["rationale_short"],
            )
        )
    if seen != set(var):
        raise ValueError("manifest incomplete")
    result = {}
    for k, rows in groups.items():
        result[k] = {"count": len(rows)}
        for name in (
            "verdict_same",
            "evidence_same",
            "original_correct",
            "variant_correct",
        ):
            n = sum(r[name] for r in rows)
            result[k][name] = {
                "numerator": n,
                "denominator": len(rows),
                "fraction": ratio(n, len(rows)),
            }
        result[k]["mean_evidence_jaccard"] = ratio(
            sum(r["evidence_jaccard"] for r in rows), len(rows)
        )
        result[k]["details"] = rows
    return result
