"""Сравнение сырых ответов с разметкой; без LLM и изменения исходных файлов."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_paper, read_inputs
from src.validation import VERDICTS, validate_prediction


def load_records(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = row["instance_id"]
            if iid in rows:
                raise ValueError(f"Повтор instance_id в {path}: {iid}")
            rows[iid] = row
    return rows


def compare(predictions, reference, inputs):
    if set(predictions) != set(reference) or set(inputs) != set(reference):
        raise ValueError("Наборы instance_id должны совпадать во всех трёх файлах")
    details = []
    confusion = {
        actual: {predicted: 0 for predicted in sorted(VERDICTS)} for actual in sorted(VERDICTS)
    }
    for iid, row in inputs.items():
        paper = load_paper(row)
        allowed = {b["bid"] for b in paper["blocks"]}
        prediction = validate_prediction(predictions[iid], iid, allowed)
        target = reference[iid]
        if target["verdict"] not in VERDICTS or not set(target["supporting_eids"]) <= allowed:
            raise ValueError(f"Некорректная эталонная запись: {iid}")
        predicted = set(prediction["predicted_eids"])
        expected = set(target["supporting_eids"])
        matching = predicted & expected
        confusion[target["verdict"]][prediction["verdict"]] += 1
        details.append(
            {
                "instance_id": iid,
                "paper_id": row["paper_id"],
                "reference_verdict": target["verdict"],
                "verdict": prediction["verdict"],
                "correct": prediction["verdict"] == target["verdict"],
                "confidence": prediction["confidence"],
                "predicted_eids": sorted(predicted),
                "reference_eids": sorted(expected),
                "matching_eids": sorted(matching),
                "missing_eids": sorted(expected - predicted),
                "other_predicted_eids": sorted(predicted - expected),
            }
        )
    correct = sum(row["correct"] for row in details)
    matching = sum(len(row["matching_eids"]) for row in details)
    predicted = sum(len(row["predicted_eids"]) for row in details)
    expected = sum(len(row["reference_eids"]) for row in details)
    by_paper = {}
    for pid in sorted({row["paper_id"] for row in details}):
        subset = [row for row in details if row["paper_id"] == pid]
        by_paper[pid] = {
            "correct": sum(row["correct"] for row in subset),
            "count": len(subset),
        }
    per_class = {}
    for cls in sorted(VERDICTS):
        tp = confusion[cls][cls]
        support = sum(confusion[cls].values())
        predicted_cls = sum(row[cls] for row in confusion.values())
        denom = support + predicted_cls
        per_class[cls] = {
            "support": support,
            "predicted": predicted_cls,
            "true_positive": tp,
            "errors": support - tp,
            "f1": 2 * tp / denom if denom else None,
        }
    active = [x["f1"] for x in per_class.values() if x["f1"] is not None]
    return {
        "per_class": per_class,
        "macro_f1_present_classes": sum(active) / len(active) if active else None,
        "correct": correct,
        "count": len(details),
        "accuracy": correct / len(details) if details else None,
        "evidence_matches": matching,
        "evidence_predicted": predicted,
        "evidence_reference": expected,
        "evidence_micro_precision": matching / predicted if predicted else None,
        "evidence_micro_recall": matching / expected if expected else None,
        "confusion": confusion,
        "by_paper": by_paper,
        "details": details,
    }


def summarize_logs(folder, predictions, reference, method):
    total_calls = 0
    successful_responses = 0
    errors = []
    usage = Counter()
    observed_models = Counter()
    observed_providers = Counter()
    cost_entries = 0
    selected = {}
    for path in sorted(folder.glob("*.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        total_calls += trace.get("llm_calls", 0)
        if trace.get("error"):
            errors.append(
                {
                    "log": str(path),
                    "instance_id": trace.get("instance_id"),
                    "error": trace["error"],
                }
            )
        for request in trace.get("requests", []):
            response = request.get("response")
            if not response:
                continue
            successful_responses += 1
            observed_models[response.get("model", "unknown")] += 1
            observed_providers[response.get("provider", "unknown")] += 1
            for key in ["prompt_tokens", "completion_tokens", "total_tokens", "cost"]:
                value = response.get("usage", {}).get(key)
                if isinstance(value, (int, float)):
                    usage[key] += value
                    if key == "cost":
                        cost_entries += 1
        iid = trace.get("instance_id")
        if iid not in predictions or trace.get("error"):
            continue
        if method == "agent" and trace.get("self_check") == predictions[iid]:
            selected[iid] = (path, trace)
        elif method == "baseline" and trace.get("requests"):
            content = (
                trace["requests"][-1]
                .get("response", {})
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if content.startswith("```"):
                content = "\n".join(content.splitlines()[1:-1])
            try:
                if json.loads(content) == predictions[iid]:
                    selected[iid] = (path, trace)
            except (ValueError, TypeError):
                pass
    if set(selected) != set(predictions):
        raise ValueError(f"Не для всех ответов {method} найден соответствующий успешный лог")
    transitions = []
    retrieval_counts = []
    for iid, (path, trace) in selected.items():
        shown = (
            trace["self_check_context"] if method == "agent" else trace["retrieval"]["shown_ids"]
        )
        if not set(predictions[iid]["predicted_eids"]) <= set(shown):
            raise ValueError(f"{iid}: ссылка на блок, не показанный модели")
        target_ids = set(reference[iid]["supporting_eids"])
        initial_ids = set(trace["retrieval"]["shown_ids"])
        retrieval_counts.append(
            {
                "instance_id": iid,
                "reference_count": len(target_ids),
                "initial_hits": len(initial_ids & target_ids),
                "final_context_hits": len(set(shown) & target_ids),
            }
        )
        if method == "agent":
            draft_ids = set(trace["draft"]["predicted_eids"])
            final_ids = set(predictions[iid]["predicted_eids"])
            draft = trace["draft"]["verdict"]
            final = predictions[iid]["verdict"]
            target = reference[iid]["verdict"]
            transitions.append(
                {
                    "instance_id": iid,
                    "draft": draft,
                    "final": final,
                    "draft_correct": draft == target,
                    "final_correct": final == target,
                    "verdict_changed": draft != final,
                    "draft_evidence_count": len(draft_ids),
                    "draft_evidence_hits": len(draft_ids & target_ids),
                    "final_evidence_count": len(final_ids),
                    "final_evidence_hits": len(final_ids & target_ids),
                    "reference_evidence_count": len(target_ids),
                    "evidence_added": sorted(final_ids - draft_ids),
                    "evidence_removed": sorted(draft_ids - final_ids),
                }
            )
    den = sum(x["reference_count"] for x in retrieval_counts)
    before = sum(x["initial_hits"] for x in retrieval_counts)
    after = sum(x["final_context_hits"] for x in retrieval_counts)
    self_check_summary = None
    if transitions:
        self_check_summary = {
            "count": len(transitions),
            "draft_correct": sum(x["draft_correct"] for x in transitions),
            "final_correct": sum(x["final_correct"] for x in transitions),
            "wrong_to_correct": sum(
                not x["draft_correct"] and x["final_correct"] for x in transitions
            ),
            "correct_to_wrong": sum(
                x["draft_correct"] and not x["final_correct"] for x in transitions
            ),
            "changed_verdict": sum(x["verdict_changed"] for x in transitions),
            "draft_evidence_hits": sum(x["draft_evidence_hits"] for x in transitions),
            "draft_evidence_count": sum(x["draft_evidence_count"] for x in transitions),
            "final_evidence_hits": sum(x["final_evidence_hits"] for x in transitions),
            "final_evidence_count": sum(x["final_evidence_count"] for x in transitions),
            "reference_evidence_count": den,
        }
    return {
        "retrieval_recall": {
            "initial_hits": before,
            "final_context_hits": after,
            "reference": den,
            "initial": before / den if den else None,
            "final_context": after / den if den else None,
        },
        "self_check_summary": self_check_summary,
        "http_attempts": total_calls,
        "successful_responses": successful_responses,
        "reported_usage": dict(usage),
        "responses_with_cost_field": cost_entries,
        "observed_models": dict(observed_models),
        "observed_providers": dict(observed_providers),
        "failed_claim_attempts": errors,
        "successful_logs": {iid: str(path) for iid, (path, _) in selected.items()},
        "self_check": transitions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="data/submission/llm_raw.jsonl")
    parser.add_argument("--agent", default="data/submission/agent_raw.jsonl")
    parser.add_argument("--reference", "--gold", default="data/submission/final_annotations.jsonl")
    parser.add_argument("--inputs", default="data/submission/inputs.jsonl")
    parser.add_argument("--pred", help="Score one prediction file (template interface)")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--llm-corrected")
    parser.add_argument("--agent-corrected")
    parser.add_argument("--manual")
    parser.add_argument("--robustness-dir")
    parser.add_argument("--output", default="reports/model_metrics.json")
    args = parser.parse_args()
    inputs = {row["instance_id"]: row for row in read_inputs(args.inputs)}
    reference = load_records(args.reference)
    if args.pred:
        result = compare(load_records(args.pred), reference, inputs)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Verdict: {result['correct']}/{result['count']}; results: {output}")
        return
    report = {
        "reference_path": args.reference,
        "reference_methods": sorted({row.get("method", "unknown") for row in reference.values()}),
        "reference_status": (
            "Human gold status indicated by final/agreed records; verify participants and source review."
            if all(
                x.get("method") == "final" and x.get("review_status") in ("agreed", "resolved")
                for x in reference.values()
            )
            else "AI draft or unconfirmed reference; not a gold evaluation."
        ),
        "evidence_metric": "Exact bid overlap; alternative valid evidence and duplicate representations are not matched.",
        "methods": {},
    }
    for method, path in [("baseline", args.baseline), ("agent", args.agent)]:
        predictions = load_records(path)
        result = compare(predictions, reference, inputs)
        result["logs"] = summarize_logs(
            Path(args.logs) / Path(path).stem, predictions, reference, method
        )
        report["methods"][method] = result
        print(
            f"{method}: verdict {result['correct']}/{result['count']}; "
            f"evidence {result['evidence_matches']}/{result['evidence_predicted']} predicted, "
            f"{result['evidence_matches']}/{result['evidence_reference']} reference; "
            f"HTTP attempts {result['logs']['http_attempts']}"
        )
    from scripts.metrics_extra import (
        correction_metrics,
        manual_metrics,
        robustness_metrics,
    )

    for name, path, rawpath in [
        ("baseline", args.llm_corrected, args.baseline),
        ("agent", args.agent_corrected, args.agent),
    ]:
        if path:
            report["methods"][name]["human_check"] = correction_metrics(
                load_records(rawpath), load_records(path)
            )
    if args.manual:
        report["manual"] = manual_metrics(load_records(args.manual), reference)
    if args.robustness_dir:
        report["robustness"] = robustness_metrics(Path(args.robustness_dir), reference)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
