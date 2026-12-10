"""Interactive student workflow: measure elapsed human time, no automatic labels.
Call before opening prepared draft/output for independent manual work.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score import load_records
from src.paper_loader import load_paper, read_inputs
from src.validation import VERDICTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["manual", "llm_corrected", "agent_corrected"],
        required=True,
    )
    parser.add_argument("--student", required=True)
    parser.add_argument("--paper", required=True)
    parser.add_argument(
        "--suggestions",
        type=Path,
        help="Source checks to inspect and explicitly accept or edit",
    )
    args = parser.parse_args()
    root = Path("data/submission")
    target = root / (args.method + ".jsonl")
    done = load_records(target) if target.exists() else {}
    raw = (
        {}
        if args.method == "manual"
        else load_records(root / (args.method.replace("_corrected", "_raw") + ".jsonl"))
    )
    proposals = {}
    if args.suggestions:
        if args.method == "manual":
            parser.error("Prepared suggestions are not allowed for the independent manual method")
        proposals = load_records(args.suggestions)
        expected_hash = hashlib.sha256(
            (root / (args.method.replace("_corrected", "_raw") + ".jsonl")).read_bytes()
        ).hexdigest()
        if any(
            r.get("target_method", r.get("method")) != args.method
            or r.get("raw_sha256") != expected_hash
            for r in proposals.values()
        ):
            parser.error("Suggestions belong to a different method or raw run")
    inputs = [r for r in read_inputs(root / "inputs.jsonl") if r["paper_id"] == args.paper]
    if not inputs:
        parser.error("No claims for this paper")
    for row in inputs:
        iid = row["instance_id"]
        if iid in done:
            continue
        paper = load_paper(row)
        allowed = {b["bid"] for b in paper["blocks"]}
        print(f"\n{iid} — {args.method}")
        input("Нажмите Enter для начала проверки; время просмотра начнёт измеряться.")
        start = time.monotonic()
        print(f"{row['claim']}\nPDF: {paper.get('source_pdf')}; blocks: {row['article_path']}")
        if args.method != "manual":
            print("RAW:", json.dumps(raw[iid], ensure_ascii=False, indent=2))
        accepted = False
        if iid in proposals:
            proposal = proposals[iid]
            if not set(proposal["supporting_eids"]) <= allowed:
                raise ValueError("Suggestion contains unknown evidence")
            print("\nСВЕРКА ОТВЕТА С ИСТОЧНИКОМ:")
            print(proposal["verdict"], proposal["supporting_eids"])
            print(proposal["rationale"])
            by_id = {b["bid"]: b for b in paper["blocks"]}
            for bid in proposal["supporting_eids"]:
                b = by_id[bid]
                print(f"SOURCE {bid}, PDF p. {b['page']}: {b['text'][:1200]}")
            action = (
                input("Сверили с источником? y — принять; e — исправить; s — отложить: ")
                .strip()
                .lower()
            )
            if action == "s":
                continue
            if action == "y":
                verdict = proposal["verdict"]
                ids = proposal["supporting_eids"]
                rationale = proposal["rationale"]
                accepted = True
        while not accepted:
            verdict = input("Verdict (" + "/".join(sorted(VERDICTS)) + "): ").strip()
            ids = input("Evidence IDs (space separated): ").split()
            rationale = input("Your explanation with page/values/conditions: ").strip()
            if (
                verdict in VERDICTS
                and set(ids) <= allowed
                and len(set(ids)) == len(ids)
                and (ids or verdict == "insufficient")
                and rationale
            ):
                break
            print("Invalid answer; check IDs/verdict/rationale.")
        diff = []
        if args.method != "manual":
            old = raw[iid]
            if old["verdict"] != verdict:
                diff.append(f"verdict: {old['verdict']} -> {verdict}")
            if set(ids) != set(old["predicted_eids"]):
                diff.append(f"supporting_eids: {old['predicted_eids']} -> {ids}")
            if old["rationale_short"] != rationale:
                diff.append(f"rationale: {old['rationale_short']} -> {rationale}")
        elapsed = round((time.monotonic() - start) / 60, 3)
        print(
            f"Elapsed active session time: {elapsed} min. Include interruptions? If interrupted, discard and repeat."
        )
        if input("Save your own work? [y/N]: ").lower() != "y":
            continue
        result = dict(
            instance_id=iid,
            method=args.method,
            verdict=verdict,
            supporting_eids=ids,
            rationale=rationale,
            annotator_id=args.student,
            reviewer_id=args.student,
            changes_from_raw=diff,
            review_status="draft",
            human_minutes=elapsed,
        )
        if args.method != "manual":
            result["raw_sha256"] = hashlib.sha256(
                (root / (args.method.replace("_corrected", "_raw") + ".jsonl")).read_bytes()
            ).hexdigest()
        result["time_status"] = "measured"
        if args.suggestions:
            result["provenance"] = (
                "Participant checked the source with displayed assistant source checks; not blind independent annotation."
            )
            result["suggestions_path"] = str(args.suggestions)
            result["time_status"] = "measured"
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        done[iid] = result


if __name__ == "__main__":
    main()
