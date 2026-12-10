"""Schema and cross-file validation. Default permits missing team outputs, not invalid present rows."""

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_paper, read_inputs
from src.validation import validate_prediction


def validate_file(kind, path, inputs_path=None):
    """Validate the single-file interface required by project.md, including bid links."""
    path = Path(path)
    errors = []
    counts = {}
    schema_name = {
        "input": "claim_input",
        "prediction": "prediction",
        "paper": "paper",
        "annotation": "student_annotation",
        "review": "review",
        "source": "paper_source",
    }[kind]
    try:
        schema = json.loads((Path("schemas") / (schema_name + ".schema.json")).read_text())
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        if kind == "paper":
            records = [json.loads(path.read_text())]
        else:
            records = [
                json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
                for line in path.read_text().splitlines()
                if line.strip()
            ]
        if not records:
            raise ValueError("File contains no records")
        counts[str(path)] = len(records)
        seen = set()
        for number, row in enumerate(records, 1):
            validator.validate(row)
            key = row["paper_id"] if kind in ("paper", "source") else row["instance_id"]
            if key in seen:
                raise ValueError(f"line {number}: duplicate ID {key}")
            seen.add(key)
        if kind == "paper":
            paper = load_paper({"paper_id": records[0]["paper_id"], "article_path": str(path)})
            if paper.get("page_count") and any(
                b["page"] > paper["page_count"] for b in paper["blocks"]
            ):
                raise ValueError("Block page exceeds page_count")
        elif kind == "input":
            for row in read_inputs(path):
                load_paper(row)
        elif kind in ("prediction", "annotation"):
            if inputs_path is None:
                raise ValueError("--inputs is required to validate evidence links")
            inputs = {x["instance_id"]: x for x in read_inputs(inputs_path)}
            if seen != set(inputs):
                raise ValueError(
                    f"IDs mismatch: missing={sorted(set(inputs) - seen)}, extra={sorted(seen - set(inputs))}"
                )
            for row in records:
                allowed = {b["bid"] for b in load_paper(inputs[row["instance_id"]])["blocks"]}
                if kind == "prediction":
                    validate_prediction(row, row["instance_id"], allowed)
                elif not set(row["supporting_eids"]) <= allowed:
                    raise ValueError(f"{row['instance_id']}: unknown evidence ID")
        elif kind == "review":
            for row in records:
                if row["reviewer_id"] == row["author_id"]:
                    raise ValueError(f"{row['instance_id']}: self review")
    except Exception as error:
        errors.append(f"{path}: {error}")
    return {"ok": not errors, "errors": errors, "pending": [], "counts": counts}


def validate(root=Path("data/submission"), robust=Path("data/robustness"), strict=False):
    errors = []
    counts = {}
    pending = []
    validators = {}
    for path in Path("schemas").glob("*.schema.json"):
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
        validators[path.name.split(".")[0]] = Draft202012Validator(schema)

    def check_schema(value, kind, loc):
        for e in validators[kind].iter_errors(value):
            errors.append(f"{loc}: {e.message}")

    def rows(path, kind, required=True, key="instance_id"):
        if not path.exists():
            (errors if strict and required else pending).append(f"missing {path}")
            return {}
        result = {}
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                x = json.loads(line, parse_constant=lambda k: (_ for _ in ()).throw(ValueError(k)))
                check_schema(x, kind, f"{path}:{i}")
                k = x[key]
                if k in result:
                    errors.append(f"{path}:{i}: duplicate {k}")
                result[k] = x
            except Exception as e:
                errors.append(f"{path}:{i}: {e}")
        counts[str(path)] = len(result)
        return result

    rows(root / "inputs.jsonl", "claim_input")
    try:
        inputs = {x["instance_id"]: x for x in read_inputs(root / "inputs.jsonl")}
    except Exception as e:
        return {
            "ok": False,
            "errors": errors + [str(e)],
            "pending": pending,
            "counts": counts,
        }
    papers = {}
    allowed = {}
    for iid, x in inputs.items():
        try:
            path = x["article_path"]
            if path not in papers:
                p = load_paper(x)
                check_schema(p, "paper", path)
                if p.get("page_count") and any(b["page"] > p["page_count"] for b in p["blocks"]):
                    errors.append(f"{path}: page exceeds page_count")
                papers[path] = p
            if papers[path]["paper_id"] != x["paper_id"]:
                raise ValueError("paper_id mismatch")
            allowed[iid] = {b["bid"] for b in papers[path]["blocks"]}
        except Exception as e:
            errors.append(f"{iid}: {e}")
    sources = rows(root / "paper_sources.jsonl", "paper_source", key="paper_id")
    if set(sources) != {x["paper_id"] for x in inputs.values()}:
        errors.append("paper_sources mismatch")
    for file, kind in [
        ("llm_raw", "prediction"),
        ("agent_raw", "prediction"),
        ("manual", "student_annotation"),
        ("llm_corrected", "student_annotation"),
        ("agent_corrected", "student_annotation"),
        ("reviews", "review"),
        ("final_annotations", "student_annotation"),
    ]:
        data = rows(root / (file + ".jsonl"), kind)
        missing = set(inputs) - set(data)
        if missing:
            (errors if strict else pending).append(f"{file}: {len(missing)} IDs pending")
        for iid, x in data.items():
            if iid not in allowed:
                errors.append(f"{file}: unknown {iid}")
                continue
            try:
                if kind == "prediction":
                    validate_prediction(x, iid, allowed[iid])
                elif kind == "student_annotation":
                    if not set(x["supporting_eids"]) <= allowed[iid]:
                        raise ValueError("unknown evidence")
                    if x["method"] != ("final" if file == "final_annotations" else file):
                        raise ValueError("method mismatch")
                    if file == "final_annotations" and x["annotator_id"] == x["reviewer_id"]:
                        raise ValueError("self review")
                elif x["reviewer_id"] == x["author_id"]:
                    raise ValueError("self review")
            except Exception as e:
                errors.append(f"{file}/{iid}: {e}")
    variants = rows(robust / "inputs.jsonl", "claim_input")
    manifests = rows(robust / "manifest.jsonl", "robustness_manifest", key="variant_instance_id")
    if set(variants) != set(manifests):
        errors.append("robustness manifest/inputs mismatch")
    for vid, m in manifests.items():
        try:
            o = inputs[m["source_instance_id"]]
            v = variants[vid]
            if o["paper_id"] != v["paper_id"]:
                raise ValueError("paper_id mismatch")
            a = load_paper(o)
            b = load_paper(v)
            if m["transformation"] == "article_format":
                if o["article_path"] == v["article_path"] or o["claim"] != v["claim"]:
                    raise ValueError("format input mismatch")
                if [(x["bid"], x["page"], x["text"].split()) for x in a["blocks"]] != [
                    (x["bid"], x["page"], x["text"].split()) for x in b["blocks"]
                ]:
                    raise ValueError("non-neutral format")
            elif o["article_path"] != v["article_path"] or o["claim"] == v["claim"]:
                raise ValueError("invalid rephrase")
            if not m["semantic_equivalence_checked"]:
                (errors if strict else pending).append(f"{vid}: human approval pending")
        except Exception as e:
            errors.append(f"{vid}: {e}")
    if strict:
        for filename, input_path in [
            ("predictions.jsonl", robust / "inputs.jsonl"),
            ("original_predictions.jsonl", robust / "originals.jsonl"),
        ]:
            result = validate_file("prediction", robust / filename, input_path)
            errors.extend(result["errors"])
            counts.update(result["counts"])
    return {"ok": not errors, "errors": errors, "pending": pending, "counts": counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=["paper", "input", "prediction", "annotation", "review", "source"],
    )
    parser.add_argument("--path", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--submission", "--data-dir", type=Path, default=Path("data/submission"))
    parser.add_argument("--robustness", type=Path, default=Path("data/robustness"))
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if bool(args.kind) != bool(args.path):
        parser.error("--kind and --path must be supplied together")
    if args.kind in ("prediction", "annotation") and args.inputs is None:
        parser.error("--inputs is required for prediction/annotation evidence validation")
    result = (
        validate_file(args.kind, args.path, args.inputs)
        if args.kind
        else validate(args.submission, args.robustness, args.strict)
    )
    out = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json:
        args.json.write_text(out + "\n")
    print(out)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
