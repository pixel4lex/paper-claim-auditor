import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_submission import check
from scripts.metrics_extra import correction_metrics
from src.verification import arithmetic_candidates, changes


class Participant2Tests(unittest.TestCase):
    def test_alfworld_same_column_and_decimal(self):
        data = json.loads(Path("data/papers/P24.json").read_text())
        rows = [b for b in data["blocks"] if b["bid"] in ("b0088", "b0089", "b0094", "b0095")]
        c = "Qwen2.5-3B-Instruct on AlfWorld training on hard tasks outperforms easy by 8.7 points on the full test set"
        candidates = arithmetic_candidates(rows, c)
        self.assertTrue(
            any(
                x["column"] == "AlfWorld all"
                and x["left"]["bid"] == "b0088"
                and x["right"]["bid"] == "b0089"
                and x["right_minus_left"] == "8.7"
                for x in candidates
            )
        )
        self.assertFalse(
            any(
                x["left"]["condition"].split(";")[0] != x["right"]["condition"].split(";")[0]
                for x in candidates
            )
        )
        fmt = [dict(b, text="  ".join(b["text"].split())) for b in rows]
        self.assertEqual(candidates, arithmetic_candidates(fmt, c))

    def test_robustness_all_whitespace_only(self):
        from src.paper_loader import load_paper, read_inputs

        original = {x["instance_id"]: x for x in read_inputs("data/robustness/originals.jsonl")}
        variants = read_inputs("data/robustness/inputs.jsonl")
        self.assertEqual(len(original), 8)
        self.assertEqual(len(variants), 16)
        for x in variants:
            if x["instance_id"].endswith("_format"):
                o = original[x["instance_id"].removesuffix("_format")]
                a = load_paper(o)
                b = load_paper(x)
                for left, right in zip(a["blocks"], b["blocks"]):
                    self.assertEqual(left["bid"], right["bid"])
                    self.assertEqual(left["text"].split(), right["text"].split())
                self.assertEqual(len(a["blocks"]), len(b["blocks"]))

    def test_human_minutes_never_fabricated(self):
        with self.assertRaises(ValueError):
            correction_metrics({"a": {}}, {"a": {"human_minutes": None}})

    def test_incomplete_submission_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(check(tmp)["ok"])

    def test_explicit_decision_change(self):
        a = dict(verdict="insufficient", predicted_eids=[], rationale_short="No evidence")
        b = dict(verdict="warranted", predicted_eids=["b1"], rationale_short="Table value")
        self.assertEqual(changes(a, b)["evidence_added"], ["b1"])
        self.assertTrue(changes(a, b)["verdict_changed"])


if __name__ == "__main__":
    unittest.main()
