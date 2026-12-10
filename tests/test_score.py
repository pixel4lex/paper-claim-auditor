import unittest

from scripts.score import compare


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "case": {
                "instance_id": "case",
                "paper_id": "SYNTH_P01",
                "article_path": "data/examples/SYNTH_P01.json",
                "claim": "Result",
            }
        }
        self.reference = {"case": {"verdict": "warranted", "supporting_eids": ["b002"]}}
        self.prediction = {
            "case": {
                "instance_id": "case",
                "verdict": "warranted",
                "confidence": 0.8,
                "predicted_eids": ["b001", "b002"],
                "issue_tags": [],
                "rationale_short": "Table 1",
            }
        }

    def test_verdict_and_evidence_scored_separately(self):
        result = compare(self.prediction, self.reference, self.inputs)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["evidence_micro_precision"], 0.5)
        self.assertEqual(result["evidence_micro_recall"], 1)

    def test_missing_prediction_is_rejected(self):
        with self.assertRaises(ValueError):
            compare({}, self.reference, self.inputs)

    def test_invented_reference_is_rejected(self):
        self.reference["case"]["supporting_eids"] = ["invented"]
        with self.assertRaises(ValueError):
            compare(self.prediction, self.reference, self.inputs)


if __name__ == "__main__":
    unittest.main()
