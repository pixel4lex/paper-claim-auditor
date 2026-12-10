"""Input compatibility and regression checks for experiment provenance."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.provenance import completed_run, verify_code, verify_run
from src.paper_loader import read_inputs
from src.validation import validate_prediction


class IntegrityTests(unittest.TestCase):
    def test_optional_template_claim_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs.jsonl"
            path.write_text(
                json.dumps(
                    dict(
                        instance_id="test",
                        paper_id="SYNTH_P01",
                        article_path="data/examples/SYNTH_P01.json",
                        claim={"text": "A claim", "scope": "Dataset A"},
                    )
                )
            )
            self.assertEqual(read_inputs(path)[0]["claim"], "A claim")

    def test_old_run_verifies_against_its_original_code(self):
        settings = verify_run("data/submission/agent_raw.jsonl", "data/submission/inputs.jsonl")
        self.assertEqual(verify_code(settings["code"]), "outputs/experiment_code")
        self.assertTrue(
            completed_run(
                "data/submission/agent_raw.jsonl", "data/submission/inputs.jsonl", settings
            )
        )

    def test_tampered_saved_code_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "run.py").write_text("modified")
            with patch("scripts.provenance.EXPERIMENT_CODE", root):
                with self.assertRaisesRegex(ValueError, "source mismatch"):
                    settings = json.loads(Path("data/submission/agent_raw.run.json").read_text())
                    verify_code(dict(settings["code"], **{"run.py": "0" * 64}))

    def test_changed_input_is_rejected_before_reusing_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "inputs.jsonl"
            inputs.write_text("changed")
            with self.assertRaisesRegex(ValueError, "input hash differs"):
                verify_run("data/submission/agent_raw.jsonl", inputs)

    def test_duplicate_tags_and_extra_fields_are_rejected(self):
        prediction = dict(
            instance_id="test",
            verdict="insufficient",
            confidence=0.5,
            predicted_eids=[],
            issue_tags=[],
            rationale_short="No evidence",
        )
        with self.assertRaises(ValueError):
            validate_prediction(dict(prediction, unexpected=True), "test", [])
        with self.assertRaises(ValueError):
            validate_prediction(dict(prediction, issue_tags=["other", "other"]), "test", [])
