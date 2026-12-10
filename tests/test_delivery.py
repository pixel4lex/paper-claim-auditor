"""Delivery regressions: required CLI, evidence links and private preflight."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import URLError

import cli
from scripts.run_experiments import load_key, preflight
from scripts.validate import main, validate_file


class DeliveryTests(unittest.TestCase):
    def test_required_input_cli(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--kind", "input", "--path", "data/submission/inputs.jsonl"]), 0)

    def test_required_paper_cli(self):
        self.assertTrue(validate_file("paper", "data/papers/P12.json")["ok"])

    def test_prediction_links_and_coverage(self):
        inputs = Path("data/examples/inputs.jsonl")
        row = json.loads(inputs.read_text().splitlines()[0])
        paper = json.loads(Path(row["article_path"]).read_text())
        prediction = dict(
            instance_id=row["instance_id"],
            verdict="warranted",
            confidence=0.5,
            predicted_eids=[paper["blocks"][0]["bid"]],
            issue_tags=[],
            rationale_short="Test",
        )
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "predictions.jsonl"
            path.write_text(json.dumps(prediction) + "\n")
            self.assertTrue(validate_file("prediction", path, inputs)["ok"])
            prediction["predicted_eids"] = ["invented-block"]
            path.write_text(json.dumps(prediction) + "\n")
            self.assertFalse(validate_file("prediction", path, inputs)["ok"])
            path.write_text("")
            self.assertFalse(validate_file("prediction", path, inputs)["ok"])

    def test_duplicate_predictions_rejected(self):
        prediction = dict(
            instance_id="same",
            verdict="insufficient",
            confidence=0.5,
            predicted_eids=[],
            issue_tags=[],
            rationale_short="Test",
        )
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "predictions.jsonl"
            path.write_text((json.dumps(prediction) + "\n") * 2)
            result = validate_file("prediction", path, "data/examples/inputs.jsonl")
            self.assertFalse(result["ok"])
            self.assertIn("duplicate", result["errors"][0])

    def test_required_data_dir_alias_is_recognized(self):
        result = subprocess.run(
            [
                sys.executable,
                "scripts/check_submission.py",
                "--data-dir",
                "data/submission",
            ],
            text=True,
            capture_output=True,
        )
        # Current submission is intentionally incomplete, but argparse must accept the assignment interface.
        self.assertIn(result.returncode, (0, 1))
        self.assertIn("ok", json.loads(result.stdout))

    def test_literal_credentials_are_read_without_execution(self):
        with (
            tempfile.TemporaryDirectory() as name,
            patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}),
        ):
            path = Path(name) / "settings.py"
            path.write_text(
                "raise RuntimeError('must never execute')\nGEMINI_API_KEY = 'test-secret'\n"
            )
            self.assertEqual(load_key(path), "test-secret")

    def test_preflight_failure_redacts_key(self):
        with patch(
            "scripts.run_experiments.create_google_client",
            side_effect=URLError("failure test-secret"),
        ):
            result = preflight("https://generativelanguage.googleapis.com", "test-secret")
        self.assertFalse(result["ok"])
        self.assertNotIn("test-secret", json.dumps(result))

    def test_agent_cli_uses_resume_and_keeps_secret_out_of_arguments(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("cli.configure_key", return_value={"GEMINI_API_KEY": "test-secret"}),
            patch("scripts.provenance.completed_run", return_value=False),
            patch("cli.subprocess.run", return_value=SimpleNamespace(returncode=0)) as invoke,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(["agent"]), 0)
        command = invoke.call_args.args[0]
        self.assertIn("--resume", command)
        self.assertIn("data/submission/agent_raw.jsonl", command)
        self.assertNotIn("test-secret", " ".join(command))
        self.assertEqual(invoke.call_args.kwargs["env"]["GEMINI_API_KEY"], "test-secret")

    def test_cli_separates_changed_model_from_final_experiment(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            patch("cli.subprocess.run") as invoke,
        ):
            with self.assertRaises(SystemExit) as result:
                cli.main(["agent", "--model", "different-model"])
        self.assertEqual(result.exception.code, 2)
        invoke.assert_not_called()

    def test_completed_run_requires_no_key_and_no_inference(self):
        with (
            patch("scripts.provenance.completed_run", return_value=True),
            patch("cli.configure_key") as credentials,
            patch("cli.subprocess.run", return_value=SimpleNamespace(returncode=0)) as invoke,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(["agent"]), 0)
        credentials.assert_not_called()
        self.assertEqual(invoke.call_count, 1)
        self.assertIn("scripts/check_frozen.py", invoke.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
