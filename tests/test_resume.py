import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


def answer(row):
    return {
        "instance_id": row["instance_id"],
        "verdict": "warranted",
        "confidence": 0.8,
        "predicted_eids": ["b002"],
        "issue_tags": [],
        "rationale_short": "Table 1: 82%.",
    }


class ResumeTests(unittest.TestCase):
    def test_resume_skips_saved_rows_and_keeps_failed_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = json.loads(Path("data/examples/inputs.jsonl").read_text())
            rows = [dict(row, instance_id="one"), dict(row, instance_id="two")]
            inputs = root / "inputs.jsonl"
            inputs.write_text("".join(json.dumps(r) + "\n" for r in rows))
            output = root / "predictions.jsonl"
            args = [
                "run.py",
                "--method",
                "baseline",
                "--input",
                str(inputs),
                "--output",
                str(output),
                "--model",
                "test",
                "--base-url",
                "https://generativelanguage.googleapis.com",
                "--logs",
                str(root / "logs"),
            ]
            with (
                patch("sys.argv", args),
                patch(
                    "run.run_baseline",
                    side_effect=[answer(rows[0]), RuntimeError("API HTTP 429")],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "429"):
                    run.main()
            self.assertEqual(len(output.read_text().splitlines()), 1)
            failed_log = root / "logs/predictions/0002.json"
            original_log = failed_log.read_bytes()
            with (
                patch("sys.argv", args + ["--resume"]),
                patch("run.run_baseline", return_value=answer(rows[1])) as runner,
            ):
                run.main()
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(runner.call_args.args[0]["instance_id"], "two")
            self.assertEqual(len(output.read_text().splitlines()), 2)
            self.assertEqual(failed_log.read_bytes(), original_log)
            self.assertTrue((failed_log.parent / "0002_attempt02.json").exists())
            with (
                patch("sys.argv", args + ["--resume"]),
                patch("run.run_baseline") as runner,
            ):
                run.main()
            runner.assert_not_called()
            changed = args.copy()
            changed[changed.index("--model") + 1] = "another-model"
            with (
                patch("sys.argv", changed + ["--resume"]),
                patch("run.run_baseline") as runner,
            ):
                with self.assertRaisesRegex(ValueError, "изменились"):
                    run.main()
            runner.assert_not_called()

    def test_required_command_uses_google_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "baseline.jsonl"
            args = [
                "run.py",
                "--method",
                "baseline",
                "--input",
                "data/examples/inputs.jsonl",
                "--output",
                str(output),
                "--logs",
                str(Path(folder) / "logs"),
            ]
            row = json.loads(Path("data/examples/inputs.jsonl").read_text())
            with patch("sys.argv", args), patch("run.run_baseline", return_value=answer(row)):
                run.main()
            settings = json.loads(output.with_suffix(".run.json").read_text())
            self.assertEqual(settings["base_url"], "https://generativelanguage.googleapis.com")
            self.assertEqual(settings["model"], "gemini-3.5-flash-lite")

    def test_old_output_without_manifest_is_not_appended(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "old.jsonl"
            output.write_text("")
            with self.assertRaisesRegex(ValueError, "нет файла настроек"):
                run.resume_ids(output, [], {})


if __name__ == "__main__":
    unittest.main()
