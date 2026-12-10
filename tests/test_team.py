"""Three-member assignments and source checks must preserve attribution and evidence."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cli
from scripts.check_source_reviews import check_source_reviews
from scripts.score import load_records
from scripts.team_config import load_team


class TeamTests(unittest.TestCase):
    def test_one_paper_per_member_and_independent_review_assignment(self):
        team = load_team()
        self.assertEqual(
            {m["participant_id"]: m["paper_id"] for m in team},
            {"student_01": "P08", "student_02": "P24", "student_03": "P12"},
        )
        self.assertEqual(len({m["review_paper_id"] for m in team}), 3)
        self.assertTrue(all(m["paper_id"] != m["review_paper_id"] for m in team))

    def test_duplicate_paper_assignment_rejected(self):
        team = load_team()
        team[2]["paper_id"] = "P08"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "team.json"
            path.write_text(json.dumps({"members": team}))
            with self.assertRaises(ValueError):
                load_team(path)

    def test_third_member_cli_selects_only_p12(self):
        with (
            patch("cli.subprocess.run", return_value=SimpleNamespace(returncode=0)) as invoke,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(["review", "--student", "student_03"]), 0)
        self.assertEqual(invoke.call_count, 2)
        for call in invoke.call_args_list:
            command = call.args[0]
            self.assertEqual(command[command.index("--paper") + 1], "P12")
            self.assertEqual(command[command.index("--student") + 1], "student_03")

    def test_team_confirmed_checks_have_actual_reported_time(self):
        result = check_source_reviews()
        self.assertEqual(sum(r["checked"] for r in result["methods"].values()), 36)
        for name in ("llm", "agent"):
            records = load_records(f"data/submission/{name}_corrected.jsonl")
            self.assertTrue(
                all(
                    r["human_minutes"] >= 0 and r["time_status"] == "participant_reported_actual"
                    for r in records.values()
                )
            )

    def test_reviewer_and_annotator_match_assigned_participant(self):
        owners = {m["paper_id"]: m for m in load_team()}
        for method in ("llm", "agent"):
            for row in load_records(f"data/submission/{method}_corrected.jsonl").values():
                owner = owners[row["instance_id"].split("_")[0]]
                self.assertEqual(row["reviewer_id"], owner["participant_id"])
                self.assertEqual(row["annotator_id"], owner["participant_id"])
                self.assertEqual(row["reviewer_name"], owner["full_name"])
                self.assertEqual(row["method"], f"{method}_corrected")

    def test_estimated_time_is_not_accepted_as_actual(self):
        def changed(path):
            rows = load_records(path)
            if "source_reviews" in str(path):
                rows["P08_01"]["time_status"] = "estimated"
            return rows

        with patch("scripts.check_source_reviews.load_records", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "actual human time required"):
                check_source_reviews()

    def test_submitted_copy_cannot_silently_diverge(self):
        def changed(path):
            rows = load_records(path)
            if "submission" in str(path) and str(path).endswith("_corrected.jsonl"):
                rows["P08_01"]["rationale"] = "Changed after source checking"
            return rows

        with patch("scripts.check_source_reviews.load_records", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "source/submission records differ"):
                check_source_reviews()

    def test_changed_source_quote_rejected(self):
        def changed(path):
            rows = load_records(path)
            if "source_reviews" in str(path):
                rows["P08_01"]["evidence"][0]["text"] = "invented evidence"
            return rows

        with patch("scripts.check_source_reviews.load_records", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "source quotes differ"):
                check_source_reviews()
