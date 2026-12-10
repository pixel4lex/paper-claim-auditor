import unittest

from src.agent import run_agent
from src.baseline import run_baseline
from src.validation import validate_prediction


def prediction(verdict="warranted", ids=None):
    return {
        "instance_id": "demo_01",
        "verdict": verdict,
        "confidence": 0.8,
        "predicted_eids": ["b002"] if ids is None else ids,
        "issue_tags": [],
        "rationale_short": "Таблица: accuracy 82% на A.",
    }


class FakeLLM:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.payloads = []

    def ask(self, prompt, payload):
        self.payloads.append(payload)
        return next(self.answers)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "instance_id": "demo_01",
            "paper_id": "SYNTH_P01",
            "claim": "Method Z achieves accuracy 82% on Dataset A.",
        }
        self.paper = {
            "blocks": [
                {"bid": "b001", "text": "Introduction. We discuss classification."},
                {
                    "bid": "b002",
                    "text": "Dataset A: Method Z accuracy 82%; R accuracy 79%.",
                },
                {"bid": "b003", "text": "Limitations: no results on other domains."},
            ]
        }
        self.analysis = {
            "search_query": "Method Z Dataset A accuracy",
            "checks": ["82%"],
        }

    def test_separate_steps_can_change_verdict(self):
        llm = FakeLLM([self.analysis, prediction(), prediction("overclaimed")])
        trace = {}
        result = run_agent(self.row, self.paper, llm, 2, 10000, trace)
        self.assertEqual(len(llm.payloads), 3)
        self.assertEqual(result["verdict"], "overclaimed")
        self.assertEqual(llm.payloads[-1]["draft"]["verdict"], "warranted")
        self.assertTrue(trace["changed"])
        self.assertEqual(len(trace["self_check_context"]), 3)

    def test_unknown_evidence_fails(self):
        llm = FakeLLM([self.analysis, prediction(ids=["invented"])])
        with self.assertRaises(ValueError):
            run_agent(self.row, self.paper, llm, 3, 10000, {})

    def test_unseen_existing_evidence_fails(self):
        llm = FakeLLM([self.analysis, prediction(ids=["b001"])])
        with self.assertRaises(ValueError):
            run_agent(self.row, self.paper, llm, 1, 10000, {})

    def test_baseline_has_one_call(self):
        llm = FakeLLM([prediction()])
        run_baseline(self.row, self.paper, llm, 3, 10000, {})
        self.assertEqual(len(llm.payloads), 1)

    def test_insufficient_without_evidence(self):
        result = prediction("insufficient", [])
        self.assertEqual(validate_prediction(result, "demo_01", []), result)

    def test_invalid_confidence(self):
        for value in [True, float("nan"), -1, 2]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_prediction(dict(prediction(), confidence=value), "demo_01", ["b002"])

    def test_technical_failure_is_not_insufficient(self):
        class BrokenLLM:
            def ask(self, prompt, payload):
                raise ConnectionError("Нет связи")

        with self.assertRaises(ConnectionError):
            run_agent(self.row, self.paper, BrokenLLM(), 3, 10000, {})


if __name__ == "__main__":
    unittest.main()
