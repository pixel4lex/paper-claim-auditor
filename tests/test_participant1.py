import unittest

from scripts.validate import validate
from src.retrieval import context_coverage, retrieve_comparative, select_context


class Participant1Tests(unittest.TestCase):
    def test_peer_rows_and_coverage(self):
        blocks = [
            {
                "bid": str(i),
                "kind": "table",
                "label": "Table 1",
                "page": 4,
                "text": f"Table 1. Model-{i}; metric = {i}",
            }
            for i in range(8)
        ]
        blocks += [{"bid": "other", "text": "Other unrelated data"}]
        out = retrieve_comparative(blocks, "Model-0 has highest metric", 9)
        ctx = select_context(blocks, out, 100000)
        self.assertEqual(context_coverage(blocks, ctx)[0]["available_rows"], 8)
        self.assertTrue(context_coverage(blocks, ctx)[0]["complete"])
        self.assertFalse(context_coverage(blocks, ctx[:2])[0]["complete"])

    def test_current_inputs_valid(self):
        self.assertTrue(validate()["ok"])
