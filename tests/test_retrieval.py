import unittest

from src.retrieval import retrieve, select_context


class RetrievalTests(unittest.TestCase):
    def test_rare_method_wins_over_common_words(self):
        blocks = [
            {"bid": "common", "text": "the the the and and method results"},
            {"bid": "target", "text": "ZXQ99 obtains 82 accuracy"},
            {"bid": "other", "text": "the and results"},
        ]
        blocks += [{"bid": f"filler{i}", "text": "the and background"} for i in range(10)]
        ranking = retrieve(blocks, "the and ZXQ99", 3)
        self.assertEqual(ranking[0]["bid"], "target")

    def test_entire_article_is_searched(self):
        blocks = [{"bid": str(i), "text": "background"} for i in range(100)]
        blocks.append({"bid": "last", "text": "unique_result"})
        self.assertEqual(retrieve(blocks, "unique_result", 1)[0]["bid"], "last")

    def test_context_does_not_cut_a_table(self):
        blocks = [
            {"bid": "big", "text": "x" * 10000},
            {"bid": "small", "text": "Result 82"},
        ]
        selected = select_context(blocks, [{"bid": "big"}, {"bid": "small"}], 100)
        self.assertEqual(selected, [blocks[1]])

    def test_no_block_fits(self):
        with self.assertRaises(ValueError):
            select_context([{"bid": "big", "text": "x" * 100}], [{"bid": "big"}], 10)


if __name__ == "__main__":
    unittest.main()
