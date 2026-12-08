import unittest

from vs import grid, search


class HomophoneBudgetTest(unittest.TestCase):
    def test_earlier_homophone_search_does_not_count_as_calibrated(self):
        for language in ("nahuatl", "serbian"):
            with self.subTest(language=language):
                item = {"language": language, "family": "substitution", "verdict": "FAIL",
                        "budget": dict(search.BUDGET)}
                power = {(language, "substitution"): True}
                self.assertEqual(grid.cell_status(language, "substitution", [item], power)[0],
                                 "INCONCLUSIVE")
                item["budget"] = search.cell_budget(language, "substitution")
                self.assertEqual(item["budget"]["homophone_ranked_restarts"], 1)
                self.assertEqual(item["budget"]["homophone_word_sweeps"], 5)
                self.assertEqual(grid.cell_status(language, "substitution", [item], power)[0],
                                 "RULED OUT")
                self.assertEqual(search.cell_budget(language, "verbose"), search.BUDGET)
        self.assertEqual(search.cell_budget("hebrew", "substitution"), search.BUDGET)
