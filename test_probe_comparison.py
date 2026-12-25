import math
import unittest

from probe_comparison import identify, plans


class PlanComparisonTests(unittest.TestCase):
    def test_exact_multiset_enumeration(self):
        actions = ["light"] * 3 + ["press"] * 2 + [None] * 3
        variants = list(plans(actions))
        self.assertEqual(len(variants), math.comb(8, 3) * math.comb(5, 2))
        self.assertEqual(len(set(map(tuple, variants))), len(variants))
        for variant in variants:
            self.assertCountEqual(actions, variant)
        self.assertEqual(list(plans([None] * 8)), [[None] * 8])

    def test_reconstruct_decision_with_permuted_addresses_and_keys(self):
        row = dict(keys=[1, 0], original=[1, 0], initial=[1, 1],
                   reference={"0": {"press": 1, "light": 0}, "1": {"press": 1, "light": 1}},
                   votes={"1": {"0": 45, "1": 40}, "0": {"0": 46, "1": 41}})
        self.assertEqual(identify(row, 0, None), 1)
        self.assertEqual(identify(row, 0, "press"), 1)
        self.assertEqual(identify(row, 0, "light"), 0)
        self.assertEqual(identify(row, 1, "light"), 1)


if __name__ == "__main__":
    unittest.main()
