import unittest
from collections import Counter
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.ref = {0: {"light": 0, "press": 1}, 1: {"light": 1, "press": 1},
                    2: {"light": 1, "press": 0}}

    def test_cells_use_the_two_leaders_and_break_ties_by_address(self):
        from active_probe import context
        for lead, band in ((0, 0), (2, 0), (3, 1), (7, 1), (8, 2)):
            counts = Counter({2: 40, 1: 40, 0: 40+lead})
            self.assertEqual(context(counts, self.ref, "light"), 2*band+1)
            self.assertEqual(context(counts, self.ref, "press"), 2*band)
        self.assertIsNone(context(Counter({0: 42}), self.ref, "press"))

    def test_policy_learns_from_gains_and_respects_price_and_charge(self):
        from active_probe import Policy
        p = Policy()
        cells = {"light": 1, "press": 0}
        self.assertIsNone(p.choose(cells, "light", 8))
        p.update(0, .7)
        p.update(1, .2)
        self.assertEqual(p.choose(cells, "light", 8), "press")
        p.update(0, .1)
        self.assertAlmostEqual(p.mean[0], .4)
        self.assertIsNone(p.choose(cells, "light", 8, .5))
        self.assertIsNone(p.choose(cells, "light", 0))
        q = Policy.load(p.snapshot())
        self.assertEqual(vars(p), vars(q))
        self.assertEqual(q.choose({"light": 0, "press": 0}, "light", 1), "light")

    def test_measurement_can_exclude_a_leader_without_identifying_the_object(self):
        from active_probe import resolve, support
        votes = Counter({0: 100, 1: 93, 2: 92})
        target, gain = resolve(votes, self.ref, "light", 1)
        self.assertIsNone(target)
        self.assertAlmostEqual(gain, support(votes)[0])
        self.assertAlmostEqual(sum(support(votes).values()), 1)
        self.assertEqual(resolve(votes, self.ref, "press", 0)[0], 2)
        self.assertEqual(votes[0], 100)

    def test_constant_sensor_has_no_gain(self):
        from active_probe import resolve
        self.assertEqual(resolve(Counter({0: 35, 1: 30}), self.ref, "press", 1), (0, 0))

    def test_delayed_returns_and_wait(self):
        from types import SimpleNamespace
        import torch
        from active_probe import Access, Policy, inspect
        access = Access("accumulate")
        for v in torch.eye(4):
            key = access.aliases.observe(v)[0]
            access.links[key] = 0
        data = {"reference": self.ref, "votes": {k: Counter({0: 44, 1: 40, 2: 31})
                                               for k in range(4)}}
        queries = [(0, self.ref[1], "light"), (1, {}, "light"),
                   (2, self.ref[2], "press"), (3, self.ref[0], "press")]
        agent = SimpleNamespace(access=access)
        revised, records = inspect(agent, queries, data, Policy(), ["light", None, "press", "press"])
        self.assertEqual(revised.links, {0: 1, 1: 0, 2: 2, 3: 0})
        self.assertEqual([r.get("due") for r in records], [3, None, 5, 6])
        self.assertEqual([r["charge"] for r in records], [7, 7, 6, 5])
        self.assertEqual(access.links[0], 0)
        self.assertNotIn("reading", records[1])

    def test_shuffle_reassigns_feedback_and_preserves_gains_and_counts(self):
        from active_probe import Policy, learn_from
        rows = [dict(cells={"light": i}, action="light", gain=i/5.) for i in range(6)]
        a, b = Policy(), Policy()
        learn_from(rows, a, b, 75)
        self.assertEqual(a.count, b.count)
        self.assertCountEqual(a.mean, b.mean)
        self.assertTrue(all(x != y for x, y in zip(a.mean, b.mean)))
        self.assertEqual(b.mean, [rows[r["shuffled_source"]]["gain"] for r in rows])

    def test_splits_and_example_are_disjoint(self):
        from active_probe import TEST, TRAIN
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertNotIn(601, TRAIN + TEST)


if __name__ == "__main__":
    unittest.main()
