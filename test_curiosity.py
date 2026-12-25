import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class CuriosityTests(unittest.TestCase):
    def setUp(self):
        from curiosity import Forecast, Planner
        self.model = Forecast(.05, .65, .02)
        self.values = [dict(wait=-31, higher=-27), dict(wait=-33, higher=-47)]
        self.plan = Planner(self.model, self.values)
        self.m = dict(expected={3: 20, 1: 2}, actual={3: 20, 1: 2},
                      fixtures=[dict(pair=[1, 3], ranked=["light", "press"],
                                     reference={3: {"light": 0, "press": 1},
                                                1: {"light": 1, "press": 1}})])

    def test_wait_carries_no_timing_information(self):
        from curiosity import run
        a, b = [run(self.m, 77, [value]*40, self.plan, "never") for value in (0, 1)]
        self.assertEqual(a, b)
        self.assertTrue(all(e["receipt"] is None for e in a))
        self.assertAlmostEqual(a[-1]["after"], .5*(1-.96**40))

    def test_only_chosen_line_can_reveal_change(self):
        from curiosity import run
        prefix = [1]*8
        a, b = [run(self.m, 77, prefix+[value]*80, self.plan, "plan") for value in (0, 1)]
        i = next(j for j in range(len(prefix), len(a)) if a[j]["paid"])
        self.assertEqual(a[:i], b[:i])
        self.assertEqual(a[i]["belief"], b[i]["belief"])
        self.assertEqual(a[i]["sensor"], b[i]["sensor"])
        self.assertNotEqual(a[i]["after"], b[i]["after"])

    def test_bayesian_update_and_transition(self):
        b = .3
        self.assertAlmostEqual(self.model.advance(b, True), .02+.96*(.3*.65/(.3*.65+.7*.05)))
        self.assertAlmostEqual(self.model.advance(b, False), .02+.96*(.3*.35/(.3*.35+.7*.95)))
        self.assertGreater(self.model.advance(b, True), self.model.advance(b, None))

    def test_future_observation_alone_can_reverse_an_action(self):
        from curiosity import Planner
        greedy = Planner(self.model, self.values, horizon=1)
        flips = []
        for i in range(101):
            b = i/100
            self.assertAlmostEqual(self.plan.margin(b, False), greedy.margin(b))
            if greedy.margin(b) < 0 < self.plan.margin(b):
                flips.append(i)
        self.assertTrue(flips)

    def test_iid_timing_has_zero_future_information_value(self):
        from curiosity import Forecast, Planner
        p = Planner(Forecast(.3, .3, .5), self.values)
        for b in (0, .35, 1):
            self.assertAlmostEqual(p.margin(b), p.margin(b, False))

    def test_fixed_interval_is_counted_from_last_probe(self):
        from curiosity import decide
        self.assertFalse(decide("periodic", -1, -1, 7, 8))
        self.assertTrue(decide("periodic", -1, -1, 8, 8))
        self.assertTrue(decide("periodic", 1, 1, 0, 8))

    def test_stalled_environment_shares_first_fall(self):
        from curiosity import schedule
        a, spans = schedule(1302)
        b, _ = schedule(1302, permanent=True)
        self.assertEqual(a[:spans[2]["start"]], b[:spans[2]["start"]])
        self.assertEqual(len(a), len(b))
        self.assertTrue(all(x <= y for x, y in zip(a, b)))

    def test_model_fit_has_no_access_to_hidden_labels(self):
        from curiosity import fit
        m = fit([[0, 1]*32, [1, 0]*32])
        self.assertEqual(m.good, m.bad)
        self.assertEqual(m.switch, .5)

    def test_interpolation_is_exact_at_boundaries(self):
        from curiosity import interpolate
        self.assertEqual(interpolate([1, 4, 10], 0), 1)
        self.assertEqual(interpolate([1, 4, 10], 1), 10)
        self.assertEqual(interpolate([1, 4, 10], .75), 7)


if __name__ == "__main__":
    unittest.main()
