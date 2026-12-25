import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class FutureProbeTests(unittest.TestCase):
    def setUp(self):
        self.memory = dict(expected={3: 20, 1: 2}, actual={3: 20, 1: 2})
        self.fixture = dict(pair=[1, 3], lines=[1, 3], fallback=0, flip=False,
                            ranked=["light", "press"],
                            reference={3: {"light": 0, "press": 1},
                                       1: {"light": 1, "press": 1}})

    def simulate(self, start=24, lag=3, role="higher", **kwargs):
        from future_probe import episode
        return episode(self.memory, self.fixture, start, lag, role, **kwargs)

    def test_exact_limit_and_delayed_schedule(self):
        r = self.simulate()
        self.assertEqual(r["levels"][:7], [18, 15, 12, 9, 6, 3, 20])
        self.assertEqual([x[0] for x in r["converted"]], [6, 9, 12, 15, 18])
        self.assertEqual(r["levels"][-1], 64)
        self.assertTrue(r["recovered"])
        self.assertEqual(r["line"], 1)
        self.assertIsNone(r["stopped"])

    def test_dead_body_cannot_be_revived_by_pending_portion(self):
        for r in (self.simulate(start=21), self.simulate(extra_delay=1)):
            self.assertFalse(r["recovered"])
            self.assertEqual(r["converted"], [])
            self.assertEqual(r["levels"][r["stopped"]:], [0]*(19-r["stopped"]))
        self.assertEqual(self.simulate(start=21)["stopped"], 5)
        self.assertEqual(self.simulate(extra_delay=1)["stopped"], 6)

    def test_same_bit_too_late_or_withheld_does_not_change_connection(self):
        early = self.simulate()
        for other in (self.simulate(lag=4), self.simulate(withhold=True)):
            self.assertEqual(early["reading"], other["reading"])
            self.assertEqual(early["levels"][:6], other["levels"][:6])
            self.assertEqual(other["line"], 0)
            self.assertFalse(other["recovered"])

    def test_noisy_result_can_make_a_successful_guess_worse(self):
        self.fixture.update(flip=True, fallback=1)
        self.assertTrue(self.simulate(role="wait")["recovered"])
        self.assertFalse(self.simulate()["recovered"])
        self.assertTrue(self.simulate(role="lower")["recovered"])

    def test_line_uses_acquired_estimate_and_falls_back_when_uncertain(self):
        self.assertEqual(self.simulate()["line"], 1)
        self.memory["expected"] = {3: 2, 1: 20}
        self.assertEqual(self.simulate()["line"], 0)
        self.memory["expected"] = {3: 20, 1: None}
        self.assertEqual(self.simulate()["line"], 0)
        self.assertEqual(self.simulate()["reading"], 1)

    def test_values_change_with_delayed_returns_and_reload(self):
        from future_probe import ReturnTable, ROLES
        p = ReturnTable()
        for lag in (3, 4):
            for role in ROLES:
                p.update((24, lag, role), -10)
        self.assertEqual(p.choose(24, 3), "wait")
        p.update((24, 3, "higher"), -5)
        q = ReturnTable.load(p.snapshot())
        self.assertEqual(q.choose(24, 3), "higher")
        self.assertEqual(q.choose(24, 4), "wait")
        self.assertEqual(q.choose(21, 3), "wait")
        self.assertEqual(q.choose(3, 3), "wait")

    def test_shutdown_value_counts_missing_ticks(self):
        from future_probe import distance
        r = self.simulate(start=21)
        self.assertEqual(len(r["levels"]), 19)
        self.assertEqual(r["value"], -sum(map(distance, r["levels"]))/19)

    def test_shuffle_preserves_return_sum_in_each_context(self):
        from future_probe import shuffle_values, STARTS, LAGS, ROLES
        rows = [dict(start=s, lag=l, role=a, value=100*s+10*l+i)
                for s in STARTS for l in LAGS for i, a in enumerate(ROLES)]
        t = shuffle_values(rows, 1)
        for i, s in enumerate(STARTS):
            for j, l in enumerate(LAGS):
                expected = [100*s+10*l+k for k in range(3)]
                self.assertCountEqual(t.values[i, j].tolist(), expected)
                self.assertTrue(all(x != y for x, y in zip(expected, t.values[i, j].tolist())))


if __name__ == "__main__":
    unittest.main()
