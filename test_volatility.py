import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class VolatilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from volatility import BatchPlan, Forecast, Decisions
        cls.np = np
        cls.base = Forecast(.05, .65, .02)
        cls.bank = Decisions(cls.base, [dict(wait=-31, higher=-27), dict(wait=-33, higher=-47)],
                             bins=8, grid=100)
        cls.plan = BatchPlan(cls.bank)

    def test_initial_mean_matches_renewal(self):
        from volatility import LONG, SHORT, START, RENEWAL
        self.assertAlmostEqual(LONG*(1-START)+SHORT*START, RENEWAL)

    def test_memory_matches_old_controller(self):
        from changing_rate import ChangingRate, RENEWAL
        from volatility import Memory
        a, b = Memory(self.base, hazards=[RENEWAL]), ChangingRate(self.base)
        for x in [-1, 0, 0, 1, -1, 1, 1, -1]*20:
            a.observe([x])
            b.observe(None if x == -1 else bool(x))
            belief, rate = a.estimates()
            self.assertAlmostEqual(belief[0], b.belief)
            self.assertAlmostEqual(rate[0], b.rate)

    def test_only_observed_outcome_updates_trust(self):
        from volatility import Memory
        a = Memory(self.base, 2)
        for x in [1, 1]+[-1]*60:
            a.observe([x, x])
        self.assertEqual(a.count.tolist(), [2, 2])
        old = a.short.copy()
        a.observe([-1, -1])
        self.np.testing.assert_array_equal(old, a.short)
        a.observe([1, 0])
        self.assertLess(a.short[0], a.short[1])

    def test_freezing_keeps_both_predictors_active(self):
        from volatility import Memory, START
        a = Memory(self.base)
        for x in [1, 1, 1, 1]+[-1]*90:
            a.observe([x], learn=False)
        self.assertEqual(a.short[0], START)
        self.assertFalse(self.np.allclose(a.bad[0], a.bad[1]))

    def test_batch_margin(self):
        b = self.np.linspace(0, 1, 113)
        q = self.np.linspace(self.bank.maximum, 0, len(b))
        self.np.testing.assert_allclose(self.plan.margin(b, q),
                                        [self.bank.margin(*x) for x in zip(b, q)], atol=1e-10)

    def test_transfer_changes_action_with_only_trust(self):
        from volatility import transfer
        a, b = transfer(self.plan, [0., 1.])
        self.assertGreater(a, b)
        self.assertLess(b, 512)

    def test_state_continuation(self):
        from volatility import Memory
        a = Memory(self.base, 2)
        for x in [1, 0, -1, 1]*10:
            a.observe([0, x])
        b = Memory.restore(self.base, a.snapshot(1))
        for x in [1, -1, 0, 0]:
            a.observe([1, x])
            b.observe([x])
        self.assertEqual(a.snapshot(1), b.snapshot(0))

    def test_change_has_no_advance_warning(self):
        from volatility import environment, REGIMES
        for c, d in (("stable", "speed_up"), ("variable", "slow_down")):
            a, x = environment(1601, REGIMES[c], 500)
            b, y = environment(1601, REGIMES[d], 500)
            self.np.testing.assert_array_equal(a[:500], b[:500])
            self.np.testing.assert_array_equal(x, y)

    def test_missing_deadlines_are_invisible(self):
        from volatility import simulate
        np = self.np
        d = np.ones((100, 1), dtype=int)
        outcomes = np.zeros((100, 1, 3, 2))
        a, _ = simulate(self.plan, d, outcomes)
        skip = (a["paid"] == 0).all(axis=2)
        self.assertTrue(skip.any())
        d[skip] = 0
        b, _ = simulate(self.plan, d, outcomes)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_invalid_receipt_is_rejected(self):
        from volatility import Memory
        with self.assertRaises(ValueError):
            Memory(self.base).observe([2])


if __name__ == "__main__":
    unittest.main()
