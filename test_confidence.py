import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ConfidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from volatility import Forecast, Decisions, BatchPlan
        cls.np = np
        cls.initial = np.zeros((8, 2, 2))
        cls.plan = BatchPlan(Decisions(Forecast(.05, .65, .02),
                              [dict(wait=-31, higher=-27), dict(wait=-33, higher=-47)],
                              bins=8, grid=100))

    def test_scarcity_and_conflict_act_separately(self):
        from confidence import readiness
        np = self.np
        sparse, conflict, p = readiness(np.array([0, 1, 2, 2, 20]), np.array([0, 1, 2, 1, 10]))
        np.testing.assert_array_equal(conflict, [0, 0, 0, 1, 1])
        self.assertAlmostEqual(p[0], .5)
        self.assertGreater(p[1], p[2])
        self.assertGreater(p[3], p[2])
        self.assertGreater(p[3], p[4])
        self.assertAlmostEqual(sparse[2], sparse[3])
        self.assertTrue(((p >= 0) & (p <= .5)).all())

    def test_invalid_support(self):
        from confidence import readiness
        for n, wins in ((0, 1), (-1, 0), (3, -1)):
            with self.assertRaises(ValueError):
                readiness(n, wins)

    def settle(self, ledger, choice, value):
        np = self.np
        ledger.settle(np.array([0]), np.array([3]), np.array([choice]), np.array([[value, 0.]]))

    def test_incomplete_pairs_and_prior_are_not_evidence(self):
        from confidence import Evidence
        ledger = Evidence(self.initial, 2, 10)
        for x in (4., 7., 8.):
            self.settle(ledger, 0, x)
        self.assertEqual(ledger.status([0], [3])[1][0], 0)
        self.settle(ledger, 1, 4.)
        self.assertEqual(ledger.wins[0, 3], .5)
        self.settle(ledger, 1, 6.)
        self.assertEqual(ledger.wins[0, 3], 1.5)
        self.assertEqual(ledger.status([0], [3])[1][0], 2)
        self.assertEqual(ledger.wins[1, 3], 0)
        self.assertEqual(ledger.wins[0, 4], 0)

    def test_same_means_and_counts_different_conflict(self):
        from confidence import Evidence
        a, b = [Evidence(self.initial, 1, 10) for _ in range(2)]
        for ledger, observations in ((a, [3., 7.]), (b, [7., 3.])):
            for value in (4., 8.):
                self.settle(ledger, 0, value)
            for value in observations:
                self.settle(ledger, 1, value)
        x, y = [z.status([0], [3]) for z in (a, b)]
        self.np.testing.assert_allclose(x[:3], y[:3])
        self.assertGreater(y[4][0], x[4][0])

    def test_checkpoint_retains_unpaired_costs(self):
        from confidence import Evidence
        a = Evidence(self.initial, 1, 10)
        for x in (1., 6., 9.):
            self.settle(a, 0, x)
        b = Evidence.restore(a.snapshot(0), 10)
        for value in (3., 4.):
            for ledger in (a, b):
                self.settle(ledger, 1, value)
        self.assertEqual(a.snapshot(0), b.snapshot(0))

    def test_matched_schedule_uses_another_seed(self):
        from confidence import matched_schedule, MODES, LIMIT
        np = self.np
        rows = [[0, j*len(MODES)+MODES.index("limited"), i, 0, 0, 0, 0, i < j]
                for i in range(LIMIT) for j in range(12)]
        schedule = matched_schedule({"decisions": np.array(rows)}, 12)
        np.testing.assert_array_equal(schedule.sum(axis=1), np.roll(np.arange(12), 4))
        with self.assertRaises(ValueError):
            matched_schedule({"decisions": np.array(rows[:-1])}, 12)

    def test_causal_updates_and_stream_isolation(self):
        from confidence import run, MODES
        np = self.np
        rng = np.random.default_rng(99)
        d = (rng.random((300, 3)) < .55).astype(int)
        x = rng.random((300, 3, 3, 2))
        a, _, _ = run(self.plan, d, x, self.initial)
        d[150:, 0] = 1-d[150:, 0]
        x[150:, 0] *= 3
        b, _, _ = run(self.plan, d, x, self.initial)
        self.assertGreater(len(a["decisions"]), 0)
        for key in a:
            if key == "decisions":
                u, v = a[key], b[key]
                np.testing.assert_array_equal(u[u[:, 0] < 150], v[v[:, 0] < 150])
                np.testing.assert_array_equal(u[u[:, 1] >= len(MODES)], v[v[:, 1] >= len(MODES)])
            else:
                np.testing.assert_array_equal(a[key][:150], b[key][:150])
                np.testing.assert_array_equal(a[key][:, len(MODES):], b[key][:, len(MODES):])

    def test_quality_bins(self):
        from confidence import bin_index
        np = self.np
        n = np.array([0, 1, 2, 3, 5, 6, 8, 11])
        np.testing.assert_array_equal(bin_index(n, np.arange(8) % 2), np.arange(8))

    def test_prediction_precedes_both_costs(self):
        from learn_confidence import trials
        from confidence import WINDOW
        np = self.np
        # The first preference is long, but short is tried first.
        t = np.arange(3)*WINDOW
        rows = np.array([[t[0], 0, 0, -1, 0, 0, .5, 1], [t[1], 0, 1, 8, 0, 0, 1., 1],
                         [t[2], 0, 2, 5, 1, 0, .5, 0]])
        data = np.zeros((3*WINDOW, 1, 2))
        data[t, 0, 0] = [9, 2, 3]
        chosen = np.zeros((3*WINDOW, 1), dtype=int)
        chosen[t, 0] = [1, 0, 1]
        log = dict(decisions=rows, drives=data, start=np.zeros_like(chosen), chosen=chosen)
        x = trials(log)
        self.assertEqual(len(x), 1)
        self.assertEqual(x[0, -1], 1)
        data[t[1], 0, 0] = 9
        self.assertEqual(trials(log)[0, -1], .5)
        data[t[1], 0, 0] = 20
        self.assertEqual(trials(log)[0, -1], 0)

    def test_calibration_balances_visits(self):
        from confidence import run
        from learn_confidence import trials, fit
        np = self.np
        rng = np.random.default_rng(116)
        d = (rng.random((600, 4)) < .55).astype(int)
        x = rng.random((600, 4, 3, 2))
        log, _, ledger = run(self.plan, d, x, self.initial, ("calibration",))
        self.assertTrue((abs(ledger.count[:, :, 0]-ledger.count[:, :, 1]) <= 1).all())
        records = trials(log)
        self.assertGreater(len(records), 0)
        a, b = fit(records), fit(records, True)
        self.assertEqual(a["n"], b["n"])
        self.assertEqual(sum(a["success"]), sum(b["success"]))
        self.assertTrue(all(0 < x < 1 for x in a["reliability"]))

    def test_override_uses_only_calibration_and_local_evidence(self):
        from confidence import run
        np = self.np
        rng = np.random.default_rng(117)
        d = (rng.random((300, 3)) < .55).astype(int)
        x = rng.random((300, 3, 3, 2))
        curves = dict(certain=np.ones(8), unsure=np.zeros(8))
        log, _, _ = run(self.plan, d, x, self.initial, tuple(curves), curves=curves)
        rows = log["decisions"]
        self.assertTrue((rows[rows[:, 1] % 2 == 0, 6] == 0.).all())
        self.assertTrue((rows[rows[:, 1] % 2 == 1, 6] == .5).all())


if __name__ == "__main__":
    unittest.main()
