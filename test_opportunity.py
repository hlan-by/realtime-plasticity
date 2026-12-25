import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class OpportunityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from volatility import Forecast, Decisions, BatchPlan
        cls.np = np
        base = Forecast(.05, .65, .02)
        cls.plan = BatchPlan(Decisions(base, [dict(wait=-31, higher=-27),
                                              dict(wait=-33, higher=-47)], bins=8, grid=100))

    def test_shutdown_proxy_over_all_fixtures(self):
        import json
        from itertools import product
        from online_reliability import cycle, PERIOD, RESERVE, ROOT, PumpRobot, memory
        report = json.loads((ROOT / "future-probe.json").read_bytes())
        robot = PumpRobot({}, tank=48, energy=RESERVE)
        tick = 0
        for row in report["runs"]:
            m = memory(row["memory"])
            for f, swap, fallback, flip, action in product(m["fixtures"], range(2), range(2),
                                                           range(2), range(3)):
                fixture = dict(f, lines=f["pair"][::-1] if swap else f["pair"],
                               fallback=fallback, flip=bool(flip))
                result = cycle(robot, tick, m, fixture, "higher" if action else "wait", int(action == 2))
                self.assertEqual(result["stopped"] is None, result["recovered"])
                tick += PERIOD

    def test_context_and_sparse_fallback(self):
        from opportunity import context, Ledger, WINDOW
        np = self.np
        i = np.arange(8)
        votes = np.array([i < 4, i >= 4, (i & 2) != 0])
        cells = context(votes, (i % 2)*WINDOW)
        np.testing.assert_array_equal(cells, i)
        fallback = np.array(Ledger().estimate()["choice"])
        np.testing.assert_array_equal(votes[fallback, i], votes[2])

    def test_drive_priority_can_change_trust(self):
        from opportunity import Ledger, MIN_COUNT
        np = self.np
        ledger = Ledger()
        for branch, outcome in enumerate(([100, 4], [105, 2])):
            ledger.add(np.full(MIN_COUNT, 3), np.full(MIN_COUNT, branch),
                       np.tile(outcome, (MIN_COUNT, 1)))
        self.assertEqual(ledger.estimate(0)["choice"][3], 0)
        self.assertEqual(ledger.estimate()["choice"][3], 1)
        self.assertEqual(ledger.estimate()["gap"][3], 7)

    def test_shuffling_preserves_context_totals(self):
        from opportunity import replay_fit
        np = self.np
        i = np.arange(256)
        x = np.stack([i, i % 2], axis=-1)
        a, b = [replay_fit(i//32, i % 2, x, flag) for flag in (False, True)]
        np.testing.assert_array_equal(a.n, b.n)
        np.testing.assert_array_equal(a.total.sum(axis=1), b.total.sum(axis=1))
        self.assertFalse(np.array_equal(a.total, b.total))

    def batch(self):
        np = self.np
        rng = np.random.default_rng(42)
        d = (rng.random((400, 6)) < .55).astype(int)
        x = rng.random((400, 6, 3, 2))
        x[..., 0] *= 45
        x[..., 1] = x[..., 1] > .5
        return d, x

    def test_ledger_credits_completed_disjoint_windows(self):
        from opportunity import simulate, training_rules, WINDOW
        np = self.np
        log, ledger, _ = simulate(self.plan, *self.batch())
        self.assertGreater(ledger.n.sum(), 0)
        self.assertEqual(ledger.n.sum(), (log["start"] >= 0).sum())
        for col in log["start"].T:
            starts = np.flatnonzero(col >= 0)
            self.assertTrue((np.diff(starts) >= WINDOW).all())
            self.assertTrue((starts+WINDOW <= len(col)).all())
        training_rules(log, ledger)

    def test_unselected_energy_and_hidden_timing_cannot_change_training(self):
        from opportunity import simulate
        np = self.np
        d, x = self.batch()
        a, first, _ = simulate(self.plan, d, x)
        unchosen = np.arange(3) != (a["receipt"]+1)[..., None]
        x[unchosen] = 100
        wait = a["receipt"] == -1
        self.assertTrue(wait.any())
        d[wait] = 1-d[wait]
        b, second, _ = simulate(self.plan, d, x)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertEqual(first.estimate(), second.estimate())

    def test_alternative_replay_leaves_controller_unchanged(self):
        from opportunity import simulate, training_rules, evaluate_alternative, POLICIES
        np = self.np
        d, x = self.batch()
        log, ledger, _ = simulate(self.plan, d, x)
        test, _, snapshots = simulate(self.plan, d, x, training_rules(log, ledger))
        self.assertTrue(snapshots)
        frozen = {k: v.copy() for k, v in test.items()}
        paired = evaluate_alternative(self.plan, d, x, snapshots, test)
        t, j, c = paired["tick"], paired["stream"], paired["choice"]
        np.testing.assert_array_equal(paired["first"][np.arange(len(t)), c],
                                      test["drives"][t, j*len(POLICIES)])
        for k in test:
            np.testing.assert_array_equal(frozen[k], test[k])

    def test_signed_price_of_waiting_for_either_alignment(self):
        from opportunity import paired_summary
        np = self.np
        # Both rows charge 3 for waiting and 1 for inspecting. The identity
        # of the memory proposing inspection switches between the rows.
        x = np.array([[[1., 0], [3., 0]], [[3., 0], [1., 0]]])
        rows = dict(context=np.array([0, 4]), first=x, total=x)
        r = paired_summary(rows, {"drive": dict(choice=[0, 0, 0, 0, 1, 0, 0, 0])})
        self.assertEqual([k["total"]["wait_minus_inspect"] for k in r["cells"]], [2, 2])
        self.assertEqual(r["mean_cost"]["drive"], 1)

    def test_observed_future_can_reverse_the_vote(self):
        from opportunity import Ledger, MIN_COUNT, WINDOW, training_rules
        np = self.np
        cols = 2*MIN_COUNT
        log = dict(start=np.full((WINDOW, cols), -1), chosen=np.full((WINDOW, cols), -1),
                   drives=np.zeros((WINDOW, cols, 2)))
        log["start"][0] = 5
        log["chosen"][0] = np.arange(cols) % 2
        log["drives"][0, 1::2, 0] = 2.
        log["drives"][-1, 0::2, 0] = 5.
        ledger = Ledger()
        ledger.add(log["start"][0], log["chosen"][0], log["drives"].sum(axis=0))
        rules = training_rules(log, ledger)
        self.assertEqual(rules["immediate"]["choice"][5], 0)
        self.assertEqual(rules["drive"]["choice"][5], 1)

    def test_personal_ledger_updates_only_selected_stream_and_choice(self):
        from personal_opportunity import PersonalLedger, PRIOR_COUNT
        np = self.np
        ledger = PersonalLedger(np.zeros((8, 2, 2)), 3)
        ledger.settle(np.array([1]), np.array([4]), np.array([0]), np.array([[90., 3.]]))
        self.assertAlmostEqual(ledger.difference(np.array([1]), np.array([4]))[0],
                               108/(PRIOR_COUNT+1))
        self.assertEqual((ledger.count != PRIOR_COUNT).sum(), 1)
        self.assertEqual(ledger.count[1, 4, 1], PRIOR_COUNT)

    def test_streams_do_not_share_outcomes_or_future(self):
        from personal_opportunity import run, NAMES, PRIOR_COUNT
        np = self.np
        d, x = self.batch()
        initial = np.zeros((8, 2, 2))
        a, _, ledger = run(self.plan, d, x, initial)
        x[200:, 0] *= 3
        b, _, _ = run(self.plan, d, x, initial)
        for key in a:
            np.testing.assert_array_equal(a[key][:200], b[key][:200])
            np.testing.assert_array_equal(a[key][:, len(NAMES):], b[key][:, len(NAMES):])
        self.assertTrue((ledger.count[1::2] == PRIOR_COUNT).all())
        self.assertEqual((ledger.count-PRIOR_COUNT).sum(), (a["start"][:, ::2] >= 0).sum())


if __name__ == "__main__":
    unittest.main()
