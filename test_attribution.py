import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class AttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from attribution import compile_world, body_cost
        cls.np = np
        cls.bank = dict(actual={7: 20, 2: 2}, expected={7: 20, 2: 2},
                        fixtures=[dict(pair=[7, 2], ranked=["light", "press"],
                                       reference={7: {"light": 0, "press": 1},
                                                  2: {"light": 1, "press": 1}},
                                       lines=[7, 2], fallback=1, flip=False)])
        cls.world = compile_world([cls.bank])
        cls.costs = body_cost(cls.bank)

    def test_persistent_failures_cannot_be_separated_by_repeating(self):
        self.np.testing.assert_array_equal(self.world[0, 1, 0], self.world[0, 2, 0])

    def test_independent_changes_isolate_different_faults(self):
        np = self.np
        np.testing.assert_array_equal(self.world[0, :, :, 0, 0, 0],
                                      [[0, 0, 0], [1, 0, 1], [1, 1, 0]])
        np.testing.assert_array_equal(self.world[..., 0], self.world[..., 1])
        np.testing.assert_array_equal(self.world[..., 0, :], 1-self.world[..., 1, :])

    def test_only_correct_repair_transfers_across_routes(self):
        for cause in range(3):
            for repair in range(3):
                bad = self.world[0, cause, :, repair, 0, 0]
                self.assertEqual(int(bad.sum()), 0 if cause == repair else 2)
        self.assertEqual(self.bank["expected"], self.bank["actual"])

    def test_trigger_and_later_disturbances_matched(self):
        from attribution import draws
        f, c, noise, swap = draws(self.world, 40, 100)
        self.assertTrue(self.world[f, c, 0, 0, noise[:, 0], swap[:, 0]].all())
        for x in (noise[:, 1:], swap):
            self.np.testing.assert_array_equal(x[::3], x[1::3])
            self.np.testing.assert_array_equal(x[::3], x[2::3])

    def test_what_the_learner_sees(self):
        from attribution import collect, draws, SERVICE
        log = collect(self.world, draws(self.world, 100, 100), 200)
        self.assertEqual(set(log), {"actions", "weak", "repair", "service"})
        self.assertEqual(log["service"].shape, (300, SERVICE))

    def test_no_access_to_future_readings(self):
        from attribution import draws, run, SIZE
        f, c, noise, swap = draws(self.world, 30, 101)
        policy = self.np.random.default_rng(42).integers(3, size=SIZE)
        a = run(self.world, (f, c, noise, swap), policy)
        noise[:, 2:] ^= 1
        b = run(self.world, (f, c, noise, swap), policy)
        self.np.testing.assert_array_equal(a["actions"][:, :2], b["actions"][:, :2])
        self.np.testing.assert_array_equal(a["weak"][:, :1], b["weak"][:, :1])

    def test_receipt_counts_are_order_independent(self):
        from attribution import states, STEPS
        np = self.np
        levels = states()
        self.assertEqual(list(map(len, levels)), [1, 6, 21, 56, 126])
        self.assertEqual(len(np.unique(np.concatenate(levels))), 210)
        self.assertIn(STEPS[0, 1]+STEPS[2, 0], levels[2])

    def test_missing_coverage_rejected(self):
        from attribution import fit, collect, draws
        log = collect(self.world, draws(self.world, 20, 33), 34)
        with self.assertRaises(ValueError):
            fit(log, self.costs)

    def test_fixed_value_includes_immediate_and_subsequent_cost(self):
        from attribution import schedule_value, STEPS, SIZE
        np = self.np
        q = np.zeros((SIZE, 3))
        q[STEPS[1, 0]] = [20., 2., 4.]
        q[STEPS[1, 1]] = [9., 7., 8.]
        model = dict(q=q, probability=np.full_like(q, .3))
        self.assertAlmostEqual(schedule_value(model, np.array([3., 13.]), (1,)), .7*5+.3*20)

    def test_intervene_on_a_receipt_changes_next_probe(self):
        from attribution import draws, run, SIZE, STEPS
        np = self.np
        events = draws(self.world, 4, 201)
        policy = np.zeros(SIZE, dtype=int)
        policy[0] = 1
        policy[STEPS[1, 1]] = 2
        a = run(self.world, events, policy)
        events[2][:, 1] ^= 1
        b = run(self.world, events, policy)
        np.testing.assert_array_equal(a["actions"][:, 0], b["actions"][:, 0])
        self.assertTrue((a["actions"][:, 1] != b["actions"][:, 1]).all())

    def test_fitting_and_planning_from_chosen_receipts(self):
        from attribution import (fit, states, STEPS, readout, progression, PROBES,
                                 SERVICE, schedule_value)
        from itertools import product
        np = self.np
        rows = np.array(list(product(range(6), repeat=PROBES)) * 3)
        repair = np.repeat(np.arange(3), 6**PROBES)
        log = dict(actions=rows//2, weak=rows%2, repair=repair,
                   service=np.tile((repair != 1)[:, None], (1, SERVICE)))
        model = fit(log, self.costs)
        estimates = readout(log, model["policy"], self.costs)
        self.assertTrue((estimates[np.concatenate(states())].argmin(axis=1) == 1).all())
        self.assertTrue((model["support"][np.concatenate(states())] > 0).all())
        self.assertAlmostEqual(model["q"][0].min(), schedule_value(model, self.costs, [2]*PROBES))
        self.assertAlmostEqual(model["q"][0].min(), PROBES*self.costs.mean()+SERVICE*self.costs[0])
        self.assertEqual(progression(log, repair, estimates)[-1]["correct"], 6**PROBES)


if __name__ == "__main__":
    unittest.main()
