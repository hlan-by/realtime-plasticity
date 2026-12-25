"""Tests for sequential diagnosis and provisional edits."""
import unittest
from importlib.util import find_spec
from math import comb


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, e, c
        import numpy as np
        import evidence as e
        import consolidation as c
        cls.model = dict(prior=[1/3]*3, costs=[23., 53.],
                         weak=[[.15, .15, .15], [.85, .15, .85], [.85, .85, .15]],
                         service=(41-14*np.eye(3)).tolist(),
                         shuffled=np.full((3, 3), 37.).tolist())
        cls.world = np.empty((1, 3, 3, 3, 2, 2), dtype=np.int8)
        for i, a, r, f, swap in np.ndindex(cls.world.shape[1:]):
            cls.world[0, i, a, r, f, swap] = f ^ (i != 0 and i != a) ^ (r != 0 and r != a)

    def test_counts_and_children(self):
        levels, edges = e.lattice(8)
        for t, level in enumerate(levels):
            self.assertEqual(len(level), comb(5+t, 5))
            if t:
                np.testing.assert_array_equal(level[edges[t-1].reshape(-1, 6)],
                                              levels[t-1][:, None, :]+np.eye(6))

    def test_cost_of_another_probe(self):
        # Direct enumeration of observation sequences, independent of the count lattice.
        rates = np.array(self.model["weak"])
        def loss(b, left):
            values = list(12*(b @ self.model["service"]))
            if left:
                for p in rates.T:
                    total = 0.
                    for w, cost in zip((1-p, p), (23, 53)):
                        joint = b*w
                        total += joint.sum()*(cost+loss(joint/joint.sum(), left-1))
                    values.append(total)
            return min(values)
        plan = e.Planner(self.model, 12, 3)
        self.assertAlmostEqual(plan.value, loss(np.ones(3)/3, 3))
        self.assertLess(plan.value, e.Planner(self.model, 12, 0).value)
        self.assertLess(e.Planner(self.model, 3).policy[0][0], 3)
        self.assertGreaterEqual(e.Planner(self.model, 48).policy[0][0], 3)

    def test_no_gain_from_identical_service(self):
        p = e.Planner(self.model, 48, service="shuffled")
        self.assertEqual(p.policy[0][0], 0)
        self.assertAlmostEqual(p.value, 48*37)
        for h, d in ((0, 0), (5, 1), (12, -1)):
            with self.assertRaises(ValueError):
                e.Planner(self.model, h, d)

    def test_no_access_to_unused_probes(self):
        events = e.test_events(self.world, 101, .15)
        plan = e.Planner(self.model, 12)
        first = e.diagnose(self.world, events, plan)
        unused = first["route"] == -1
        self.assertTrue(unused.any())
        events[2][:, 1:9][unused] ^= 1
        events[2][:, 9:] ^= 1
        second = e.diagnose(self.world, events, plan)
        for k in first:
            np.testing.assert_array_equal(first[k], second[k])
        for limit in (0, 4, 8):
            fixed = e.Planner(self.model, 12, limit=limit, forced=True)
            out = e.diagnose(self.world, events, fixed)
            self.assertTrue(((out["route"] >= 0).sum(axis=1) == limit).all())

    def test_fit_from_chosen_receipts(self):
        log = e.collect(self.world, e.draws(self.world, 10000, 501), 502)
        self.assertEqual(set(log), {"weak", "actions", "repair", "service"})
        model = e.fit(log, np.array(self.model["costs"]))
        order = np.argsort(np.argmin(model["service"], axis=1))
        np.testing.assert_allclose(np.array(model["weak"])[order], self.model["weak"], atol=.05)
        np.testing.assert_allclose(c.fit_receipts(log, model)[0, order], self.model["weak"], atol=.06)

    def test_confirm_undo_or_redirect(self):
        # Every robot provisionally exchanged the station estimates.
        log = dict(repair=np.ones(3, dtype=int), route=np.array([[0, -1]]*3),
                   weak=np.array([[1, -1]]*3))
        observed = np.tile([[1, 0, 1], [0, 0, 0], [0, 1, 1]], (1, 4))
        rates = np.full((3, 3, 3), np.nan)
        rates[1] = .15+.70*observed[:, :3]
        decisions, b = c.reconsider(self.model, rates, log, observed)
        np.testing.assert_array_equal(decisions["confirm"], [0, 1, 0])
        np.testing.assert_array_equal(decisions["reconsider"], [0, 1, 2])
        np.testing.assert_array_equal(log["repair"], [1, 1, 1])
        np.testing.assert_allclose(b.sum(axis=1), 1)
        with self.assertRaises(ValueError):
            c.reconsider(self.model, rates, log, observed[:, :-1])
        with self.assertRaises(ValueError):
            c.reconsider(self.model, rates, log, 2*observed)
