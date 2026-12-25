import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ReassessmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from reassessment import Decisions, Forecast
        cls.base = Forecast(.05, .65, .02)
        cls.values = [dict(wait=-31, higher=-27), dict(wait=-33, higher=-47)]
        cls.bank = Decisions(cls.base, cls.values, bins=8, grid=100)

    def test_wait_propagates_state_without_learning_rate(self):
        from reassessment import Filter
        f = Filter(self.base, beliefs=[1.]*4)
        w = f.weights.copy()
        self.assertAlmostEqual(f.rate, self.base.switch)
        for _ in range(10):
            f.observe(None)
        self.assertLess(f.belief, 1)
        self.assertEqual(f.weights, w)

    def test_evidence_depends_on_timing_and_outcome(self):
        from reassessment import Filter
        late, early = [Filter(self.base, beliefs=[1.]*4) for _ in range(2)]
        for f in (late, early):
            for _ in range(12):
                f.observe(None)
        late.observe(True)
        early.observe(False)
        self.assertLess(late.rate, self.base.switch)
        self.assertGreater(early.rate, self.base.switch)
        self.assertAlmostEqual(sum(late.weights), 1.)

    def test_joint_filter_against_enumeration(self):
        from itertools import product
        from reassessment import Filter, PRIOR
        f = Filter(self.base)
        bits = [None, True, None, False, False, True]
        for x in bits:
            f.observe(x)
        totals = []
        for model, w, belief in zip(f.models, PRIOR, f.beliefs):
            mass = [0., 0.]
            for path in product([0, 1], repeat=len(bits)):
                p = w
                old = 0
                for new, x in zip(path, bits):
                    delay = model.bad if old else model.good
                    if x is not None:
                        p *= delay if x else 1-delay
                    transition = model.recovery if old else model.switch
                    p *= transition if old != new else 1-transition
                    old = new
                mass[old] += p
            self.assertAlmostEqual(mass[1]/sum(mass), belief)
            totals.append(sum(mass))
        for w, t in zip(f.weights, totals):
            self.assertAlmostEqual(w, t/sum(totals))

    def test_fixed_reproduces_original_planner(self):
        from reassessment import Filter, Planner
        f = Filter(self.base, [0., 0., 1., 0.])
        previous = Planner(self.base, self.values, grid=100)
        b = 0.
        for x in [False, True, None, None, True, False]*5:
            self.assertAlmostEqual(self.bank.margin(f.belief, f.rate), previous.margin(b))
            f.observe(x)
            b = self.base.advance(b, x)

    def test_parameter_intervention_at_identical_state(self):
        self.assertIsNone(self.bank.transfer([1., 0., 0., 0.]))
        slow = self.bank.transfer([0., 0., 1., 0.])
        fast = self.bank.transfer([0., 0., 0., 1.])
        self.assertLess(fast, slow)

    def test_snapshot_continuation(self):
        from reassessment import Filter
        f = Filter(self.base)
        for x in [None, True, True, False, None]*5:
            f.observe(x)
        saved = f.snapshot()
        g = Filter(self.base, **saved)
        for x in [True, None, False, False]:
            f.observe(x)
            g.observe(x)
        self.assertEqual(f.snapshot(), g.snapshot())
        self.assertNotEqual(f.snapshot(), saved)

    def test_matched_late_recovery(self):
        from reassessment import environment, LENGTH
        a, b = [environment(1401, condition) for condition in ("late", "permanent")]
        for x, y in zip(a, b):
            self.assertEqual(x[:LENGTH//2], y[:LENGTH//2])
        self.assertFalse(any(a[0][LENGTH//2:]))

    def test_shuffle_only_sees_inspections(self):
        from reassessment import shuffled_filter
        log = [dict(paid=i % 3 == 0, receipt=i % 2 == 0) for i in range(50)]
        a = shuffled_filter(self.base, log, 1)
        for e in log:
            if not e["paid"]:
                e["receipt"] = None
        b = shuffled_filter(self.base, log, 1)
        self.assertEqual(a.snapshot(), b.snapshot())

    def test_renewal_preserves_state_marginal(self):
        from changing_rate import ChangingRate, RENEWAL
        from reassessment import Filter
        for bit in (True, False, None):
            f = Filter(self.base, [.7, .1, .1, .1], [.8, .6, .3, .2])
            g = ChangingRate(self.base, **f.snapshot())
            f.observe(bit)
            g.observe(bit)
            self.assertAlmostEqual(f.belief, g.belief)
            self.assertAlmostEqual(g.rate, (1-RENEWAL)*f.rate+RENEWAL*self.base.switch)

    def test_renewal_can_restore_probing_without_receipts(self):
        from changing_rate import ChangingRate
        g = ChangingRate(self.base, [1., 0., 0., 0.], [1.]*4)
        self.assertLess(self.bank.margin(g.belief, g.rate), 0)
        for _ in range(512):
            g.observe(None)
        self.assertGreater(self.bank.margin(g.belief, g.rate), 0)

    def test_renewal_no_future_information(self):
        from changing_rate import ChangingRate
        from reassessment import environment
        def history(c):
            f = ChangingRate(self.base)
            result = []
            for late in environment(1501, c)[1]:
                paid = self.bank.margin(f.belief, f.rate) > 0
                result.append((f.rate, f.belief, paid))
                f.observe(late if paid else None)
            return result
        a, b = history("permanent"), history("late")
        i = next(i for i in range(512, len(a)) if a[i][-1])
        self.assertEqual(a[:i+1], b[:i+1])


if __name__ == "__main__":
    unittest.main()
