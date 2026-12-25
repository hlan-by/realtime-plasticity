import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class DriveProbeTests(unittest.TestCase):
    def test_consumption_has_two_sides_and_records_real_payment(self):
        from drive_probe import debit, PumpRobot
        for energy, value in ((6, -6), (30, -6), (50, -6), (53, -3), (56, 0), (80, 0),
                              (81, 1), (86, 6), (95, 6)):
            robot = PumpRobot({}, energy=energy)
            self.assertEqual(debit(robot, 0), value)
            self.assertEqual(robot.sense()["energy"], energy - 6)
        robot = PumpRobot({}, energy=5)
        with self.assertRaises(ValueError):
            debit(robot, 0)
        self.assertEqual(robot.sense()["energy"], 5)

    def test_state_changes_choice_with_same_information_and_affordable_action(self):
        from drive_probe import Policy, Valuation
        p = Policy()
        p.update(0, .35)
        p.update(1, .05)
        policy = Valuation(p)
        cells = {"light": 0, "press": 1}
        self.assertEqual(policy.decide(cells, "press", 30, "shared"), "light")
        policy.update(30, -6)
        policy.update(65, 0)
        policy.update(95, 6)
        self.assertIsNone(policy.decide(cells, "press", 30, "shared"))
        self.assertEqual(policy.decide(cells, "press", 65, "shared"), "light")
        self.assertEqual(policy.decide(cells, "press", 30, "information"), "light")
        self.assertIsNone(policy.decide(cells, "press", 5, "information"))
        restored = Valuation.load(policy.snapshot())
        self.assertEqual(restored.effects, policy.effects)
        self.assertEqual(restored.counts, policy.counts)

    def test_positive_effect_and_control_without_bonus(self):
        from drive_probe import Policy, Valuation
        p = Policy()
        p.update(0, .05)
        policy = Valuation(p)
        policy.update(95, 6)
        cells = {"light": 0, "press": 0}
        self.assertEqual(policy.decide(cells, "press", 95, "shared"), "press")
        self.assertIsNone(policy.decide(cells, "press", 95, "no_bonus"))
        self.assertIsNone(policy.decide(cells, "press", 95, "wait"))

    def test_learned_boundary_effect_distinguishes_adjacent_levels(self):
        from drive_probe import Policy, Valuation
        p = Policy()
        p.update(0, .35)
        cells = {"light": 0, "press": 0}
        policy = Valuation(p)
        for e in range(50, 56):
            policy.update(e, e - 56)
        policy.update(80, 0)
        self.assertIsNone(policy.decide(cells, "light", 51, "local_cost"))
        self.assertEqual(policy.decide(cells, "light", 55, "local_cost"), "light")
        self.assertEqual(Valuation.load(policy.snapshot()).edge, policy.edge)

    def test_shuffling_preserves_margins(self):
        from drive_probe import Policy, learn
        receipts = [dict(energy=e, effect=v) for e, v in [(30, -6), (60, 0), (90, 6)] * 8]
        a, b = learn(Policy(), receipts)
        self.assertEqual(a.counts, b.counts)
        self.assertNotEqual(a.effects, b.effects)
        self.assertCountEqual([e["shuffled_source"] for e in receipts], range(24))
        self.assertTrue(all(i != e["shuffled_source"] for i, e in enumerate(receipts)))

    def test_probe_spend_precedes_pump_and_each_key_is_paid_once(self):
        import torch
        from types import SimpleNamespace
        from collections import Counter
        from drive_probe import Access, Policy, Valuation, simulate
        from prototype_stream import Bank
        bank, access = Bank(), Access("accumulate")
        for i, v in enumerate(torch.eye(8)):
            bank.observe(v)
            access.aliases.observe(v)
            access.links[i] = i
        agent = SimpleNamespace(access=access, bank=bank)
        world = dict(keys=list(range(8)), cells={i: {"light": 1, "press": 0} for i in range(8)},
                     reference={i: {"light": i % 2} for i in range(8)},
                     props={i: {"light": i % 2} for i in range(8)},
                     votes={i: Counter({i: 10, (i+1) % 8: 5}) for i in range(8)})
        p = Policy()
        p.update(1, .5)
        features = {"prior": torch.zeros(4, 24)}
        _, rows = simulate(agent, world, features, 835, 52, Valuation(p), "information")
        self.assertEqual(rows[0]["balance"], 46)
        self.assertEqual(rows[0]["state"], 2)
        keys = set()
        for i, row in enumerate(rows):
            expected = 52 if i == 0 else max(0, rows[i-1]["balance"] - 3)
            if i >= 3:
                expected += rows[i-3].get("received", 0)
            self.assertEqual(row["energy"], expected)
            self.assertEqual(row["available"], row["key"] not in keys)
            if row["action"]:
                self.assertEqual(row["action"], "light")
                self.assertNotIn(row["key"], keys)
                self.assertEqual(row["due"], i + 3)
                keys.add(row["key"])
        self.assertEqual(len(keys), 8)

    def test_training_and_transfer_do_not_reuse_schedules(self):
        import active_probe
        import drive_probe
        self.assertFalse(set(drive_probe.TRAIN) & set(drive_probe.TEST))
        self.assertFalse(set(drive_probe.TRAIN + drive_probe.TEST) &
                         set(active_probe.TRAIN + active_probe.TEST))


if __name__ == "__main__":
    unittest.main()
