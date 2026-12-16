import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ClosedLoopTest(unittest.TestCase):
    def run_events(self, events, arm="linked"):
        import torch
        from closed_loop import rollout

        features = torch.eye(4).repeat(4, 1, 1)
        return rollout(features, torch.zeros(4, 4), torch.zeros(4, 4), arm, 11, events)

    def test_stop_never_supplies_a_pump_label(self):
        records, weights = self.run_events([(0, 0.99)] * 5)
        self.assertEqual([row["energy"] for row in records], [30, 27, 24, 21, 18])
        self.assertTrue(all(not row["pump"] and "due" not in row for row in records))
        self.assertTrue(all(row["read"] == 0 and row["reward"] == 0 for row in records))
        self.assertEqual(float(weights.norm()), 0)

    def test_delay_and_overlapping_pumps(self):
        records, weights = self.run_events([(0, 0), (1, 0), (0, 0.99), (0, 0.99), (1, 0.99)])
        self.assertEqual([row["read"] for row in records], [0, 0, 0, 1, 2])
        self.assertEqual([row["tank"] for row in records], [48, 60, 72, 60, 48])
        self.assertEqual([row["energy"] for row in records], [30, 27, 24, 41, 40])
        self.assertEqual([row["reward"] for row in records], [14, -28, 0, 0, 0])
        self.assertEqual([(row["source"], row["commit_tick"]) for row in records[:2]], [(0, 3), (1, 4)])
        self.assertAlmostEqual(float(weights[2, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(weights[3, 1]), -0.6, places=5)

    def test_feedback_reaches_next_choice_and_final_pump_is_settled(self):
        events = [(0, 0), (1, 0.99), (2, 0.99), (0, 0.6)]
        linked, weights = self.run_events(events)
        frozen, fixed = self.run_events(events, "frozen")
        self.assertTrue(linked[-1]["pump"])
        self.assertFalse(frozen[-1]["pump"])
        self.assertEqual(linked[-1]["commit_tick"], 6)
        self.assertEqual(linked[-1]["conversion_before"], 32)
        self.assertGreater(float(weights.norm()), 0)
        self.assertEqual(float(fixed.norm()), 0)

    def test_permutation_uses_only_observed_results(self):
        events = [(index % 4, 0.99 if index % 3 == 2 else 0) for index in range(9)]
        records, _ = self.run_events(events, "shuffled")
        pumps = [row for row in records if row["pump"]]
        self.assertEqual(sorted(row["source"] for row in pumps), [row["tick"] for row in pumps])
        for row in pumps:
            self.assertNotEqual(row["source"], row["tick"])
            self.assertGreaterEqual(row["commit_tick"], records[row["source"]]["due"])
            self.assertGreaterEqual(row["commit_tick"], row["due"])
