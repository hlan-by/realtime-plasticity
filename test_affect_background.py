import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class BackgroundTest(unittest.TestCase):
    def test_unknown_and_neutral_are_distinct(self):
        from affect_background import Experience

        model = Experience("free", 11, gains=(0.5, -0.5))
        first = model.decision(2, 0, 0.)
        self.assertIsNone(first["memory"])
        model.observe(dict(first, state=2, cue=0, tick=0, reward=0), 3)
        self.assertEqual(model.decision(2, 0, 0.)["memory"], 0.)
        self.assertIsNone(model.decision(0, 0, 0.)["memory"])
        self.assertEqual(model.gains, (0.5, -0.5))

    def test_overlap_uses_decision_time_background(self):
        from affect_background import Experience

        model = Experience("free", 11)
        model.memory[2, 0] = 0.5
        model.background = -0.25
        first = dict(model.decision(2, 1, 0.), state=2, cue=1, tick=0, reward=14)
        second = dict(model.decision(2, 0, 0.), state=2, cue=0, tick=1, reward=14)
        model.observe(first, 3)
        self.assertAlmostEqual(model.background, -0.09375)
        model.observe(second, 4)
        self.assertAlmostEqual(model.gains[0], 0.05)
        self.assertAlmostEqual(model.gains[1], -0.025)
        self.assertAlmostEqual(model.memory[2, 0], 0.75)
        self.assertEqual(second["background"], -0.25)
        self.assertEqual(second["contrast"], 0.75)

    def test_shuffling_waits_for_observations(self):
        from affect_background import Experience

        model = Experience("shuffled", 11)
        events = []
        for cue, reward in enumerate((14, -4, 3, -28)):
            self.assertEqual(model.background, 0)
            event = dict(model.decision(2, cue, 0.), state=2, cue=cue, tick=cue, reward=reward)
            events.append(event)
            model.observe(event, cue + 3)
        self.assertEqual(sorted(row["affect_source"] for row in events), list(range(4)))
        for row in events:
            self.assertNotEqual(row["affect_source"], row["tick"])
            self.assertEqual(row["affect_tick"], 6)
            self.assertEqual(row["new_memory"], max(-1, events[row["affect_source"]]["reward"] / 14))

    def test_transfer_keeps_gains_fixed_and_updates_memory(self):
        from affect_background import Experience

        model = Experience("free", 11, gains=(0.25, -0.5), learning=False)
        for tick in (0, 4):
            decision = model.decision(2, 2, 0.)
            model.observe(dict(decision, state=2, cue=2, tick=tick, reward=14), tick + 3)
        self.assertEqual(model.gains, (0.25, -0.5))
        self.assertEqual(model.memory[2, 2], 1)
        self.assertGreater(model.background, 0)
        self.assertEqual(decision["margin"], 0.1875)
