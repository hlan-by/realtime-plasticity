import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class PrototypeTests(unittest.TestCase):
    def test_growth_centroid_and_restore(self):
        import torch
        from prototype_stream import Bank

        bank = Bank(0.75)
        signals = torch.eye(17)
        self.assertEqual(bank.nearest(signals[0]), (None, None))
        for index, signal in enumerate(signals):
            self.assertEqual(bank.observe(signal)[0], index)
        near = 0.8 * signals[0] + 0.6 * signals[1]
        self.assertEqual(bank.observe(near)[0], 0)
        self.assertEqual(bank.counts, [2] + [1]*16)
        restored = Bank.restore(bank.snapshot())
        self.assertEqual(restored.threshold, bank.threshold)
        torch.testing.assert_close(restored.centres, bank.centres)
        self.assertEqual(restored.observe(near)[0], 0)
        self.assertEqual(bank.counts[0], 2)

    def test_saved_address_survives_growth_and_overlap(self):
        import torch
        from prototype_stream import Agent

        agent = Agent("linked", 401)
        signals = torch.eye(5)
        decisions = [dict(agent.choose(2, signal, 0.), state=2, tick=i,
                          energy=30, tank=48, reward=14 if not i else -4)
                     for i, signal in enumerate(signals[:3])]
        agent.observe(decisions[0], 3)
        agent.choose(3, signals[3], 0.)
        agent.observe(decisions[1], 4)
        agent.choose(2, signals[4], 0.)
        agent.observe(decisions[2], 5)
        self.assertEqual(float(agent.bank.weights.abs().sum()), 0)
        agent.release(5)
        self.assertGreater(float(agent.bank.weights[2, 0]), 0)
        self.assertTrue((agent.bank.weights[2, 1:3] < 0).all())
        self.assertEqual(float(agent.bank.weights[:, 3:].abs().sum()), 0)
        self.assertEqual(agent.version, 3)

    def test_permutation_and_singleton(self):
        import torch
        from prototype_stream import Agent

        agent = Agent("shuffled", 401)
        events = []
        for tick, signal in enumerate(torch.eye(5)):
            event = dict(agent.choose(2, signal, 0.), state=2, tick=tick, energy=30, tank=48, reward=1)
            events.append(event)
            agent.observe(event, tick + 3)
        agent.release(7)
        self.assertEqual(sorted(e["source"] for e in events), list(range(5)))
        self.assertTrue(all(e["source"] != e["tick"] for e in events[:4]))
        self.assertEqual(events[4]["source"], 4)

    def test_pair_counts_do_not_depend_on_address_numbers(self):
        from prototype_stream import grouping

        result = grouping([0, 0, 1, 1], [6, 6, 6, 9])
        self.assertEqual(result["merged"], 2)
        self.assertEqual(result["split"], 1)
        self.assertAlmostEqual(result["precision"], 1/3)
        self.assertAlmostEqual(result["recall"], 1/2)

    def test_body_slots_are_stable_across_phases(self):
        from stream_readout import yield_units

        for phase in (0, 1):
            self.assertEqual([yield_units(phase, slot) for slot in (2, 3)], [20, 2])

    def test_sensor_sequence_is_independent_of_gain_assignment(self):
        import torch
        from prototype_stream import MARKS, trial, vocabulary
        n = len(vocabulary(MARKS))
        cache = dict(prior=torch.zeros(4, n), filtered=torch.eye(n))
        a, b = [trial(cache, 403, reverse, "linked", True, MARKS, 0.8)[0] for reverse in (0, 1)]
        for left, right in zip(a["events"], b["events"], strict=True):
            for key in ("draw", "address", "figure", "created"):
                self.assertEqual(left[key], right[key])
            self.assertNotEqual(left["cue"], right["cue"])
        self.assertEqual([b["references"] for b in a["blocks"]], [2, 4, 6, 8, 16, 24, 24])
