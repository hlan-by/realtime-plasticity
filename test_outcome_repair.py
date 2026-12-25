import unittest
from collections import Counter
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class OutcomeRepairTests(unittest.TestCase):
    def test_require_repetition_and_majority(self):
        from outcome_repair import consensus
        for seq in ([], [20], [2, 20], [2, 2, 20, 20], [2, 2, 5, 6]):
            self.assertIsNone(consensus(Counter(seq)))
        self.assertEqual(consensus(Counter([20, 2, 2])), 2)

    def test_contradiction_can_reopen_a_runner_up(self):
        from outcome_repair import revise
        counts = Counter({2: 80, 5: 77, 1: 74})
        expected = {2: 2, 5: 20, 1: 20, 9: 20}
        self.assertEqual(revise(counts, expected, 20, 2), 5)
        self.assertIsNone(revise(counts, expected, 20, 2, veto=True))
        self.assertEqual(revise(counts, expected, None, 2), 2)
        self.assertEqual(revise(counts, expected, 2, 2), 2)
        self.assertIsNone(revise(counts, expected, 17, 2))
        self.assertEqual(counts[2], 80)

    def test_unknown_reference_remains_eligible_and_ambiguity_can_close_access(self):
        from outcome_repair import revise
        counts = Counter({0: 80, 1: 77, 2: 76})
        self.assertEqual(revise(counts, {1: 20}, 20, 0), 0)
        self.assertIsNone(revise(counts, {0: 2, 1: 20}, 20, 0))
        self.assertIsNone(revise(counts, {0: 2, 1: 20}, 20, None, veto=True))
        self.assertEqual(revise(counts, {0: 2, 1: 20, 2: 2}, 20, None), 1)

    def test_identical_outcomes_leave_wrong_leader_in_place(self):
        from outcome_repair import revise
        self.assertEqual(revise(Counter({3: 80, 4: 77}), {3: 20, 4: 20}, 20, 3), 3)

    def test_crossed_world_splits_classes_in_both_directions(self):
        from outcome_repair import environment
        for reverse in (0, 1):
            a, b = [environment(w, reverse) for w in ("original", "crossed")]
            self.assertEqual(a[4], a[6])
            self.assertNotEqual(b[4], b[6])
            self.assertEqual(set(Counter(zip(a, b)).values()), {2})

    def agent(self, mode):
        import torch
        from outcome_repair import Acquisition, Repair, TemporalAccess
        agent, temporal = Acquisition(2), TemporalAccess()
        for i, vector in enumerate(torch.eye(4)[:2]):
            agent.bank.observe(vector)
            agent.samples[i][2 if i == 0 else 20] = 2
        for vector in torch.eye(4)[2:]:
            key = temporal.aliases.observe(vector)[0]
            temporal.counts[key].update({0: 10, 1: 7})
            temporal.links[key] = 0
        return Repair(agent, temporal, mode, 2)

    def test_delayed_credit_uses_recorded_key_and_measured_delta(self):
        import torch
        agent = self.agent("immediate")
        a, b = torch.eye(4)[2:]
        entries = [agent.choose(2, v, 0.) for v in (a, b, a, b)]
        for tick, event in enumerate(entries[:3]):
            event.update(tick=tick, conversion_before=80, conversion_after=100, reward=-26)
            agent.observe(event, tick + 3)
            self.assertEqual(event["commit_tick"], tick + 3)
            self.assertEqual(agent.access.lookup(a), int(tick == 2))
            self.assertEqual(agent.access.lookup(b), 0)
        self.assertEqual(entries[2]["address"], 0)
        self.assertEqual(agent.initial[0], 0)
        self.assertEqual(agent.version, 1)
        self.assertEqual(agent.bank.weights.abs().sum(), 0)

    def test_shuffled_block_uses_only_arrived_outcomes(self):
        agent = self.agent("shuffled")
        records = [dict(tick=i, key=i % 2, conversion_before=2, conversion_after=i+20)
                   for i in range(6)]
        for i, event in enumerate(records):
            agent.observe(event, i + 3)
            if i < 3:
                self.assertFalse(agent.samples)
        agent.release(10)
        for group, commit in ((records[:4], 6), (records[4:], 10)):
            self.assertCountEqual([e["source"] for e in group], [e["tick"] for e in group])
            self.assertTrue(all(e["source"] != e["tick"] and e["commit_tick"] == commit
                                for e in group))

    def test_distinguish_repair_from_rejection_and_new_error(self):
        from outcome_repair import transitions
        result = transitions([1, 0, None, 3], [0, None, 0, 1], [0, 1, 0, 1])
        self.assertEqual(result, {"different_to_correct": 1, "different_to_closed": 1,
                                  "closed_to_same": 1, "correct_to_same": 1})


if __name__ == "__main__":
    unittest.main()
